import * as ort from './ort.webgpu.min.mjs';
import { speech } from './speech.js';
import { amphion } from './src/engines/amphion.js';
import { instructions, tools } from './tools.js';

const emit = (event, transfers = []) => self.postMessage(event, transfers);
const progress = (label, value) => emit({ type: 'progress', label, value });
let model;
let call;
let voice;
let whisper;

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return response;
}

async function loadPart(cache, url, size) {
  const cached = await cache?.match(url);
  if (cached) {
    const bytes = await cached.arrayBuffer();
    if (bytes.byteLength === size) return new Uint8Array(bytes);
  }
  const bytes = await (await get(url)).arrayBuffer();
  if (bytes.byteLength !== size) throw new Error('Incomplete model download. Please retry.');
  await cache?.put(url, new Response(bytes)).catch(() => {});
  return new Uint8Array(bytes);
}

async function load(manifest, type) {
  const talker = type === 'loadVoice';
  const captions = type === 'loadCaptions';
  if (!captions) {
    progress('Checking WebGPU', 0);
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter)
      throw new Error('WebGPU is unavailable. Try Chrome with hardware acceleration enabled.');
  }
  ort.env.wasm.numThreads =
    captions && self.crossOriginIsolated
      ? Math.min(4, Math.max(1, Math.floor((navigator.hardwareConcurrency ?? 2) / 2)))
      : 1;
  ort.env.wasm.wasmPaths = new URL('./', self.location.href).href;
  ort.env.logLevel = 'error';
  const { variant, revision, revisions, chunk, sizes } =
    manifest ?? (await (await get('/model')).json());
  const cache = await self.caches?.open('ortllama-amphion').catch(() => null);
  const total = Object.keys(sizes).reduce(
    (sum, name) => sum + (name.startsWith('talker/') === talker ? sizes[name] : 0),
    0
  );
  let loaded = 0;
  async function read(name) {
    const data = new Uint8Array(sizes[name]);
    let offset = 0;
    async function part() {
      while (offset < data.length) {
        const start = offset;
        offset += chunk;
        const url = `/model/${revisions?.[name] ?? revision}/${name}/${start}`;
        const bytes = await loadPart(cache, url, Math.min(chunk, data.length - start));
        data.set(bytes, start);
        loaded += bytes.length;
        if (!captions)
          progress(
            `Loading ${talker ? 'Dots Talker' : 'AmphionLive'} · ${Math.round(loaded / 1e6)} / ${Math.round(total / 1e6)} MB`,
            loaded / total
          );
      }
    }
    await Promise.all(Array.from({ length: 4 }, part));
    return data;
  }
  const files = {
    read,
    exists: (name) => Object.hasOwn(sizes, name),
    json: async (name) => JSON.parse(new TextDecoder().decode(await read(name))),
  };
  if (captions) {
    const { transcriber } = await import('./transcribe.js');
    return transcriber(ort, files);
  }
  const backend = { ort, track: 'web', executionProviders: ['webgpu'] };
  if (talker) {
    const { Tokenizer } = await import('./tokenizers.mjs');
    return amphion.loadTalker({ backend, files, Tokenizer });
  }
  const info = await amphion.detect(files);
  return amphion.load({ backend, files, info, variant });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'loadCaptions') {
      whisper = await load(data.manifest, data.type);
      emit({ type: 'ready' });
    } else if (data.type === 'transcribe') {
      const { text } = await whisper.transcribe(data.pcm, { timestamps: false });
      emit({ type: 'caption', text });
    } else if (data.type === 'loadVoice') {
      const talker = await load(data.manifest, data.type);
      progress('Warming up Dots Talker', 1);
      const warmup = talker.turn();
      try {
        await warmup.append('The sky is blue.').next();
      } finally {
        warmup.close();
      }
      voice = speech(talker, emit);
      emit({ type: 'ready' });
    } else if (voice) {
      await voice(data);
    } else if (data.type === 'start') {
      model ??= await load(data.manifest);
      progress('Warming up audio', 0);
      call = await model.call({
        tools,
        routeTools: true,
        instructions,
        emit,
        progress: (value) => progress('Preparing tools', value),
      });
      emit({ type: 'ready' });
    } else if (data.type === 'audio') {
      const start = performance.now();
      await call.push(data.pcm);
      emit({ type: 'processed', ms: performance.now() - start });
    } else if (data.type === 'text') {
      call.send(data.text);
    } else if (data.type === 'result') {
      call.result(data.id, data.text, data.failed);
    }
  } catch (error) {
    emit({ type: 'error', message: error.message ?? String(error) });
  }
};
