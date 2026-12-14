import { openGraph } from './graphs.js';

const language = Array.from({ length: 7 }, (_, i) => 'talker-llm-' + i * 4);
const decoder = ['vocoder-front', ...Array.from({ length: 6 }, (_, i) => 'vocoder-' + i)];
const graphs = [...language, 'patch-encoder', 'flow', ...decoder];
export const talkerFiles = [
  'bundle.json',
  'tokenizer.json',
  'embeddings.bin',
  'project.bin',
  ...graphs.flatMap((name) => [name + '.onnx', name + '.bin']),
].map((name) => 'talker/' + name);

async function bundle(files) {
  const config = await files.json('talker/bundle.json');
  if (
    config.sampleRate !== 48000 ||
    config.reference !== 'ts004-reference.wav' ||
    config.steps !== 4 ||
    config.graphs.map((g) => g.name).join() !== graphs.join()
  )
    throw new Error('Unsupported Dots Talker bundle');
  return config;
}

async function loadStage(backend, files, config, names) {
  const sessions = new Map();
  const release = () => Promise.all(Array.from(sessions.values(), (s) => s.release()));
  try {
    for (const spec of config.graphs)
      if (names.includes(spec.name))
        sessions.set(spec.name, await openGraph(backend, files, 'talker', spec));
  } catch (error) {
    await release();
    throw error;
  }
  return { release, stream: () => stream(backend.ort, sessions, config) };
}

function stream(ort, sessions, config) {
  const float = (values, shape) => new ort.Tensor('float32', values, shape);
  const states = new Map();
  async function run(name, inputs, stage = 0) {
    const key = name + ':' + stage;
    let state = states.get(key);
    if (!state) {
      state = {};
      const spec = config.graphs.find((g) => g.name === name);
      for (const [field, shape] of Object.entries(spec.states)) {
        const dims = shape.map((n) => (Number.isInteger(n) ? n : 0));
        state[field] = float(new Float32Array(dims.reduce((a, b) => a * b, 1)), dims);
      }
      states.set(key, state);
    }
    const result = await sessions.get(name).run({ ...inputs, ...state });
    for (const field of Object.keys(state)) {
      state[field].dispose();
      state[field] = result['next_' + field];
    }
    return result;
  }

  return {
    float,
    run,
    close() {
      for (const bank of states.values())
        for (const tensor of Object.values(bank)) tensor.dispose();
      states.clear();
    },
  };
}

export async function loadVocoder({ backend, files }) {
  const config = await bundle(files);
  const stage = await loadStage(backend, files, config, decoder);
  return {
    sampleRate: config.sampleRate,
    release: stage.release,
    turn() {
      const { float, run, close } = stage.stream();
      let primed = false;
      return {
        close,
        async *append(values, final = false) {
          if (final) return;
          const patch = float(values, [4, 128]);
          let x = patch;
          for (const name of decoder) {
            const out = await run(name, name === 'vocoder-front' ? { patch } : { x });
            x.dispose();
            x = out.y ?? out.pcm;
          }
          const pcm = x.data.slice();
          x.dispose();
          if (primed) yield pcm;
          primed = true;
        },
      };
    },
  };
}

export async function loadAcoustic({ backend, files, Tokenizer }) {
  const config = await bundle(files);
  const tokenizer = new Tokenizer(await files.json('talker/tokenizer.json'), {});
  const encode = (text) => tokenizer.encode(text, { add_special_tokens: false }).ids;
  if (encode('The sky is blue.').join() !== config.tokenizerCheck.join())
    throw new Error('Dots Talker tokenizer mismatch');
  const weights = await files.read('talker/embeddings.bin');
  const bytes = await files.read('talker/project.bin');
  const projection = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const stage = await loadStage(backend, files, config, [...language, 'patch-encoder', 'flow']);
  return {
    release: stage.release,
    turn: () => turn(backend.ort, stage.stream(), config, weights, projection, encode),
  };
}

export async function loadTalker(options) {
  const acoustic = await loadAcoustic(options);
  let vocoder;
  try {
    vocoder = await loadVocoder(options);
  } catch (error) {
    await acoustic.release();
    throw error;
  }
  return {
    sampleRate: vocoder.sampleRate,
    release: () => Promise.all([acoustic.release(), vocoder.release()]),
    turn() {
      const source = acoustic.turn();
      const sink = vocoder.turn();
      return {
        async *append(delta, final = false) {
          for await (const patch of source.append(delta, final)) yield* sink.append(patch);
        },
        close() {
          source.close();
          sink.close();
        },
      };
    },
  };
}

function unpack(weights, id) {
  const offset = id * 864;
  if (offset + 864 > weights.length) throw new RangeError('Missing Dots token embedding');
  const parameters = new Float16Array(weights.buffer, weights.byteOffset + offset + 768, 48);
  const row = new Float32Array(1536);
  for (let i = 0; i < row.length; i++) {
    const group = i >> 6;
    const pair = weights[offset + (i >> 1)];
    row[i] = (i % 2 ? pair >> 4 : pair & 15) * parameters[group] + parameters[group + 24];
  }
  return row;
}

function rotate(float, position, dims, base) {
  const width = dims.at(-1);
  const size = width * dims.at(-2);
  const phases = Float64Array.from(
    { length: size },
    (_, i) => (position + Math.floor(i / width)) * base ** (-(i % width) / width)
  );
  return {
    cos: float(Float32Array.from(phases, Math.cos), dims),
    sin: float(Float32Array.from(phases, Math.sin), dims),
  };
}

function noise() {
  const samples = new Float32Array(512);
  for (let i = 0; i < samples.length; i += 2) {
    const angle = Math.random() * Math.PI * 2;
    const radius = Math.sqrt(-2 * Math.log1p(-Math.random()));
    samples[i] = radius * Math.sin(angle);
    samples[i + 1] = radius * Math.cos(angle);
  }
  return samples;
}

function turn(ort, { float, run, close }, config, weights, projection, encode) {
  let position = 0;
  let index = 0;
  let previous;
  let hidden;
  let eos;
  let text = '';
  let consumed = 0;

  async function advance(input) {
    const rotary = rotate(float, position++, [1, 64], 1e6);
    let x = typeof input === 'number' ? float(unpack(weights, input), [1, 1536]) : input;
    for (const name of language) {
      const out = await run(name, { x, ...rotary });
      x.dispose();
      x = out.y;
      if (out.hidden) {
        hidden = out.hidden.data.slice();
        eos = out.eos.data[1];
        out.hidden.dispose();
        out.eos.dispose();
      }
    }
  }

  function conditioning(patch) {
    const data = new Float32Array(12288);
    data.set(hidden);
    data.set(config.unconditioned, 6144);
    for (let i = 0; i < 4096; i++) {
      const col = i % 1024;
      const start = (i >> 10) * 128;
      let value = config.bias[col];
      for (let k = 0; k < 128; k++) value += projection[col * 128 + k] * patch[start + k];
      data[1024 + i] = value;
    }
    data.copyWithin(7168, 1024, 5120);
    data.set(config.unconditioned, 11264);
    return data;
  }

  async function generate() {
    previous.set(hidden, 5120);
    const past = (index - 1) * 5;
    const width = past + 10;
    const mask = new Float32Array(10 * width);
    for (let i = 0; i < 5; i++) mask.fill(-1e4, i * width + past + i + 1, (i + 1) * width);
    const feeds = {
      context: float(previous, [2, 6, 1024]),
      mask: float(mask, [10, width]),
      ...rotate(float, past, [1, 1, 10, 32], 1e4),
    };
    let latent = float(noise(), [1, 4, 128]);
    for (let i = 0; i < config.steps; i++) {
      const stage = new ort.Tensor('int32', Int32Array.of(i), [1]);
      const { result } = await run('flow', { ...feeds, stage, latent }, i);
      latent.dispose();
      latent = result;
    }
    const patch = latent.location === 'gpu-buffer' ? await latent.getData() : latent.data.slice();
    latent.dispose();
    return patch;
  }

  async function render() {
    const raw = index ? await generate() : Float32Array.from(config.initial);
    previous = conditioning(raw);
    const values = raw.map((x, i) => x * config.std[i % 128] + config.mean[i % 128]);
    const patch = float(values, [4, 128]);
    const width = 2 * (index + 1);
    const mask = new Float32Array(width * 2);
    mask[width - 1] = -1e4;
    const encoded = await run('patch-encoder', { patch, mask: float(mask, [2, width]) });
    await advance(encoded.embedding);
    patch.dispose();
    return values;
  }

  return {
    async *append(delta, final = false) {
      text += delta;
      const ids = encode(final ? text : text.replace(/[\p{L}\p{N}'’-]+$/u, '').trimEnd());
      if (final) ids.push(config.end);
      while (index < 500 && (final || consumed < ids.length)) {
        if (!index) for (const token of config.prefix) await advance(token);
        if (consumed < ids.length) await advance(ids[consumed++]);
        const stop = final && consumed === ids.length && eos > 0.8;
        const patch = await render();
        index++;
        yield patch;
        if (stop) break;
      }
    },
    close,
  };
}
