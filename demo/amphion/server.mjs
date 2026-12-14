import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { verifyModel } from '../../src/hf/verify.js';
import { openCatalog } from '../../src/index.js';

const root = new URL('./', import.meta.url);
const assets = new Map();
for (const name of [
  'index.html',
  'style.css',
  'client.js',
  'capture.js',
  'captions.js',
  'transcribe.js',
  'echo.js',
  'worker.js',
  'tools.js',
  'scope.js',
]) {
  assets.set('/' + name, new URL(name, root));
}
assets.set('/', assets.get('/index.html'));
assets.set('/speech.js', new URL('../../src/realtime/speech.js', root));
for (const name of [
  'engines/amphion',
  'engines/decoder/sample',
  'amphion/graphs',
  'amphion/call',
  'amphion/talker',
  'amphion/text',
  'parakeet/features',
  'whisper/mel',
  'whisper/languages',
  'whisper/model',
  'whisper/tokenizer',
])
  assets.set('/src/' + name + '.js', new URL('../../src/' + name + '.js', root));
const ort = import.meta.resolve('onnxruntime-web/webgpu');
assets.set('/tokenizers.mjs', new URL(import.meta.resolve('@huggingface/tokenizers')));
for (const name of [
  'ort.webgpu.min.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
])
  assets.set('/' + name, new URL(name, ort));
for (const name of ['espeak-ng.js', 'espeak-ng.wasm'])
  assets.set('/' + name, new URL(name, import.meta.resolve('espeak-ng')));

const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css',
  '.mjs': 'text/javascript',
  '.js': 'text/javascript',
  '.wasm': 'application/wasm',
};
const chunk = 8 * 1024 * 1024;

async function register(models, resolved, names, prior) {
  const { revision, files } = resolved;
  await verifyModel(resolved);
  const revisions = {};
  const sizes = {};
  for (const name of names) {
    const size = await files.size(name);
    sizes[name] = size;
    const path = await files.realPath(name);
    if (
      prior?.revision &&
      (await prior.files.exists(name)) &&
      (await prior.files.realPath(name)) === path
    )
      revisions[name] = prior.revision;
    for (let start = 0; start < size; start += chunk) {
      const entry = { path, start, end: Math.min(start + chunk, size) - 1 };
      models.set(`/model/${revision}/${name}/${start}`, entry);
      if (revisions[name]) models.set(`/model/${revisions[name]}/${name}/${start}`, entry);
    }
  }
  return { revision, revisions, chunk, sizes };
}

export async function demoServer(catalog, id, previous, captionId) {
  const resolved = await catalog.resolve(id);
  const { engine, info, variant, revision, files } = resolved;
  if (engine.name !== 'amphionlive' || !revision)
    throw new Error('Expected a cached AmphionLive bundle');
  const prior = previous && (await catalog.resolve(previous));
  const models = new Map();
  const manifests = new Map();
  const variants = {};
  let captions;
  if (captionId) {
    const whisper = await catalog.resolve(captionId);
    if (whisper.engine.name !== 'whisper' || whisper.variant !== 'q8' || !whisper.revision)
      throw new Error('Expected a cached q8 Whisper model');
    captions = await register(models, whisper, [
      'config.json',
      'generation_config.json',
      'preprocessor_config.json',
      'tokenizer.json',
      'onnx/encoder_model_quantized.onnx',
      'onnx/decoder_model_merged_quantized.onnx',
    ]);
  }
  for (const size of info.variants) {
    if (size !== variant && (await engine.missing(files, info, size)).length) continue;
    const choice = { ...resolved, variant: size };
    const data = await register(models, choice, engine.include(info, size), prior);
    const bytes = [...Object.values(data.sizes), ...Object.values(captions?.sizes ?? {})];
    variants[size] = bytes.reduce((a, b) => a + b, 0);
    manifests.set(size, { ...data, variant: size, talker: info.talker, captions, variants });
  }
  return createServer(async (req, res) => {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Cache-Control', 'no-store');
    if (!['GET', 'HEAD'].includes(req.method)) return res.writeHead(405).end();
    try {
      const { pathname: url, searchParams } = new URL(req.url, 'http://localhost');
      if (url === '/model') {
        const manifest = manifests.get(searchParams.get('variant') ?? variant);
        if (!manifest) return res.writeHead(404).end();
        return res
          .writeHead(200, { 'Content-Type': 'application/json' })
          .end(JSON.stringify(manifest));
      }
      const entry = models.get(url);
      const asset = assets.get(url);
      if (!entry && !asset) return res.writeHead(404).end();
      const path = entry?.path ?? fileURLToPath(asset);
      const size = entry ? entry.end - entry.start + 1 : (await stat(path)).size;
      if (entry) res.setHeader('Cache-Control', 'private, max-age=31536000, immutable');
      res.writeHead(200, {
        'Content-Length': size,
        'Content-Type': types[extname(path)] ?? 'application/octet-stream',
      });
      if (req.method === 'HEAD') return res.end();
      await pipeline(createReadStream(path, entry), res);
    } catch {
      if (!res.headersSent) res.writeHead(500);
      res.end();
    }
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const model = process.env.AMPHION_MODEL ?? 'mohsenvand/AmphionLive-1.0-WebGPU:1.7B';
  const catalog = await openCatalog();
  const whisper = 'onnx-community/whisper-base:q8';
  const captions =
    process.env.AMPHION_CAPTIONS ??
    (await catalog.resolve(whisper).then(
      () => whisper,
      () => null
    ));
  const server = await demoServer(catalog, model, process.env.AMPHION_PREVIOUS, captions);
  server.listen(Number(process.env.PORT ?? 4397), '127.0.0.1', () =>
    console.log(`AmphionLive on http://127.0.0.1:${server.address().port}`)
  );
}
