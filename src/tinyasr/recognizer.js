import { readFile } from 'node:fs/promises';
import { gpuFor } from '../engines/gguf/load.js';
import { inThreadWorker, withWorker } from '../engines/gguf/shim.js';
import { optionalModule } from '../engines/optional.js';

export const LIBRARY = 'tinyasr-webgpu';

export async function openRecognizer(backend, assets) {
  const {
    module: { TinyAsr },
    url,
  } = await optionalModule(LIBRARY);
  const [provider] = backend.executionProviders;
  const { gpu, globals } =
    provider === 'webgpu' ? await gpuFor(backend.track, { what: 'TinyASR' }) : {};
  const worker = new URL('worker.js', url).href;
  const code = await readFile(new URL(worker), 'utf8');
  const wasmBaseUrl = new URL('wasm/', worker);
  const scope = {
    ...globals,
    navigator: { gpu, userAgent: '' },
    async fetch(url) {
      if (
        !url.startsWith(wasmBaseUrl.href) ||
        !/^tinyasr[-a-z]*\.wasm$/.test(url.slice(wasmBaseUrl.href.length))
      )
        throw new Error('TinyASR can only read its packaged WebAssembly files');
      return new Response(await readFile(new URL(url)));
    },
  };
  const LocalWorker = inThreadWorker(scope, {
    read: async () =>
      `const globalThis = { navigator, postMessage };\n${code}\nonmessage = globalThis.onmessage;`,
  });
  const NativeWorker = globalThis.Worker;
  function Worker(source, options) {
    return source === worker ? new LocalWorker(source) : new NativeWorker(source, options);
  }
  return withWorker(Worker, () =>
    TinyAsr.create({ ...assets, backend: provider, worker, wasmBaseUrl, threads: 1, cache: false })
  );
}
