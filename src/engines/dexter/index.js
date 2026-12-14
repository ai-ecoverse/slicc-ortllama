import { Tokenizer } from '@huggingface/tokenizers';
import { badRequest, HttpError } from '../../http/errors.js';
import { missingExternal } from '../external.js';
import { checkDexter } from './check.js';
import { embedTable } from './embed.js';
import { CONFIG, DexterHost, GESTURES, STATUSES } from './host.js';
import { onnxRunner } from './onnx.js';
import { INDEX, openWebGpu, VARIANT, webgpuRunner } from './webgpu/index.js';

export const MANIFEST = 'dexter.json';
export const MODEL = 'dexter-1-0.8b';
export const TOKENIZER = ['processor/tokenizer.json', 'processor/tokenizer_config.json'];
const RUNNERS = new Set(['auto', 'webgpu', 'onnxruntime']);

const round = (x, digits = 4) => Number(x.toFixed(digits));
const named = (names, values) =>
  Object.fromEntries(names.map((name, i) => [name, round(values[i])]));

async function manifestOf(files) {
  if (!(await files.exists(MANIFEST))) return null;
  try {
    const manifest = await files.json(MANIFEST);
    const ok = manifest?.model === MODEL && manifest.variants && manifest.embed_tokens?.file;
    return ok ? manifest : null;
  } catch {
    return null;
  }
}

const partOf = (info, variant) => info.manifest.variants[variant];

function needed(info, variant) {
  const part = partOf(info, variant);
  return [MANIFEST, ...TOKENIZER, part.vision, part.step, info.manifest.embed_tokens.file];
}

function runnerOf(info, overrides) {
  const runner = overrides.runner ?? info.hint?.runner ?? 'auto';
  if (!RUNNERS.has(runner))
    throw new TypeError(`config.json hints runner must be auto, webgpu or onnxruntime`);
  return runner;
}

async function pickRunner({ backend, files, variant, info, overrides, webgpu }) {
  const runner = runnerOf(info, overrides);
  const part = partOf(info, variant);
  const gpuFirst = backend.executionProviders[0] === 'webgpu';
  const able = variant === VARIANT && gpuFirst && (await files.exists(INDEX));
  if (runner === 'webgpu' && !able)
    throw new HttpError(
      422,
      `Dexter's WebGPU runner needs the ${VARIANT} variant, ${INDEX} and the webgpu execution provider`,
      { code: 'model_unsupported' }
    );
  let fallback = null;
  if (runner !== 'onnxruntime' && able) {
    try {
      return { runner: webgpuRunner(await webgpu({ backend, files })), fallback };
    } catch (error) {
      if (runner === 'webgpu') throw error;
      fallback = error.message;
    }
  }
  return { runner: await onnxRunner({ backend, files, part }), fallback };
}

export function createDexter({ host, runner, embed, fallback = null, c = CONFIG }) {
  return {
    exclusive: true,
    runner: runner.name,
    fallback,
    async step({ frames, width, height, task, states, times }) {
      const started = performance.now();
      if (width * height > runner.maxPixels)
        throw badRequest(
          `a ${width}x${height} frame is larger than this WebGPU device can hold`,
          'frames'
        );
      const pixels = host.preparePixels(width, height, states[states.length - 1]);
      const promptIds = host.promptIds(task, width, height);
      const layout = host.layout({ ...pixels, promptIds, states, times });
      if (layout.tokenIds.length > c.textSlots)
        throw badRequest(
          `the task and timestamps take ${layout.tokenIds.length} tokens; Dexter has room for ${c.textSlots}`,
          'task'
        );
      const text = await embed.fill(layout.tokenIds, new Float32Array(c.textSlots * c.hidden));
      const feeds = host.stepFeeds(layout, text, host.projection(states, width, height));
      const out = await runner.run({ frames, width, height, pixels, feeds });
      const decision = host.decide(out.pointer, out.status, out.gesture, states);
      const [x, y] = decision.pointer;
      return {
        object: 'dexter.step',
        pointer: [round(x, 6), round(y, 6)],
        pixel: [
          Math.min(Math.round(x * width), width - 1),
          Math.min(Math.round(y * height), height - 1),
        ],
        gesture: GESTURES[decision.gesture],
        status: named(STATUSES, decision.status),
        verdict: decision.verdict,
        rows: decision.rows.map((row) => row.map((v) => round(v, 6))),
        logits: { gesture: named(GESTURES, out.gesture), status: named(STATUSES, out.status) },
        usage: { input_tokens: feeds.real },
        runner: runner.name,
        ...(fallback ? { webgpu_fallback: fallback } : {}),
        latency_ms: round(performance.now() - started, 1),
      };
    },
    async release() {
      await embed.release();
      await runner.release();
    },
  };
}

export const dexter = {
  name: 'dexter',
  capability: 'dexter',
  async detect(files) {
    const manifest = await manifestOf(files);
    if (!manifest) return null;
    const variants = [];
    for (const [variant, part] of Object.entries(manifest.variants))
      if ((await files.exists(part.step)) && (await files.exists(part.vision)))
        variants.push(variant);
    if (variants.length === 0) return null;
    return {
      variants,
      defaultVariant: variants.includes(manifest.default_variant)
        ? manifest.default_variant
        : variants[0],
      inputModalities: ['text', 'image'],
      outputModalities: ['actions'],
      contextLength: null,
      manifest,
    };
  },
  async missing(files, info, variant) {
    const part = partOf(info, variant);
    const out = [];
    for (const rel of needed(info, variant)) if (!(await files.exists(rel))) out.push(rel);
    out.push(...(await missingExternal(files, [part.vision, part.step])));
    return out;
  },
  include(info, variant) {
    const part = partOf(info, variant);
    return [
      MANIFEST,
      'processor/*',
      `${part.vision}*`,
      `${part.step}*`,
      info.manifest.embed_tokens.file,
      ...(variant === VARIANT ? [INDEX] : []),
    ];
  },
  async load({ backend, files, variant, info, overrides = {}, webgpu = openWebGpu }) {
    const [tokenizerJson, tokenizerConfig] = await Promise.all(TOKENIZER.map((r) => files.json(r)));
    const host = new DexterHost(new Tokenizer(tokenizerJson, tokenizerConfig));
    const [vocab, hidden] = info.manifest.embed_tokens.shape;
    const { runner, fallback } = await pickRunner({
      backend,
      files,
      variant,
      info,
      overrides,
      webgpu,
    });
    const embed = embedTable(files, info.manifest.embed_tokens.file, { hidden, vocab });
    return createDexter({ host, runner, embed, fallback });
  },
};

dexter.checkOverrides = () => ({});
dexter.check = checkDexter;
