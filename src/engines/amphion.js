import { CONTEXT, SAMPLES, startCall } from '../amphion/call.js';
import { loadGraphs } from '../amphion/graphs.js';
import { loadTalker, talkerFiles } from '../amphion/talker.js';
import { vocabulary } from '../amphion/text.js';
import { createFeatures } from '../parakeet/features.js';

const sizes = ['0.6B', '1.7B', '4B', '9B'];
const sharedFiles = [
  'shared/bundle.json',
  'shared/perception.onnx',
  'shared/perception.bin',
  'shared/mel.bin',
];

async function manifest(files, dir) {
  const path = `${dir}/bundle.json`;
  if (!(await files.exists(path))) return null;
  const config = await files.json(path).catch(() => null);
  if (!Array.isArray(config?.graphs)) return null;
  const names = config.graphs.map((g) => g?.name);
  return names.every((name) => /^(?:layers-\d+|fusion|yield|readout)$/.test(name)) &&
    new Set(names).size === names.length &&
    names.includes('fusion') &&
    names.includes('yield') &&
    names.includes('readout') &&
    names.some((n) => /^layers-\d+$/.test(n)) &&
    config.header &&
    config.preset
    ? config
    : null;
}

function include(info, variant) {
  const graphs = info.bundles[variant].graphs.flatMap(({ name }) => [
    `${name}.onnx`,
    `${name}.bin`,
  ]);
  return [
    ...sharedFiles,
    ...(info.talker ? talkerFiles : []),
    ...['bundle.json', 'tokens.json', 'embeddings.bin', ...graphs].map(
      (name) => `${variant}/${name}`
    ),
  ];
}

export const amphion = {
  name: 'amphionlive',
  capability: 'duplex',
  providers: { node: ['cpu'], web: ['webgpu'] },
  async detect(files) {
    const bundles = {};
    for (const variant of sizes) {
      const config = await manifest(files, variant);
      if (config) bundles[variant] = config;
    }
    const variants = Object.keys(bundles);
    if (!variants.length) return null;
    const talker = await files.exists('talker/bundle.json');
    return {
      variants,
      defaultVariant: variants[0],
      bundles,
      talker,
      inputModalities: ['audio', 'text'],
      outputModalities: ['text', 'tool_calls', ...(talker ? ['audio'] : [])],
      contextLength: CONTEXT,
    };
  },
  include,
  loadTalker,
  async missing(files, info, variant) {
    const missing = [];
    for (const name of include(info, variant)) if (!(await files.exists(name))) missing.push(name);
    return missing;
  },
  async load({ backend, files, info, variant }) {
    const config = info.bundles[variant];
    const shared = await files.json('shared/bundle.json');
    if (shared.graphs?.length !== 1 || shared.graphs[0].name !== 'perception')
      throw new Error('Invalid AmphionLive speech encoder');
    const filters = await files.read('shared/mel.bin');
    const features = createFeatures({
      mel_filters: new Float32Array(filters.buffer, filters.byteOffset, 128 * 257),
    });
    const vocab = vocabulary(await files.json(`${variant}/tokens.json`), config.pad);
    const graphs = await loadGraphs(backend, files, variant, config, shared);
    let talker;
    async function speaker() {
      const { Tokenizer } = await import('@huggingface/tokenizers');
      talker ??= await amphion.loadTalker({ backend, files, Tokenizer });
      return talker;
    }
    return {
      sampleRate: 16000,
      blockSize: SAMPLES,
      speaker: info.talker ? speaker : undefined,
      call: (options) => startCall(graphs.stream(), features.stream(), config, vocab, options),
      release: () => Promise.all([graphs.release(), talker?.release()]),
    };
  },
  checkOverrides: () => ({}),
  async check(instance, { now = () => performance.now() } = {}) {
    const start = now();
    const call = await instance.call();
    try {
      const probabilities = await call.push(new Float32Array(SAMPLES));
      return {
        ok: probabilities.every(Number.isFinite),
        requestMs: now() - start,
        answer: { probabilities },
      };
    } finally {
      call.close();
    }
  },
};
