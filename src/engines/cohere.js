import { Tokenizer } from '@huggingface/tokenizers';
import { toMono16k } from '../audio/pcm.js';
import { createCohere, PromptError } from '../cohere/model.js';
import { badRequest } from '../http/errors.js';
import { LanguageError } from '../whisper/model.js';
import { missingExternal } from './external.js';
import { openSession } from './parakeet.js';
import { WHISPER_VARIANTS, wordErrorRate } from './whisper.js';

const CONFIGS = [
  'config.json',
  'generation_config.json',
  'preprocessor_config.json',
  'processor_config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'alignment_tokenizer/tokenizer.json',
  'alignment_tokenizer/tokenizer_config.json',
];

const PREFERRED = ['q4', 'q4f16', 'fp32'];
const SMALL_LAYERS = 24;

const encoderFile = (variant) => `onnx/encoder_model${WHISPER_VARIANTS[variant]}.onnx`;
const decoderFile = (variant) => `onnx/decoder_model_merged${WHISPER_VARIANTS[variant]}.onnx`;

async function configOf(files) {
  if (!(await files.exists('config.json'))) return null;
  try {
    const config = await files.json('config.json');
    return config?.model_type === 'cohere_asr_v2' ? config : null;
  } catch {
    return null;
  }
}

function wrap(error) {
  if (error instanceof LanguageError) return badRequest(error.message, 'language');
  if (error instanceof PromptError) return badRequest(error.message, 'prompt');
  return error;
}

export const cohere = {
  name: 'cohere-transcribe',
  capability: 'transcription',
  providers: (info) =>
    (info?.config?.encoder_config?.num_hidden_layers ?? 0) <= SMALL_LAYERS ? { node: ['cpu'] } : {},
  async detect(files) {
    const config = await configOf(files);
    if (!config) return null;
    const variants = [];
    for (const variant of Object.keys(WHISPER_VARIANTS)) {
      if ((await files.exists(encoderFile(variant))) && (await files.exists(decoderFile(variant))))
        variants.push(variant);
    }
    if (variants.length === 0) return null;
    return {
      variants,
      defaultVariant: PREFERRED.find((v) => variants.includes(v)) ?? variants[0],
      inputModalities: ['audio'],
      outputModalities: ['text'],
      contextLength: null,
      config,
    };
  },
  async missing(files, _info, variant) {
    const graphs = [encoderFile(variant), decoderFile(variant)];
    const out = [];
    for (const rel of [...CONFIGS, ...graphs]) if (!(await files.exists(rel))) out.push(rel);
    out.push(...(await missingExternal(files, graphs)));
    return out;
  },
  include(_info, variant) {
    return [
      '*.json',
      'alignment_tokenizer/*.json',
      `${encoderFile(variant)}*`,
      `${decoderFile(variant)}*`,
    ];
  },
  async load({ backend, files, variant, info, create = openSession }) {
    const [
      generation,
      preprocessor,
      processor,
      tokenizer,
      tokenizerConfig,
      alignment,
      alignConfig,
    ] = await Promise.all(CONFIGS.slice(1).map((rel) => files.json(rel)));
    const encoder = await create(backend, files, encoderFile(variant));
    let decoder;
    try {
      decoder = await create(backend, files, decoderFile(variant));
    } catch (error) {
      await encoder.release?.();
      throw error;
    }
    const model = createCohere({
      ort: backend.ort,
      encoder,
      decoder,
      tokenizer: new Tokenizer(tokenizer, tokenizerConfig),
      alignment: new Tokenizer(alignment, alignConfig),
      config: info.config,
      generation,
      preprocessor,
      processor,
    });
    return {
      ...model,
      validate(options) {
        try {
          model.validate(options);
        } catch (error) {
          throw wrap(error);
        }
      },
      async transcribe(audio, options) {
        try {
          return await model.transcribe(audio, options);
        } catch (error) {
          throw wrap(error);
        }
      },
    };
  },
};

cohere.checkOverrides = () => ({});

const SMOKE_SECONDS = 5;
const TOLERANCE = 0.1;

cohere.check = async (instance, { fixtures, now = () => performance.now() } = {}) => {
  const smoke = new Float32Array(SMOKE_SECONDS * 16000);
  for (let i = 0; i < smoke.length; i++) smoke[i] = 0.1 * Math.sin((2 * Math.PI * 440 * i) / 16000);
  const started = now();
  const answer = await instance.transcribe(smoke);
  const requestMs = now() - started;
  const rtf = requestMs / 1000 / SMOKE_SECONDS;
  if (!fixtures) return { ok: true, requestMs, rtf, answer };
  const results = [];
  for (const f of fixtures) {
    const audio = toMono16k(new Uint8Array(Buffer.from(f.audio, 'base64')), f.type ?? 'audio/wav');
    const t = now();
    const got = await instance.transcribe(audio, { language: f.language });
    const ms = now() - t;
    const drift = wordErrorRate(f.heard, got.text);
    results.push({
      name: f.name,
      wer: wordErrorRate(f.text, got.text),
      drift,
      text: got.text,
      rtf: ms / 1000 / (audio.length / 16000),
      ok: drift <= TOLERANCE,
    });
  }
  const mean = (key) => results.reduce((s, r) => s + r[key], 0) / Math.max(1, results.length);
  const worst = results.reduce((a, b) => (b.drift > a.drift ? b : a), results[0]);
  const wrong = results.filter((r) => !r.ok).map((r) => r.name);
  return {
    requestMs,
    rtf,
    answer,
    results,
    summary: `fixtures: ${results.length} clips, mean WER ${mean('wer').toFixed(3)}, mean change from the reference ${mean('drift').toFixed(3)}, worst ${worst?.drift.toFixed(3) ?? '0'} (${worst?.name ?? '-'})${wrong.length > 0 ? `, failed ${wrong.join(', ')}` : ''}`,
    ok: wrong.length === 0,
  };
};
