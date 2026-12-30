import { badRequest } from '../http/errors.js';
import { providerAttempts } from '../ort/providers.js';
import { LIBRARY, openRecognizer } from '../tinyasr/recognizer.js';
import { languageCode } from '../whisper/languages.js';
import { optional } from './optional.js';
import { whisper } from './whisper.js';

const PACK = /^([a-z]{2,3}(?:-[a-z]{2,3})*)\.tzf\.gz$/;
const DEFAULT = 'en-ru-uk';
const VAD = 'silero_vad.onnx.gz';
const PARAGRAPHS = 'tinypar.tpar.gz';
const LANGUAGE_ID = 'tinylid.bin.gz';
const normalize = (language) => language.trim().toLowerCase().replaceAll('_', '-');

function match(languages, language) {
  const tag = normalize(language);
  const code = languageCode(tag) ?? tag;
  return (
    languages.find((l) => normalize(l) === tag) ??
    languages.find((l) => l === code || l.startsWith(`${code}-`))
  );
}

async function published() {
  try {
    return (await optional(LIBRARY)).MODELS;
  } catch (error) {
    if (error.status !== 501) throw error;
    return {};
  }
}

function selectVariant({ variants, packs }, preferred, language) {
  if (typeof language !== 'string' || normalize(language) === 'auto') return preferred;
  const candidates = [preferred, ...variants, DEFAULT, ...Object.keys(packs)];
  return candidates.find((v) => packs[v] && match(packs[v].languages, language)) ?? preferred;
}

function required(variant) {
  return [`${variant}.tzf.gz`, VAD];
}

function include({ prefix }, variant) {
  return [...required(variant), PARAGRAPHS, LANGUAGE_ID].map((file) => prefix + file);
}

async function detect(files) {
  for (const prefix of ['models/', '']) {
    const names = await files.list(prefix);
    const variants = names
      .map((name) => PACK.exec(name)?.[1])
      .filter(Boolean)
      .sort();
    if (!variants.length) continue;
    const packs = await published();
    return {
      variants,
      prefix,
      packs,
      knownVariants: Object.keys(packs),
      defaultVariant: variants.includes(DEFAULT) ? DEFAULT : variants[0],
      inputModalities: ['audio'],
      outputModalities: ['text'],
      contextLength: null,
    };
  }
  return null;
}

function recognizer(asr, hasLid) {
  const { languages } = asr.info;
  function validate({ language, prompt } = {}) {
    if (prompt != null && typeof prompt !== 'string')
      throw badRequest('prompt must be text', 'prompt');
    if (language != null && typeof language !== 'string')
      throw badRequest('language must be a language code', 'language');
    if (!language) return hasLid ? 'auto' : languages[0];
    if (normalize(language) === 'auto') {
      if (!hasLid && languages.length > 1)
        throw badRequest(
          `automatic language selection needs ${LANGUAGE_ID}; specify one of ${languages.join(', ')}`,
          'language'
        );
      return 'auto';
    }
    const selected = match(languages, language);
    if (!selected)
      throw badRequest(
        `language ${language} is not supported by this pack; it transcribes ${languages.join(', ')}`,
        'language'
      );
    return selected;
  }
  return {
    validate,
    release: () => asr.dispose(),
    async transcribe(audio, options = {}) {
      const language = validate(options);
      const { prompt, signal } = options;
      const result = await asr.transcribe(audio, {
        language,
        signal,
        context: prompt ? { description: prompt } : undefined,
      });
      return {
        language: result.language,
        text: result.text,
        duration: result.duration,
        segments: result.segments.map(({ start, end, text }, id) => ({ id, start, end, text })),
        words: result.words
          .filter((w) => w.text.trim())
          .map(({ text, start, end }) => ({ word: text, start, end })),
      };
    },
  };
}

export const tinyasr = {
  name: 'tinyasr',
  capability: 'transcription',
  repo: 'TelegramMessenger/TinyASR',
  backendName: LIBRARY,
  providers: { node: ['webgpu'] },
  providerAttempts(order) {
    return providerAttempts(
      order.map((ep) => (ep === 'cpu' ? 'wasm' : ep)),
      {
        availableProviders: ['webgpu', 'wasm'],
        fallbackProviders: ['wasm'],
      }
    );
  },
  detect,
  selectVariant,
  async downloadFiles({ subfolder, variant }, language) {
    if (subfolder && subfolder !== 'models') return null;
    const pack =
      variant ?? selectVariant({ variants: [], packs: await published() }, DEFAULT, language);
    return include({ prefix: 'models/' }, pack);
  },
  async specialize(files, info) {
    const hasParagraphs = await files.exists(info.prefix + PARAGRAPHS);
    const hasLid = await files.exists(info.prefix + LANGUAGE_ID);
    const languages = Object.fromEntries(info.variants.map((v) => [v, info.packs[v]?.languages]));
    return {
      info: { ...info, hasParagraphs, hasLid },
      key: `paragraphs=${hasParagraphs}+lid=${hasLid}`,
      details: { languages },
    };
  },
  include,
  async missing(files, info, variant) {
    const out = [];
    for (const file of required(variant)) {
      const path = info.prefix + file;
      if (!(await files.exists(path))) out.push(path);
    }
    return out;
  },
  async load({ backend, files, info, variant, create = openRecognizer }) {
    const read = (file) => files.read(info.prefix + file);
    const asr = await create(backend, {
      model: await read(`${variant}.tzf.gz`),
      vad: await read(VAD),
      paragraphs: info.hasParagraphs ? await read(PARAGRAPHS) : false,
      languageId: info.hasLid ? await read(LANGUAGE_ID) : undefined,
    });
    return recognizer(asr, info.hasLid);
  },
  checkOverrides: whisper.checkOverrides,
  check: whisper.check,
};
