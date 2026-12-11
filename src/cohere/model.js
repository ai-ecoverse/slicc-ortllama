import { createFeatures } from '../parakeet/features.js';
import { argmax } from '../parakeet/model.js';
import { LANGUAGES, languageCode } from '../whisper/languages.js';
import { floats, LanguageError, logSumExp } from '../whisper/model.js';
import { mostlyCjk, timeWords, wordsOf } from './align.js';

export class PromptError extends RangeError {}

const NO_SPACE = new Set(['ja', 'zh']);
const PAUSE_SECONDS = 0.5;
const SENTENCE_END = /[.?!\u3002\uff1f\uff01]$/u;

function abortError(signal) {
  return signal.reason instanceof Error
    ? signal.reason
    : new DOMException('the request was aborted', 'AbortError');
}

export function dither(samples, amount) {
  if (!(amount > 0)) return samples;
  const out = Float32Array.from(samples);
  let state = samples.length >>> 0 || 1;
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297;
  };
  for (let i = 0; i < out.length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(next()));
    const angle = 2 * Math.PI * next();
    out[i] += amount * radius * Math.cos(angle);
    if (i + 1 < out.length) out[i + 1] += amount * radius * Math.sin(angle);
  }
  return out;
}

export function splitAudio(audio, preprocessor) {
  const rate = preprocessor.sampling_rate;
  const size = Math.max(1, Math.round((preprocessor.max_audio_clip_s ?? 35) * rate));
  const context = Math.max(1, Math.round((preprocessor.overlap_chunk_second ?? 5) * rate));
  const window = preprocessor.min_energy_window_samples ?? 1600;
  if (audio.length <= size) return [[0, audio.length]];
  const out = [];
  let at = 0;
  while (at < audio.length) {
    if (at + size >= audio.length) {
      out.push([at, audio.length]);
      break;
    }
    const from = Math.max(at, at + size - context);
    const to = Math.min(at + size, audio.length);
    let cut = Math.floor((from + to) / 2);
    if (to - from > window) {
      let quietest = Number.POSITIVE_INFINITY;
      for (let i = 0; i < to - from - window; i += window) {
        let energy = 0;
        for (let j = from + i; j < from + i + window; j++) energy += audio[j] * audio[j];
        if (energy < quietest) {
          quietest = energy;
          cut = from + i;
        }
      }
    }
    cut = Math.max(at + 1, Math.min(cut, audio.length));
    out.push([at, cut]);
    at = cut;
  }
  return out;
}

function pastShape(session, name, fallback) {
  const shape = session.inputMetadata?.find?.((m) => m.name === name)?.shape ?? [];
  return {
    heads: Number.isInteger(shape[1]) ? shape[1] : fallback.heads,
    dim: Number.isInteger(shape[3]) ? shape[3] : fallback.dim,
    type: session.inputMetadata?.find?.((m) => m.name === name)?.type ?? 'float32',
  };
}

export function createDecoder(ort, session, config) {
  const decoder = config.decoder_config;
  const layers = session.inputNames.filter((n) =>
    /^past_key_values\.\d+\.decoder\.key$/.test(n)
  ).length;
  const fallback = {
    decoder: { heads: decoder.num_key_value_heads, dim: decoder.head_dim },
    encoder: { heads: decoder.num_attention_heads, dim: decoder.head_dim },
  };
  const empties = {};
  for (const kind of ['decoder', 'encoder']) {
    const { heads, dim, type } = pastShape(
      session,
      `past_key_values.0.${kind}.key`,
      fallback[kind]
    );
    empties[kind] = new ort.Tensor(
      type,
      type === 'float16' ? new Uint16Array(0) : new Float32Array(0),
      [1, heads, 0, dim]
    );
  }
  const branch = session.inputNames.includes('use_cache_branch');
  return async function forward(tokens, hidden, past) {
    const feeds = {
      input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, tokens.length]),
      encoder_hidden_states: hidden,
      ...(branch ? { use_cache_branch: new ort.Tensor('bool', [past !== null], [1]) } : {}),
    };
    for (let i = 0; i < layers; i++)
      for (const kind of ['decoder', 'encoder'])
        for (const part of ['key', 'value'])
          feeds[`past_key_values.${i}.${kind}.${part}`] = past
            ? past[`present.${i}.${kind}.${part}`]
            : empties[kind];
    const out = await session.run(feeds);
    const next = {};
    for (let i = 0; i < layers; i++)
      for (const part of ['key', 'value']) {
        const enc = `present.${i}.encoder.${part}`;
        next[`present.${i}.decoder.${part}`] = out[`present.${i}.decoder.${part}`];
        next[enc] = past ? past[enc] : out[enc];
      }
    const vocab = out.logits.dims.at(-1);
    const logits = floats(out.logits);
    return { logits: logits.subarray(logits.length - vocab), past: next };
  };
}

export function promptIds(processor, tokenizer, language, mode) {
  const { prompt_template: template, prompt_slots: slots } = processor;
  const values = { language, transcript_mode: mode };
  return template.map((token) => {
    const name = token.replace(/\{(\w+)\}/g, (_, slot) => {
      const value = values[slot] ?? slots[slot].default;
      return value ?? slots[slot].auto;
    });
    return tokenizer.token_to_id(name);
  });
}

function segmentsOf(words, times, { offset, end, seek, avgLogprob, noSpace, seconds, first }) {
  const groups = [];
  let pending = [];
  let last = null;
  for (let i = 0; i < words.length; i++) {
    const time = times[i];
    if (!time) {
      if (groups.length > 0) groups.at(-1).words.push(words[i]);
      else pending.push(words[i]);
      continue;
    }
    const start = Math.min(end, offset + time[0] * seconds);
    const stop = Math.min(end, offset + time[1] * seconds);
    if (!last || start - last.stop >= PAUSE_SECONDS || SENTENCE_END.test(last.text))
      groups.push({ start, stop, words: [...pending, words[i]] });
    else {
      groups.at(-1).words.push(words[i]);
      groups.at(-1).stop = Math.max(groups.at(-1).stop, stop);
    }
    pending = [];
    last = { stop, text: groups.at(-1).words.at(-1).text };
  }
  if (groups.length === 0 && pending.length > 0)
    groups.push({ start: offset, stop: end, words: pending });
  return groups.map((g, i) => {
    const text = g.words.map((w) => w.text).join(noSpace ? '' : ' ');
    return {
      id: first + i,
      seek,
      start: g.start,
      end: Math.max(g.start, g.stop),
      text: noSpace ? text : ` ${text}`,
      tokens: g.words.flatMap((w) => w.ids),
      temperature: 0,
      avg_logprob: avgLogprob,
    };
  });
}

export function createCohere({
  ort,
  encoder,
  decoder,
  tokenizer,
  alignment,
  config,
  generation,
  preprocessor,
  processor,
}) {
  const features = createFeatures(preprocessor);
  const seconds = features.hop / features.rate;
  const forward = createDecoder(ort, decoder, config);
  const languages = processor.prompt_slots.language.values;
  const mode = processor.prompt_slots.transcript_mode.default;
  const eos = new Set([generation.eos_token_id].flat());
  const maxLength = generation.max_length ?? 512;
  const special = new Set(tokenizer.all_special_ids);
  const blank = alignment.token_to_id('\u2581');
  const inputName = encoder.inputNames[0];

  function check({ language = null, prompt = null } = {}) {
    if (prompt)
      throw new PromptError(
        'this model takes no prompt: it is conditioned only on the language and transcript mode'
      );
    if (!language) return null;
    const code = languageCode(language);
    if (!languages.includes(code))
      throw new LanguageError(
        `language ${language} is not supported by this model; it transcribes ${languages.join(', ')}`
      );
    return code;
  }

  async function encode(samples) {
    const { features: data, valid } = features.compute(dither(samples, preprocessor.dither));
    const out = await encoder.run({
      [inputName]: new ort.Tensor('float32', data.subarray(0, valid * features.mels), [
        1,
        valid,
        features.mels,
      ]),
    });
    return {
      hidden: out.last_hidden_state,
      timestamps: out.word_timestamp_logits,
      boundary: out.word_boundary_logits,
      frames: valid,
    };
  }

  async function generate(hidden, prompt, signal) {
    let step = await forward(prompt, hidden, null);
    const ids = [];
    let sum = 0;
    while (prompt.length + ids.length < maxLength) {
      if (signal?.aborted) throw abortError(signal);
      const next = argmax(step.logits);
      sum += step.logits[next] - logSumExp(step.logits);
      if (eos.has(next)) break;
      ids.push(next);
      if (prompt.length + ids.length >= maxLength) break;
      step = await forward([next], hidden, step.past);
    }
    return { ids, avgLogprob: sum / (ids.length + 1) };
  }

  return {
    multilingual: true,
    languages,
    validate: check,
    async transcribe(audio, { language = null, prompt = null, timestamps = true, signal } = {}) {
      const code = check({ language, prompt });
      const ids = promptIds(processor, tokenizer, code, mode);
      const texts = [];
      const segments = [];
      for (const [from, to] of splitAudio(audio, preprocessor)) {
        if (signal?.aborted) throw abortError(signal);
        if (to - from < features.hop) continue;
        const encoded = await encode(audio.subarray(from, to));
        const result = await generate(encoded.hidden, ids, signal);
        const text = tokenizer.decode(result.ids, { skip_special_tokens: true }).trim();
        if (!text) continue;
        texts.push(text);
        const noSpace = code ? NO_SPACE.has(code) : mostlyCjk(text);
        const words = wordsOf(result.ids, tokenizer, { noSpace, special });
        const times = timestamps
          ? timeWords(words, {
              alignment,
              blank,
              timestamps: floats(encoded.timestamps),
              boundary: floats(encoded.boundary),
              frames: encoded.frames,
              vocab: encoded.timestamps.dims.at(-1),
              processor,
            })
          : words.map(() => null);
        segments.push(
          ...segmentsOf(words, times, {
            offset: from / features.rate,
            end: to / features.rate,
            seek: Math.round(from / features.hop),
            avgLogprob: result.avgLogprob,
            noSpace,
            seconds,
            first: segments.length,
          })
        );
      }
      const noSpace = code ? NO_SPACE.has(code) : mostlyCjk(texts.join(''));
      return {
        text: texts.join(noSpace ? '' : ' '),
        language: code ? LANGUAGES[code] : null,
        duration: audio.length / features.rate,
        segments,
      };
    },
    async release() {
      await encoder.release?.();
      await decoder.release?.();
    },
  };
}
