import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { after, before, describe, test } from 'node:test';
import { listen } from '@ai-ecoverse/pi-audio';
import { registerOpenAI } from '@ai-ecoverse/pi-audio/openai';
import { concat, decodeWav, encodePcm16, wavHeader } from '../../src/audio/pcm.js';
import { readFixtures } from '../../src/cli.js';
import { wordErrorRate } from '../../src/engines/whisper.js';
import { createRuntime, openCatalog, startServer } from '../../src/index.js';
import { realtimeTranscriptionModel } from '../../src/pi-audio.js';
import { FOX, foxWav, pcm24 } from './audio.mjs';

const COHERE = process.env.ORTLLAMA_TEST_COHERE ?? 'onnx-community/cohere-transcribe-2.0-nano-ONNX';
const VAD = 'onnx-community/silero-vad';
const CPU = { ...process.env, ORTLLAMA_MODEL_PATH: '', ORTLLAMA_EP: 'cpu' };
const SHIPPED = new URL('../../fixtures/', import.meta.url);

const catalog = await openCatalog({ env: CPU });
const resolve = (id) => catalog.resolve(id).catch(() => null);
const model = await resolve(COHERE);
const vad = await resolve(VAD);
const skip =
  !model && !process.env.ORTLLAMA_REQUIRE_MODEL && `${COHERE} is not in the Hugging Face cache`;

function socket(url, protocols) {
  const ws = new WebSocket(url, protocols);
  const events = [];
  const waiters = [];
  ws.addEventListener('message', (m) => {
    events.push(JSON.parse(m.data));
    for (const w of waiters.splice(0)) w();
  });
  const next = async (...types) => {
    for (;;) {
      const found = events.find((e) => types.includes(e.type));
      if (found) {
        events.splice(events.indexOf(found), 1);
        return found;
      }
      await new Promise((resolve) => waiters.push(resolve));
    }
  };
  const opened = new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve);
    ws.addEventListener('error', reject);
  });
  return { ws, next, opened, send: (e) => ws.send(JSON.stringify(e)) };
}

describe('Cohere Transcribe 2 transcription', { skip }, () => {
  test('lists the export on its engine with the cached variants', async () => {
    const entry = (await catalog.list()).find((m) => m.id === COHERE);
    assert.equal(entry.engine, 'cohere-transcribe');
    assert.equal(entry.capability, 'transcription');
    assert.ok(entry.variants.includes(entry.defaultVariant));
    if (entry.variants.includes('q4')) assert.equal(entry.defaultVariant, 'q4');
    assert.deepEqual(entry.inputModalities, ['audio']);
    assert.ok(model.engine.include(model.info, 'q4f16').includes('onnx/encoder_model_q4f16.onnx*'));
  });

  test('passes its shipped check fixtures on the CPU', async () => {
    const found = await readFixtures(new URL(`${COHERE}.json`, SHIPPED).pathname);
    const runtime = createRuntime({ env: CPU, keepAlive: '0' });
    try {
      const entry = await runtime.acquire(model);
      const result = await model.engine.check(entry.instance, { fixtures: found.fixtures });
      assert.ok(result.ok, result.summary);
      assert.equal(result.answer.text, '');
      for (const r of result.results) assert.ok(r.wer <= 0.05, `${r.name}: ${r.text}`);
    } finally {
      await runtime.close();
    }
  });
});

describe('Cohere Transcribe 2 over HTTP and realtime', { skip }, () => {
  let server;
  let fox;
  let unregister;

  const post = (fields, data = fox, name = 'fox.wav') => {
    const form = new FormData();
    form.set('file', new Blob([data]), name);
    form.set('model', COHERE);
    for (const [k, v] of Object.entries(fields)) form.set(k, v);
    return fetch(`${server.url}/v1/audio/transcriptions`, { method: 'POST', body: form });
  };

  before(async () => {
    fox = await foxWav();
    server = await startServer({
      env: { ...process.env, ORTLLAMA_API_KEY: '', ORTLLAMA_MODEL_PATH: '' },
      port: 0,
    });
    unregister = registerOpenAI();
  });
  after(async () => {
    unregister?.();
    await server?.close();
  });

  test('answers every response format with word-timed segments', async () => {
    const json = await (await post({ language: 'en' })).json();
    assert.match(json.text.toLowerCase(), FOX);
    assert.equal(json.language, 'english');
    const verbose = await (await post({ response_format: 'verbose_json', language: 'en' })).json();
    assert.equal(verbose.task, 'transcribe');
    assert.equal(verbose.segments.length, 1);
    const [segment] = verbose.segments;
    assert.equal(segment.text.trim(), verbose.text);
    assert.ok(segment.start >= 0 && segment.start < 0.3, `${segment.start}`);
    assert.ok(segment.end > 2 && segment.end <= verbose.duration, `${segment.end}`);
    assert.ok(segment.tokens.length > 5);
    assert.ok(segment.avg_logprob < 0);
    assert.equal(await (await post({ response_format: 'text' })).text(), `${json.text}\n`);
    const srt = await (await post({ response_format: 'srt' })).text();
    assert.match(srt, /^1\n00:00:00,\d{3} --> 00:00:02,\d{3}\nThe quick brown fox/);
    const vtt = await (await post({ response_format: 'vtt' })).text();
    assert.match(vtt, /^WEBVTT\n\n00:00:00\.\d{3} --> 00:00:02\.\d{3}\nThe quick brown fox/);
  });

  test('reports no language when it was not named, since the model does not say', async () => {
    const json = await (await post({})).json();
    assert.match(json.text.toLowerCase(), FOX);
    assert.equal(json.language, null);
  });

  test('refuses a language it was not trained on and any prompt', async () => {
    const russian = await post({ language: 'ru' });
    assert.equal(russian.status, 400);
    const { error } = await russian.json();
    assert.equal(error.param, 'language');
    assert.match(error.message, /not supported by this model; it transcribes ar, de/);
    const hindi = await post({ language: 'hi' });
    assert.equal(hindi.status, 400);
    assert.match((await hindi.json()).error.message, /language hi is not supported/);
    const prompted = await post({ prompt: 'Cohere, ortllama' });
    assert.equal(prompted.status, 400);
    assert.equal((await prompted.json()).error.param, 'prompt');
    assert.equal((await post({ language: 'German' })).status, 200);
  });

  test('decodes French and Spanish', async () => {
    const { fixtures } = JSON.parse(
      await readFile(new URL(`${COHERE}.json`, SHIPPED), 'utf8').catch(() => '{"fixtures":[]}')
    );
    for (const name of ['french', 'spanish']) {
      const clip = fixtures.find((f) => f.name === name);
      if (!clip) continue;
      const data = await readFile(new URL(`audio/${name}.wav`, SHIPPED));
      const json = await (await post({ language: clip.language }, data, `${name}.wav`)).json();
      assert.ok(wordErrorRate(clip.text, json.text) <= 0.1, json.text);
    }
  });

  test('hears nothing in long digital silence', async () => {
    const silence = encodePcm16(new Float32Array(16000 * 30));
    const wav = concat([wavHeader(16000, silence.length), silence]);
    const json = await (await post({ language: 'en' }, wav, 'silence.wav')).json();
    assert.equal(json.text, '');
  });

  test('cuts audio over 35 seconds into chunks at a quiet point', async () => {
    const { samples, rate } = decodeWav(await readFile(new URL('audio/lighthouse.wav', SHIPPED)));
    const twice = new Float32Array(samples.length * 2);
    twice.set(samples);
    twice.set(samples, samples.length);
    const pcm = encodePcm16(twice);
    const wav = concat([wavHeader(rate, pcm.length), pcm]);
    const long = await (
      await post({ response_format: 'verbose_json', language: 'en' }, wav, 'l.wav')
    ).json();
    assert.ok(long.duration > 60);
    assert.ok(long.segments.some((s) => s.seek > 0));
    for (let i = 1; i < long.segments.length; i++)
      assert.ok(long.segments[i].start >= long.segments[i - 1].end - 0.01, `segment ${i}`);
    assert.ok(long.segments.at(-1).end > 60 && long.segments.at(-1).end <= long.duration);
    assert.equal(long.text.match(/lighthouse/gi)?.length, 2, long.text);
  });

  test('refuses an unsupported language at session.update', async () => {
    const url = `${server.url.replace('http', 'ws')}/v1/realtime?intent=transcription`;
    const s = socket(url, ['realtime']);
    await s.opened;
    await s.next('session.created');
    const update = (language) =>
      s.send({
        type: 'session.update',
        session: {
          type: 'transcription',
          audio: { input: { transcription: { model: COHERE, language }, turn_detection: null } },
        },
      });
    update('ru');
    const refused = await s.next('error', 'session.updated');
    assert.equal(refused.type, 'error');
    assert.equal(refused.error.param, 'session.audio.input.transcription.language');
    update('en');
    const updated = await s.next('error', 'session.updated');
    assert.equal(updated.type, 'session.updated');
    assert.equal(updated.session.audio.input.transcription.language, 'en');
    s.ws.close();
  });

  test('transcribes a realtime turn that Silero VAD detects', {
    skip: !vad && 'no VAD',
  }, async () => {
    const pcm = pcm24(await foxWav(), { before: 0.5, after: 1 });
    const format = { encoding: 'pcm16', sampleRate: 24000, channels: 1 };
    async function* chunks() {
      for (let at = 0; at < pcm.length; at += 960)
        yield { data: pcm.subarray(at, at + 960), format, timestamp: at / 48000 };
    }
    const live = realtimeTranscriptionModel({ id: COHERE, baseUrl: `${server.url}/v1` });
    const result = await listen(live, chunks(), { apiKey: 'x' }).result();
    assert.match(result.text.toLowerCase(), FOX);
  });
});
