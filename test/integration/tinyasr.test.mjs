import assert from 'node:assert/strict';
import { on } from 'node:events';
import { readFile, rm, writeFile } from 'node:fs/promises';
import { after, before, describe, test } from 'node:test';
import { WebSocket } from 'ws';
import { createRuntime, openCatalog, startServer } from '../../src/index.js';
import { FOX, foxWav, pcm24 } from './audio.mjs';
import { hubCache, REPO } from './hub.mjs';

const ID = 'TelegramMessenger/TinyASR';
const EN = `${ID}:en-ru-uk`;
const env = {
  ...process.env,
  ORTLLAMA_EP: process.env.ORTLLAMA_EP || 'wasm',
  ORTLLAMA_MODEL_PATH: '',
};
const catalog = await openCatalog({ env });
const english = await catalog.resolve(EN).catch(() => null);
const french = await catalog.resolve(`${ID}:fr-de`).catch(() => null);
const skip = !english && !env.ORTLLAMA_REQUIRE_MODEL && `${EN} is not cached`;

describe('TinyASR in the Hub cache', () => {
  test('discovers packs by layout, selects one per language and verifies only its files', async (t) => {
    const { cache } = await hubCache(1, {
      'models/en-ru-uk.tzf.gz': 'english',
      'models/fr-de.tzf.gz': 'french',
      'models/silero_vad.onnx.gz': 'vad',
      'models/tinypar.tpar.gz': 'paragraphs',
      'models/tinylid.bin.gz': 'lid',
    });
    t.after(() => rm(cache, { recursive: true, force: true }));
    const cat = await openCatalog({ cache, home: cache, modelPath: [] });
    const [entry] = await cat.list();
    assert.equal(entry.engine, 'tinyasr');
    assert.equal(entry.capability, 'transcription');
    assert.deepEqual(entry.variants, ['en-ru-uk', 'fr-de']);
    assert.deepEqual(entry.details.languages['fr-de'], ['fr', 'de']);
    const en = await cat.resolve(REPO);
    const fr = await cat.resolve(REPO, { language: 'French' });
    assert.equal(fr.variant, 'fr-de');
    assert.equal(en.variant, 'en-ru-uk');
    assert.notEqual(en.key, fr.key);
    assert.equal((await cat.resolve(`${REPO}:fr-de`, { language: 'en' })).key, fr.key);
    assert.match(fr.download, /models\/fr-de\.tzf\.gz/);
    assert.doesNotMatch(fr.download, /en-ru-uk/);
    const runtime = createRuntime({ env, backend: async () => ({ track: 'node' }) });
    await writeFile(fr.files.path('models/fr-de.tzf.gz'), 'damaged');
    await assert.rejects(runtime.acquire(fr), {
      code: 'model_corrupt',
      message: /fr-de\.tzf\.gz.*--force-download/,
    });
  });

  test('gives a targeted download command for a cold cache, missing VAD or a new language', async (t) => {
    const { cache } = await hubCache(1, { 'models/en-ru-uk.tzf.gz': 'english' });
    t.after(() => rm(cache, { recursive: true, force: true }));
    const cat = await openCatalog({ cache, home: cache, modelPath: [] });
    await assert.rejects(cat.resolve(ID, { language: 'de' }), {
      code: 'model_not_found',
      message:
        /hf download TelegramMessenger\/TinyASR --include 'models\/fr-de\.tzf\.gz'.*silero_vad.*tinypar.*tinylid/,
    });
    await assert.rejects(cat.resolve(REPO), {
      code: 'model_incomplete',
      message: /missing 1 file.*silero_vad\.onnx\.gz.*hf download/,
    });
    await assert.rejects(cat.resolve(REPO, { language: 'es' }), {
      code: 'model_incomplete',
      message: /hf download .*'models\/en-es-it-pt\.tzf\.gz'/,
    });
    await assert.rejects(cat.resolve(`${REPO}:unknown`), { code: 'variant_not_found' });
  });
});

describe('TinyASR transcription with cached weights', { skip }, () => {
  let server;
  let fox;

  before(async () => {
    fox = await foxWav();
    server = await startServer({ catalog, env, port: 0, apiKey: '' });
  });
  after(() => server?.close());

  function post(fields, data = fox) {
    const form = new FormData();
    form.set('file', new Blob([data], { type: 'audio/wav' }), 'speech.wav');
    for (const [k, v] of Object.entries({ model: EN, ...fields })) form.set(k, v);
    return fetch(`${server.url}/v1/audio/transcriptions`, { method: 'POST', body: form });
  }

  test('returns punctuated words in seconds and reuses the loaded pack for subtitles', async () => {
    const response = await post({
      language: 'en',
      response_format: 'verbose_json',
      'timestamp_granularities[]': 'word',
    });
    const result = await response.json();
    assert.equal(response.status, 200, JSON.stringify(result));
    assert.match(result.text.toLowerCase(), FOX);
    assert.match(result.text, /^The .*dog[.!?]+$/);
    assert.equal(result.language, 'en');
    assert.equal(result.words.map((w) => w.word).join(' '), result.text);
    assert.equal(result.words.length, 9);
    for (const [i, w] of result.words.entries()) {
      assert.ok(w.start >= (result.words[i - 1]?.end ?? 0));
      assert.ok(w.end > w.start && w.end <= result.duration);
    }
    assert.equal(result.segments[0].id, 0);
    const [entry] = server.runtime.loaded.values();
    assert.equal(entry.backend, 'tinyasr-webgpu');
    assert.equal(entry.variant, 'en-ru-uk');
    assert.ok(entry.modelBytes > 30_000_000);
    const srt = await post({ response_format: 'srt', language: 'English' });
    assert.match(await srt.text(), /^1\n00:00:00,\d{3} --> 00:00:02,\d{3}\nThe quick brown fox/);
    assert.equal(server.runtime.loaded.get(entry.key), entry);
  });

  test('uses cached TinyLID for auto and rejects languages outside a pinned pack', async () => {
    const response = await post({ language: 'auto' });
    const result = await response.json();
    if (english.info.hasLid) {
      assert.equal(result.language, 'en');
      assert.match(result.text.toLowerCase(), FOX);
    } else {
      assert.equal(response.status, 400);
      assert.match(result.error.message, /tinylid/);
    }
    const invalid = await post({ language: 'fr' });
    assert.equal(invalid.status, 400);
    assert.equal((await invalid.json()).error.param, 'language');
  });

  test('selects a second cached pack from the language field', {
    skip: !french && 'no fr-de pack',
  }, async () => {
    const clip = await readFile(new URL('../../fixtures/audio/french.wav', import.meta.url));
    const result = await (await post({ model: ID, language: 'fr' }, clip)).json();
    assert.equal(result.language, 'fr');
    assert.match(result.text, /bonjour à tous/i);
    assert.match(result.text, /Paris/);
    assert.ok(server.runtime.ps().some((m) => m.variant === 'fr-de'));
  });

  test('completes a manually committed realtime turn', { timeout: 30000 }, async (t) => {
    const socket = new WebSocket(
      `${server.url.replace('http', 'ws')}/v1/realtime?intent=transcription`,
      'realtime'
    );
    t.after(() => socket.close());
    const send = (event) => socket.send(JSON.stringify(event));
    const input = { transcription: { model: ID, language: 'en' }, turn_detection: null };
    for await (const [data] of on(socket, 'message', { signal: t.signal, close: ['close'] })) {
      const event = JSON.parse(data);
      assert.notEqual(event.type, 'error', JSON.stringify(event));
      if (event.type === 'session.created')
        send({ type: 'session.update', session: { audio: { input } } });
      if (event.type === 'session.updated') {
        send({
          type: 'input_audio_buffer.append',
          audio: Buffer.from(pcm24(fox)).toString('base64'),
        });
        send({ type: 'input_audio_buffer.commit' });
      }
      if (event.type === 'conversation.item.input_audio_transcription.completed') {
        assert.match(event.transcript.toLowerCase(), FOX);
        return;
      }
    }
    assert.fail('socket closed before transcription completed');
  });
});
