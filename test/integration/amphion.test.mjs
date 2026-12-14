import assert from 'node:assert/strict';
import { once } from 'node:events';
import { readFile, rm } from 'node:fs/promises';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { Tokenizer } from '@huggingface/tokenizers';
import voice from 'espeak-ng';
import { captions } from '../../demo/amphion/captions.js';
import { echoFilter, inputQueue } from '../../demo/amphion/echo.js';
import { demoServer } from '../../demo/amphion/server.mjs';
import { instructions, requestsRoll, rollGuard, tools } from '../../demo/amphion/tools.js';
import { transcriber } from '../../demo/amphion/transcribe.js';
import { startCall } from '../../src/amphion/call.js';
import { talkerFiles } from '../../src/amphion/talker.js';
import { toMono16k } from '../../src/audio/pcm.js';
import { createRuntime, openCatalog } from '../../src/index.js';
import { loadBackend } from '../../src/ort/node.js';
import { loadBackend as webBackend } from '../../src/ort/web.js';
import { forwardPatches, speech } from '../../src/realtime/speech.js';
import { addGraph, hubCache, REPO, SHA, weights } from './hub.mjs';

const names = ['layers-0', 'fusion', 'yield', 'readout'];
const manifest = JSON.stringify({
  graphs: names.map((name) => ({ name })),
  preset: {},
  header: [10],
});
const files = {
  '0.6B/bundle.json': manifest,
  '0.6B/tokens.json': '[]',
  '0.6B/embeddings.bin': 'weights',
  'shared/bundle.json': '{}',
  'shared/mel.bin': 'bank',
  'shared/perception.bin': 'parameters',
  'shared/perception.onnx': 'encoder',
  '1.7B/bundle.json': manifest,
  'other.bin': 'private',
};
for (const name of names) {
  files[`0.6B/${name}.onnx`] = 'graph';
  files[`0.6B/${name}.bin`] = 'parameters';
}

const id = process.env.AMPHION_TEST_MODEL ?? 'mohsenvand/AmphionLive-1.0-WebGPU:1.7B';
const catalog = await openCatalog();
const model = await catalog.resolve(id).catch(() => null);
const skip = !model && !process.env.ORTLLAMA_REQUIRE_MODEL && id + ' is not cached';

test('AmphionLive lists complete Thinkers and serves each with shared audio and optional captions', async (t) => {
  const larger = Object.fromEntries(
    Object.entries(files)
      .filter(([name]) => name.startsWith('0.6B/'))
      .map(([name, value]) => [name.replace('0.6B/', '4B/'), value])
  );
  const { cache } = await hubCache(1, { ...files, ...larger });
  t.after(() => rm(cache, { recursive: true, force: true }));
  const asr = await hubCache(1, {
    'config.json': JSON.stringify({ model_type: 'whisper' }),
    'generation_config.json': '{}',
    'preprocessor_config.json': '{}',
    'tokenizer.json': '{}',
    'hidden.json': '{}',
    'onnx/encoder_model_quantized.onnx': 'encoder',
    'onnx/decoder_model_merged_quantized.onnx': 'decoder',
  });
  t.after(() => rm(asr.cache, { recursive: true, force: true }));
  const nano = await hubCache(1, {
    'config.json': JSON.stringify({ model_type: 'cohere_asr_v2' }),
    'generation_config.json': '{}',
    'preprocessor_config.json': '{}',
    'processor_config.json': '{}',
    'tokenizer.json': '{}',
    'tokenizer_config.json': '{}',
    'alignment_tokenizer/tokenizer.json': '{}',
    'alignment_tokenizer/tokenizer_config.json': '{}',
    'hidden.json': '{}',
    'onnx/encoder_model_q4f16.onnx': addGraph('encoder_model_q4f16.onnx_data'),
    'onnx/encoder_model_q4f16.onnx_data': weights,
    'onnx/decoder_model_merged_q4f16.onnx': addGraph('decoder_model_merged_q4f16.onnx_data'),
    'onnx/decoder_model_merged_q4f16.onnx_data': weights,
    'onnx/encoder_model_q4.onnx': 'other',
  });
  t.after(() => rm(nano.cache, { recursive: true, force: true }));
  const catalog = await openCatalog({ cache, home: cache, modelPath: [] });
  const whisper = await openCatalog({ cache: asr.cache, home: asr.cache, modelPath: [] });
  const cohere = await openCatalog({ cache: nano.cache, home: nano.cache, modelPath: [] });
  const [entry] = await catalog.list();
  assert.equal(entry.capability, 'duplex');
  assert.equal(entry.defaultVariant, '0.6B');
  await assert.rejects(catalog.resolve(REPO + ':1.7B'), /1.7B\/tokens.json/);
  const models = {
    resolve(name) {
      if (name === 'asr') return whisper.resolve(REPO);
      if (name === 'nano') return cohere.resolve(REPO);
      return catalog.resolve(name);
    },
  };
  await assert.rejects(demoServer(models, REPO, null, REPO), /Expected cached/);
  await assert.rejects(demoServer(models, REPO, null, 'asr,asr'), /Duplicate caption/);
  const server = await demoServer(models, REPO, null, 'asr,nano');
  t.after(() => server.close());
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = 'http://127.0.0.1:' + server.address().port;
  const app = await fetch(base);
  assert.match(app.headers.get('content-type'), /text\/html/);
  assert.equal(app.headers.get('cross-origin-opener-policy'), 'same-origin');
  assert.equal(app.headers.get('cross-origin-embedder-policy'), 'require-corp');
  assert.match(await app.text(), /AmphionLive/);
  for (const asset of [
    'echo.js',
    'speech.js',
    'tokenizers.mjs',
    'src/amphion/talker.js',
    'captions.js',
    'transcribe.js',
    'src/cohere/align.js',
    'src/cohere/model.js',
    'src/parakeet/model.js',
    'src/whisper/model.js',
    'src/whisper/languages.js',
    'src/whisper/tokenizer.js',
  ])
    assert.equal((await fetch(base + '/' + asset)).status, 200);
  const { sizes, talker, variants, captions } = await (await fetch(base + '/model')).json();
  assert.deepEqual(Object.keys(variants), ['0.6B', '4B']);
  assert.equal(captions.sizes['onnx/encoder_model_quantized.onnx'], 7);
  assert.equal(captions.sizes['hidden.json'], undefined);
  assert.equal(captions.engine, 'whisper');
  const other = await (await fetch(base + '/model?variant=4B&captions=cohere')).json();
  assert.equal(other.captions.engine, 'cohere');
  assert.equal(other.captions.variant, 'q4f16');
  assert.equal(other.captions.sizes['hidden.json'], undefined);
  assert.equal(other.captions.sizes['onnx/encoder_model_q4.onnx'], undefined);
  assert.equal(other.captions.sizes['alignment_tokenizer/tokenizer.json'], 2);
  assert.equal(
    other.variants['4B'],
    variants['4B'] - other.captionSizes.whisper + other.captionSizes.cohere
  );
  assert.equal((await fetch(base + '/model?captions=constructor')).status, 404);
  for (const graph of ['encoder_model', 'decoder_model_merged']) {
    const name = 'onnx/' + graph + '_q4f16.onnx_data';
    const response = await fetch(`${base}/model/${SHA}/${name}/0`);
    assert.deepEqual(Buffer.from(await response.arrayBuffer()), weights);
  }
  assert.equal(sizes['4B/bundle.json'], undefined);
  const big = await (await fetch(base + '/model?variant=4B')).json();
  assert.equal(big.variant, '4B');
  assert.equal(big.sizes['4B/bundle.json'], manifest.length);
  assert.equal(big.sizes['0.6B/bundle.json'], undefined);
  assert.equal(
    variants['4B'],
    Object.values({ ...captions.sizes, ...big.sizes }).reduce((a, b) => a + b, 0)
  );
  assert.equal((await fetch(base + '/model?variant=1.7B')).status, 404);
  assert.equal((await fetch(base + '/model?variant=constructor')).status, 404);
  assert.equal(talker, false);
  assert.equal(sizes['shared/perception.onnx'], 7);
  assert.equal(sizes['1.7B/bundle.json'], undefined);
  assert.equal((await fetch(base + '/model', { method: 'POST' })).status, 405);
  for (const file of ['other.bin', '1.7B/bundle.json', '../../package.json', 'hidden.json'])
    assert.equal((await fetch(`${base}/model/${SHA}/${file}/0`)).status, 404);
  assert.equal(
    await (await fetch(`${base}/model/${SHA}/shared/perception.bin/0`)).text(),
    'parameters'
  );
});

test('AmphionLive captions keep user turns in order across late results and hangup', () => {
  const messages = [];
  const lines = [];
  const finals = [];
  const worker = {
    postMessage: (data) => messages.push(data),
    terminate() {
      this.stopped = true;
    },
  };
  const subtitle = captions(
    worker,
    {},
    () => {
      const row = { data: 'Listening…' };
      lines.push(row);
      return row;
    },
    assert.fail,
    (id, text) => finals.push([id, text])
  );
  const push = (n, level) => {
    for (let i = 0; i < n; i++) {
      const pcm = new Float32Array(2560).fill(level);
      subtitle.push(pcm, level);
      pcm.buffer.transfer();
    }
  };
  push(6, 0);
  push(1, 0.02);
  push(4, 0);
  assert.equal(lines.length, 0);
  worker.onmessage({ data: { type: 'ready' } });
  push(11, 0.05);
  assert.equal(messages[1].type, 'transcribe');
  assert.ok(messages[1].pcm.at(-1) > 0.04);
  push(3, 0);
  lines.push({ data: 'The answer' });
  push(4, 0.1);
  subtitle.end();
  assert.equal(messages.length, 2);
  const text = (value) => worker.onmessage({ data: { type: 'caption', text: value } });
  text('What');
  assert.deepEqual(finals, []);
  assert.equal(lines[0].data, 'What …');
  assert.equal(messages[2].pcm.at(-1), 0);
  text('What time is it?');
  assert.ok(messages[3].pcm.at(-1) > 0.09);
  text('Thanks.');
  assert.deepEqual(finals, [
    [2, 'What time is it?'],
    [3, 'Thanks.'],
  ]);
  assert.deepEqual(
    lines.map((row) => row.data),
    ['What time is it?', 'The answer', 'Thanks.']
  );
  assert.ok(worker.stopped);
});

test('AmphionLive only confirms a voice roll once for the matching request', async () => {
  for (const text of [
    'Try again.',
    'What is my lucky number today?',
    'Roll the dice.',
    'Please reroll.',
  ])
    assert.ok(requestsRoll(text));
  for (const text of [
    'How can it change so quickly?',
    'How does the roll work?',
    'What is a roll?',
    'What is a random number?',
    'Why did you roll?',
    'Explain the numbers to me.',
    'Stop rolling.',
    'Do not roll again.',
    'Okay.',
    'What was the last roll?',
    '',
  ])
    assert.ok(!requestsRoll(text));
  const guard = rollGuard(25);
  const early = guard.allow('roll_dice', 1);
  guard.confirm(2, false);
  guard.confirm(1, true);
  assert.ok(await early);
  assert.ok(!(await guard.allow('roll_dice', 2)));
  assert.ok(!(await guard.allow('roll_dice', 1)));
  assert.ok(!(await guard.allow('roll_dice')));
  assert.ok(await guard.allow('get_time'));
  assert.ok(!(await guard.allow('roll_dice', 3)));
  guard.confirm(3, true);
  assert.ok(!(await guard.allow('roll_dice', 3)));
});

const captionIds =
  process.env.AMPHION_CAPTIONS ??
  'onnx-community/whisper-base:q8,onnx-community/cohere-transcribe-2.0-nano-ONNX:q4f16';
for (const id of captionIds
  .split(',')
  .map((name) => name.trim())
  .filter(Boolean))
  test('AmphionLive transcribes a spoken prompt with browser captions on ' + id, async (t) => {
    const asr = await catalog.resolve(id).catch(() => null);
    if (!asr) return t.skip(id + ' is not cached');
    const { ort } = await webBackend({ gpu: null });
    const engine = asr.engine.name === 'cohere-transcribe' ? 'cohere' : 'whisper';
    const model = await transcriber(ort, asr.files, { engine, variant: asr.variant, Tokenizer });
    t.after(() => model.release());
    const audio = toMono16k(await readFile(new URL('./fixtures/fox.wav', import.meta.url)));
    const { text } = await model.transcribe(audio, { timestamps: false });
    assert.match(text, /quick brown fox jumps over the lazy dog/i);
    if (engine === 'cohere') {
      const request = await model.transcribe(await say('Try again.'), {
        language: 'en',
        timestamps: false,
      });
      assert.equal(request.language, 'english');
      assert.ok(requestsRoll(request.text), request.text);
    }
  });

test('AmphionLive keeps captions isolated during clearing and worker failure', () => {
  const rows = [];
  let failures = 0;
  const worker = {
    postMessage() {},
    terminate() {
      this.terminated = true;
    },
  };
  const subtitle = captions(
    worker,
    {},
    () => {
      const row = { data: 'Listening…' };
      rows.push(row);
      return row;
    },
    () => {
      failures++;
    }
  );
  const speak = () => {
    for (let i = 0; i < 3; i++) subtitle.push(new Float32Array(2560).fill(0.1), 0.1);
  };
  speak();
  subtitle.clear();
  speak();
  subtitle.flush();
  worker.onmessage({ data: { type: 'ready' } });
  worker.onmessage({ data: { type: 'error', message: 'failed to transcribe' } });
  speak();
  subtitle.end();
  assert.equal(failures, 1);
  assert.ok(worker.terminated);
  assert.deepEqual(
    rows.map((row) => row.data),
    ['Listening…', 'Caption unavailable']
  );
});

test('upgrading to Dots reuses only identical cached weights and serves the new voice', async (t) => {
  const voice = Object.fromEntries(talkerFiles.map((name) => [name, 'voice']));
  const { cache } = await hubCache(1, { ...files, ...voice });
  t.after(() => rm(cache, { recursive: true, force: true }));
  const catalog = await openCatalog({ cache, home: cache, modelPath: [] });
  const current = await catalog.resolve(REPO);
  const prior = 'a'.repeat(40);
  const previous = {
    revision: prior,
    files: {
      exists: (name) => Object.hasOwn(files, name),
      realPath: (name) => (name === 'shared/mel.bin' ? 'changed' : current.files.realPath(name)),
    },
  };
  const server = await demoServer(
    { resolve: (key) => (key === prior ? previous : current) },
    REPO,
    prior
  );
  t.after(() => server.close());
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const base = 'http://127.0.0.1:' + server.address().port;
  const { revisions, talker } = await (await fetch(base + '/model')).json();
  assert.equal(talker, true);
  assert.equal(revisions['shared/perception.bin'], prior);
  assert.equal(revisions['shared/mel.bin'], undefined);
  assert.equal(revisions['talker/flow.bin'], undefined);
  assert.equal((await fetch(base + '/model/' + prior + '/shared/perception.bin/0')).status, 200);
  assert.equal((await fetch(base + '/model/' + prior + '/talker/flow.bin/0')).status, 404);
  assert.equal(await (await fetch(base + '/model/' + SHA + '/talker/flow.bin/0')).text(), 'voice');
});

test('Dots Talker discards in-flight speech on interruption and starts the next turn cleanly', async () => {
  const started = Promise.withResolvers();
  const pending = Promise.withResolvers();
  const messages = [];
  const closed = [];
  let count = 0;
  const handle = speech(
    {
      sampleRate: 48000,
      turn() {
        const id = ++count;
        return {
          async *append(delta) {
            if (id === 1) {
              started.resolve();
              await pending.promise;
            }
            if (delta) yield Float32Array.of(id);
          },
          close() {
            closed.push(id);
          },
        };
      },
    },
    (event) => messages.push(event)
  );
  await handle({ type: 'begin', epoch: 1 });
  const original = handle({ type: 'text', epoch: 1, delta: 'Hello.' });
  await started.promise;
  const queued = handle({ type: 'text', epoch: 1, delta: 'Are you there?' });
  const cancel = handle({ type: 'cancel' });
  const next = handle({ type: 'begin', epoch: 2 });
  pending.resolve();
  await Promise.all([original, queued, cancel, next]);
  await handle({ type: 'text', epoch: 2, delta: 'Yes.' });
  await handle({ type: 'end', epoch: 2 });
  assert.deepEqual(closed, [1, 2]);
  assert.deepEqual(messages, [
    { type: 'pcm', epoch: 2, rate: 48000, pcm: Float32Array.of(2) },
    { type: 'complete', epoch: 2 },
  ]);
});

test('Dots Talker can prepare the next patch while decoding and discard both on interruption', {
  timeout: 5000,
}, async (t) => {
  const { port1, port2 } = new MessageChannel();
  t.after(() => {
    port1.close();
    port2.close();
  });
  const started = Promise.withResolvers();
  const resume = Promise.withResolvers();
  const cancelled = Promise.withResolvers();
  const finished = Promise.withResolvers();
  const packets = [];
  const output = [];
  const encode = forwardPatches(
    {
      turn: () => ({
        async *append(delta) {
          if (delta) yield Float32Array.of(Number(delta));
        },
        close() {},
      }),
    },
    port1
  );
  const decode = speech(
    {
      sampleRate: 48000,
      turn: () => ({
        async *append(patch, final) {
          if (final) return;
          if (patch[0] === 1) {
            started.resolve();
            await resume.promise;
          }
          yield patch;
        },
        close() {},
      }),
    },
    (event) => {
      output.push(event);
      if (event.type === 'complete') finished.resolve();
    }
  );
  port2.onmessage = ({ data }) => {
    if (data.type === 'patch') packets.push(data.delta[0]);
    decode(data).catch(finished.reject);
    if (data.type === 'cancel') cancelled.resolve();
  };
  await encode({ type: 'begin', epoch: 1 });
  await encode({ type: 'text', delta: '1', epoch: 1 });
  await started.promise;
  await encode({ type: 'text', delta: '2', epoch: 1 });
  await encode({ type: 'cancel' });
  await cancelled.promise;
  assert.deepEqual(packets, [1, 2]);
  resume.resolve();
  await encode({ type: 'begin', epoch: 2 });
  await encode({ type: 'text', delta: '3', epoch: 2 });
  await encode({ type: 'end', epoch: 2 });
  await finished.promise;
  assert.deepEqual(output, [
    { type: 'pcm', epoch: 2, rate: 48000, pcm: Float32Array.of(3) },
    { type: 'complete', epoch: 2 },
  ]);
});

test('AmphionLive streams neural speech from the cached Dots Talker', {
  skip: skip || (model && !model.info.talker && 'Dots Talker is not cached'),
}, async (t) => {
  const { engine, files } = model ?? (await catalog.resolve(id));
  const backend = await loadBackend();
  backend.executionProviders = ['cpu'];
  const talker = await engine.loadTalker({ backend, files, Tokenizer });
  t.after(() => talker.release());
  const chunks = [];
  const handle = speech(talker, (event) => {
    if (event.type === 'pcm') {
      assert.equal(event.rate, 48000);
      assert.equal(event.pcm.length, 7680);
      chunks.push(event.pcm);
    }
  });
  await handle({ type: 'begin', epoch: 1 });
  await handle({ type: 'text', epoch: 1, delta: 'The sky is ' });
  assert.ok(chunks.length > 0);
  await handle({ type: 'text', epoch: 1, delta: 'blue.' });
  await handle({ type: 'end', epoch: 1 });
  assert.ok(chunks.length > 4 && chunks.length < 60);
  assert.ok(chunks.some((chunk) => chunk.some((x) => Math.abs(x) > 0.01)));
});

test('AmphionLive captures aligned mic and playback blocks and only plays the speaker', async () => {
  const code = await readFile(new URL('../../demo/amphion/capture.js', import.meta.url), 'utf8');
  const blocks = [];
  let capture;
  runInNewContext(code, {
    sampleRate: 48000,
    AudioWorkletProcessor: class {
      port = { postMessage: (data) => blocks.push(data) };
    },
    registerProcessor(name, Processor) {
      assert.equal(name, 'capture');
      capture = new Processor();
    },
  });
  const mic = new Float32Array(128).fill(0.25);
  const speaker = new Float32Array(128).fill(-0.5);
  const output = new Float32Array(128);
  for (let i = 0; i < 120; i++) {
    assert.ok(capture.process([[mic], i < 60 ? [speaker] : []], [[output]]));
    assert.ok(output.every((value) => value === (i < 60 ? -0.5 : 0)));
  }
  assert.equal(blocks.length, 2);
  for (const { pcm, playback } of blocks) {
    assert.equal(pcm.length, 2560);
    assert.equal(playback.length, 2560);
    assert.ok(pcm.every((x) => x === 0.25));
  }
  assert.ok(blocks[0].playback.every((x) => x === -0.5));
  assert.ok(blocks[1].playback.every((x) => x === 0));
  for (let i = 0; i < 60; i++) capture.process([[mic]], [[output]]);
  assert.ok(blocks[2].every((x) => x === 0.25));
});

async function say(text) {
  const engine = await voice({
    arguments: ['-w', 'out.wav', '-v', 'en-us', '-s', '165', '--', text],
  });
  return toMono16k(engine.FS.readFile('out.wav'));
}

function room(playback, i) {
  return (
    (playback[i - 1301] ?? 0) * 0.38 +
    (playback[i - 1423] ?? 0) * 0.1 -
    (playback[i - 1663] ?? 0) * 0.06 +
    0.0005 * Math.sin(i)
  );
}

test('AmphionLive only coalesces quiet pairs after text ends and preserves the lead-in to speech', () => {
  const queue = inputQueue();
  const silence = new Float32Array(2560);
  const onset = silence.slice();
  onset[2559] = -0.02;
  const voice = silence.slice().fill(0.04);
  queue.push(silence, 0);
  queue.push(silence, 0);
  assert.equal(queue.length, 2);
  queue.clear();
  queue.playbackTail();
  queue.push(silence, 0);
  queue.push(silence, 0);
  assert.equal(queue.length, 1);
  queue.shift();
  queue.push(silence, 0);
  assert.equal(queue.length, 0);
  queue.push(onset, 0.0004);
  queue.push(voice, 0.04);
  assert.equal(queue.shift().pcm, silence);
  assert.equal(queue.shift().pcm, onset);
  assert.equal(queue.shift().pcm, voice);
  queue.push(silence, 0);
  assert.equal(queue.length, 1);
  queue.playbackTail();
  queue.push(silence, 0);
  queue.resume();
  assert.equal(queue.length, 2);
  queue.playbackTail();
  queue.push(silence, 0);
  queue.clear();
  queue.resume();
  assert.equal(queue.length, 0);
  queue.push(voice, 0.04);
  queue.push(silence, 0);
  for (let i = 0; i < 17; i++) queue.push(voice, 0.04);
  assert.equal(queue.length, 18);
  assert.equal(queue.shift().pcm, voice);
  assert.equal(queue.shift().pcm, voice);
});

function checkEcho(speaker, user, echo, limit) {
  const energy = (pcm) => pcm.reduce((sum, x) => sum + x * x, 0);
  const mixed = echo.map((x, i) => x + user[i]);
  const filter = echoFilter();
  const overlap = echoFilter();
  const before = energy(echo);
  for (let i = 0; i < speaker.length; i += 2560) {
    const ref = speaker.subarray(i, i + 2560);
    filter(echo.subarray(i, i + 2560), ref);
    overlap(mixed.subarray(i, i + 2560), ref);
  }
  assert.ok(energy(echo) < before * limit);
  assert.ok(energy(mixed.map((x, i) => x - user[i])) < energy(user) * 0.15);
  const input = user.slice(5120, 7680);
  const copy = input.slice();
  filter(input, new Float32Array(2560));
  assert.deepEqual(input, copy);
}

test('AmphionLive removes speaker reflections across blocks while passing overlapping speech', async () => {
  const speaker = new Float32Array(2560 * 24);
  speaker.set(await say("You're welcome. Can I help with anything else?"));
  const user = new Float32Array(speaker.length);
  user.set(await say('Stop. Please tell me the current time.'), 3200);
  const echo = speaker.map((_, i) => room(speaker, i));
  checkEcho(speaker, user, echo, 0.01);
});

test('AmphionLive removes echoes arriving before and after the strongest reflection', async () => {
  const speaker = new Float32Array(2560 * 50);
  speaker.set(
    await say(
      "Strawberries are sweet and juicy, with a slightly tangy flavor. They're best enjoyed fresh or in desserts."
    )
  );
  const user = new Float32Array(speaker.length);
  user.set(await say('Stop. Please tell me the current time.'), 16000);
  const echo = speaker.map(
    (_, i) =>
      0.15 * (speaker[i - 1470] ?? 0) -
      0.125 * (speaker[i - 1520] ?? 0) +
      0.18 * (speaker[i - 1573] ?? 0) +
      0.11 * (speaker[i - 1690] ?? 0) -
      0.1 * (speaker[i - 1781] ?? 0) +
      0.08 * (speaker[i - 1726] ?? 0) +
      0.0004 * Math.sin(i)
  );
  checkEcho(speaker, user, echo, 0.03);
});

test('AmphionLive requires fresh input for each reply and waits for a delayed die roll', async (t) => {
  const events = [];
  const checks = [];
  let routes = 0;
  const graphs = {
    prime() {},
    close() {},
    encode: () => new Float32Array(2048),
    step: (_, { frame }) => ({ token: frame ? 1 : 65, probability: 0 }),
    choose: (_, paths) => {
      routes++;
      return paths[1];
    },
  };
  const config = {
    header: [1, 2],
    end: 3,
    tool: 4,
    pad: 5,
    prompt: [],
    preset: {
      bias_window: [10, 38],
      start_pad_bias: -1.5,
      yield_window: 3,
      yield_threshold: 0.005,
      min_user_speech_frames: 3,
    },
  };
  const vocab = { encode: () => [9], decoder: () => (id) => (id === 65 ? 'Six' : ''), close: 8 };
  const call = await startCall(graphs, () => [], config, vocab, {
    emit: (event) => events.push(event),
    tools,
    routeTools: true,
    requireInput: true,
    allowVoiceTool(name, id) {
      checks.push([name, id]);
      return false;
    },
  });
  t.after(() => call.close());
  const silence = new Float32Array(2560);
  const voice = silence.slice().fill(0.04);
  await call.push(silence);
  assert.deepEqual(events, []);
  call.send('Roll a die.');
  await call.push(silence);
  for (let i = 0; i < 12; i++) await call.push(silence);
  assert.deepEqual(events, [{ type: 'tool_call', id: 1, name: 'roll_dice', arguments: {} }]);
  assert.equal(call.result(1, '6'), true);
  await call.push(silence);
  const impulse = silence.slice();
  impulse.set(voice.subarray(0, 1280));
  await call.push(impulse);
  for (let i = 0; i < 12; i++) await call.push(silence);
  assert.deepEqual(
    events.map((e) => e.type),
    ['tool_call', 'start', 'text', 'end']
  );
  assert.equal(routes, 1);
  assert.deepEqual(checks, []);
  await call.push(voice, 9);
  await call.push(silence);
  assert.equal(routes, 2);
  assert.deepEqual(checks, [['roll_dice', 9]]);
  assert.deepEqual(
    events.slice(4).map((e) => e.type),
    ['start', 'text', 'end']
  );
});

test('AmphionLive does not answer its own delayed voice', { skip }, async (t) => {
  const runtime = createRuntime({ env: { ...process.env, ORTLLAMA_EP: 'cpu' } });
  t.after(() => runtime.close());
  const { instance } = await runtime.acquire(model ?? (await catalog.resolve(id)));
  const events = [];
  const call = await instance.call({
    instructions,
    tools,
    routeTools: true,
    requireInput: true,
    emit: (event) => events.push(event),
  });
  t.after(() => call.close());
  const user = await say('Can you hear me?');
  const filter = echoFilter();
  const playback = new Float32Array(16000 * 18);
  let spoken = '';
  let starts = 0;
  let ended = false;
  for (let i = 0; i + 2560 <= playback.length; i += 2560) {
    const ref = playback.subarray(i, i + 2560);
    const pcm = ref.map((_, j) => (user[i + j] ?? 0) + room(playback, i + j));
    filter(pcm, ref);
    await call.push(pcm);
    for (const event of events.splice(0)) {
      if (event.type === 'start') assert.equal(++starts, 1);
      if (event.type === 'text') spoken += event.delta;
      if (event.type === 'end') {
        assert.ok(spoken);
        playback.set(await say(spoken), i + 2560);
        ended = true;
      }
      assert.notEqual(event.type, 'tool_call');
    }
  }
  assert.ok(ended);
});

test('AmphionLive streams a real tool request and uses its result between audio frames', {
  skip,
}, async (t) => {
  const runtime = createRuntime({ env: { ...process.env, ORTLLAMA_EP: 'cpu' } });
  t.after(() => runtime.close());
  const { instance } = await runtime.acquire(model ?? (await catalog.resolve(id)));
  const events = [];
  const call = await instance.call({
    instructions,
    tools,
    routeTools: true,
    emit: (event) => events.push(event),
  });
  try {
    call.send('Please use the get_time tool.');
    const silence = new Float32Array(2560);
    let answered = false,
      reply = '';
    for (let i = 0; i < 42; i++) {
      const scores = await call.push(silence);
      assert.ok(scores.every(Number.isFinite));
      for (const event of events.splice(0)) {
        if (event.type === 'tool_call') {
          assert.equal(event.name, 'get_time');
          assert.deepEqual(event.arguments, {});
          assert.ok(call.result(event.id, '10:37 AM'));
          assert.equal(call.result(event.id, 'again'), false);
          answered = true;
        } else if (answered && event.type === 'text') {
          reply += event.delta;
        }
      }
      if (reply.includes('10:37')) break;
    }
    assert.ok(answered);
    assert.match(reply, /10:37/);
  } finally {
    call.close();
  }
});
