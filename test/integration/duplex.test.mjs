import assert from 'node:assert/strict';
import { on, once } from 'node:events';
import { test } from 'node:test';
import WebSocket from 'ws';
import { example } from '../../demo/amphion/session.mjs';
import { decodeWav } from '../../src/audio/pcm.js';
import { createRuntime, openCatalog, startServer } from '../../src/index.js';

const key = 'duplex-test';
const model = process.env.AMPHION_TEST_MODEL ?? 'mohsenvand/AmphionLive-1.0-WebGPU:1.7B';
const catalog = await openCatalog();
const cached = await catalog.resolve(model).catch(() => null);

test('AmphionLive answers through the duplex socket with a tool result and Dots Talker audio', {
  skip:
    !cached?.info.talker &&
    !process.env.ORTLLAMA_REQUIRE_MODEL &&
    'AmphionLive and Dots Talker are not cached',
}, async (t) => {
  const server = await startServer({
    port: 0,
    apiKey: key,
    catalog,
    env: { ...process.env, ORTLLAMA_EP: 'cpu' },
  });
  t.after(() => server.close());
  const calls = [];
  const { text, wav } = await example({
    port: server.port,
    apiKey: key,
    model,
    run: async (name) => {
      calls.push(name);
      return '10:37 AM';
    },
  });
  assert.deepEqual(calls, ['get_time']);
  assert.match(text, /10:37/);
  const audio = decodeWav(wav);
  assert.equal(audio.rate, 48000);
  assert.ok(audio.samples.some((x) => Math.abs(x) > 0.01));
});

function fixture() {
  const calls = [];
  const instance = {
    sampleRate: 16000,
    blockSize: 2560,
    speaker: () => ({
      sampleRate: 48000,
      turn: () => ({
        async *append(delta) {
          if (delta) yield Float32Array.of(0.25, -0.5);
        },
        close() {},
      }),
    }),
    call({ emit }) {
      const call = {
        finished: Promise.withResolvers(),
        blocks: [],
        results: [],
        cancel() {
          emit({ type: 'interrupt' });
        },
        push(pcm) {
          this.blocks.push(pcm.slice());
          switch (this.blocks.length) {
            case 1:
              emit({ type: 'tool_call', id: 1, name: 'ask', arguments: { question: 'why?' } });
              break;
            case 2:
              emit({ type: 'start' });
              emit({ type: 'text', delta: 'Still listening.' });
              break;
            case 3:
              emit({ type: 'interrupt' });
              break;
            case 4:
              emit({ type: 'start' });
              emit({ type: 'text', delta: this.results[0].text });
              emit({ type: 'end' });
              break;
            case 5:
              emit({ type: 'limit' });
              break;
          }
        },
        result(id, text, failed) {
          this.results.push({ id, text, failed });
          return true;
        },
        close() {
          this.finished.resolve();
        },
      };
      calls.push(call);
      return call;
    },
  };
  const engine = { name: 'fixture', capability: 'duplex', load: () => instance };
  const catalog = { resolve: async (id) => ({ key: id, id, engine }) };
  const runtime = createRuntime({
    backend: async () => ({ track: 'node', executionProviders: ['cpu'] }),
  });
  return { calls, catalog, runtime };
}

async function connect(url, t) {
  const ws = new WebSocket(url, ['realtime', 'openai-insecure-api-key.' + key]);
  const events = on(ws, 'message', { close: ['close'], signal: t.signal });
  const next = async (type) => {
    const {
      value: [data],
    } = await events.next();
    const event = JSON.parse(data);
    assert.equal(event.type, type, JSON.stringify(event));
    return event;
  };
  const send = (event) => ws.send(JSON.stringify(event));
  const audio = (length, event_id) =>
    send({
      type: 'input_audio_buffer.append',
      audio: Buffer.alloc(2 * length, 1).toString('base64'),
      event_id,
    });
  const { session } = await next('session.created');
  assert.equal(session.type, 'duplex');
  return { ws, next, send, audio, session };
}

async function client(url, t) {
  const { ws, next, send, audio, session } = await connect(url, t);
  send({
    type: 'session.update',
    session: {
      model: 'fixture',
      tools: [
        {
          type: 'function',
          name: 'ask',
          parameters: { type: 'object', properties: { question: { type: 'string' } } },
        },
      ],
    },
  });
  const updated = await next('session.updated');
  assert.equal(updated.session.id, session.id);
  assert.equal(updated.session.tools[0].type, 'function');
  assert.equal(updated.session.audio.output.format.rate, 48000);
  return { ws, next, send, audio };
}

test('duplex validation recovers, resamples partial input and cancels text-only replies', {
  timeout: 10000,
}, async (t) => {
  const { catalog, runtime, calls } = fixture();
  const server = await startServer({ port: 0, catalog, runtime, apiKey: key });
  t.after(async () => {
    await server.close();
    assert.equal(runtime.ps().length, 0);
  });
  const a = await connect(server.url.replace('http', 'ws') + '/v1/realtime?intent=duplex', t);
  a.audio(1200);
  await a.next('error');
  const update = (session) =>
    a.send({ type: 'session.update', session: { model: 'fixture', ...session } });
  update({ type: 'transcription' });
  await a.next('error');
  update({ tools: [{ type: 'function', name: 'invalid tool' }] });
  await a.next('error');
  assert.equal(runtime.ps().length, 0);
  update({
    audio: { input: { format: { type: 'audio/pcm', rate: 24000 } } },
    output_modalities: ['text'],
  });
  const { session } = await a.next('session.updated');
  assert.equal(session.audio.output, null);
  update({});
  await a.next('error');
  a.send({ type: 'input_audio_buffer.append', audio: 'AQ==' });
  await a.next('error');
  a.audio(3600);
  await a.next('input_audio_buffer.processed');
  a.send({ type: 'input_audio_buffer.clear' });
  await a.next('input_audio_buffer.cleared');
  a.audio(400);
  await a.next('input_audio_buffer.processed');
  assert.equal(calls[0].blocks.length, 0);
  a.audio(7600);
  await a.next('response.output_item.done');
  const { response } = await a.next('response.created');
  await a.next('response.output_text.delta');
  await a.next('input_audio_buffer.processed');
  a.send({ type: 'response.cancel', response_id: 'stale' });
  await a.next('error');
  a.send({ type: 'response.cancel', response_id: response.id });
  assert.deepEqual((await a.next('response.done')).response, {
    id: response.id,
    status: 'cancelled',
  });
});

test('duplex sockets isolate calls, accept late tool output, interrupt speech and release their pins', {
  timeout: 10000,
}, async (t) => {
  const { catalog, runtime, calls } = fixture();
  const server = await startServer({ port: 0, catalog, runtime, apiKey: key });
  t.after(() => server.close());
  const url = server.url.replace('http', 'ws') + '/v1/realtime?intent=duplex';
  const refused = new WebSocket(url);
  await once(refused, 'error');
  const a = await client(url, t);
  const b = await client(url, t);
  assert.equal(runtime.ps()[0].sessions, 2);
  a.audio(1200, 'first');
  assert.equal((await a.next('input_audio_buffer.processed')).client_event_id, 'first');
  assert.equal(calls[0].blocks.length, 0);
  a.audio(1360);
  const { item } = await a.next('response.output_item.done');
  assert.deepEqual(JSON.parse(item.arguments), { question: 'why?' });
  await a.next('input_audio_buffer.processed');
  const output = {
    type: 'conversation.item.create',
    event_id: 'result',
    item: { type: 'function_call_output', call_id: item.call_id, output: 'Here is why.' },
  };
  b.send(output);
  assert.equal((await b.next('error')).error.event_id, 'result');
  a.audio(2560);
  const { response } = await a.next('response.created');
  assert.equal((await a.next('response.output_text.delta')).delta, 'Still listening.');
  await a.next('input_audio_buffer.processed');
  const speech = await a.next('response.output_audio.delta');
  assert.equal(speech.response_id, response.id);
  assert.equal(Buffer.from(speech.delta, 'base64').length, 4);
  a.audio(2560);
  assert.deepEqual((await a.next('response.done')).response, {
    id: response.id,
    status: 'cancelled',
  });
  await a.next('input_audio_buffer.processed');
  a.send(output);
  await a.next('conversation.item.done');
  a.send(output);
  await a.next('error');
  assert.deepEqual(calls[0].results, [{ id: 1, text: 'Here is why.', failed: false }]);
  assert.equal(calls[1].blocks.length, 0);
  a.audio(2560);
  await a.next('response.created');
  assert.equal((await a.next('response.output_text.delta')).delta, 'Here is why.');
  await a.next('input_audio_buffer.processed');
  await a.next('response.output_audio.delta');
  assert.equal((await a.next('response.done')).response.status, 'completed');
  const closed = once(a.ws, 'close');
  a.audio(2560);
  assert.equal((await a.next('session.done')).reason, 'context_limit');
  await closed;
  await calls[0].finished.promise;
  assert.equal(runtime.ps()[0].sessions, 1);
  const done = once(b.ws, 'close');
  b.ws.close();
  await done;
  await calls[1].finished.promise;
  assert.equal(runtime.ps()[0].sessions, 0);
});
