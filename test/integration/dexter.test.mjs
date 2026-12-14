import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { FIXTURES, main } from '../../src/cli.js';
import { openCatalog, startServer } from '../../src/index.js';

const MODEL = 'ai-ecoverse/Dexter-1-0.8B-ONNX';
const FIXTURE = join(FIXTURES, 'ai-ecoverse/Dexter-1-0.8B-ONNX.json');

async function cached() {
  try {
    await (await openCatalog({ env: { ...process.env, ORTLLAMA_MODEL_PATH: '' } })).resolve(MODEL);
    return true;
  } catch {
    return false;
  }
}

const have = await cached();
const skip =
  !have && !process.env.ORTLLAMA_REQUIRE_MODEL && `${MODEL} is not in the Hugging Face cache`;

async function check(env) {
  let out = '';
  const status = await main(['check', MODEL, '--json'], {
    env: { ...process.env, ORTLLAMA_MODEL_PATH: '', ...env },
    out: { write: (s) => (out += s) },
    err: { write: () => {} },
  });
  return { status, report: JSON.parse(out) };
}

const post = (url, body) =>
  fetch(`${url}/v1/dexter/step`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: typeof body === 'string' ? body : JSON.stringify(body),
  });

const history = () => Array.from({ length: 60 }, () => [0.5, 0.5, 0, 0, 0]);
const clock = (origin = 0) => Array.from({ length: 60 }, (_, i) => origin + i / 30);

describe('Dexter step requests without the model', () => {
  let server;
  let cache;

  before(async () => {
    cache = await mkdtemp(join(tmpdir(), 'ortllama-dexter-empty-'));
    server = await startServer({
      env: {
        ...process.env,
        HF_HUB_CACHE: cache,
        ORTLLAMA_HOME: cache,
        ORTLLAMA_API_KEY: '',
        ORTLLAMA_MODEL_PATH: '',
      },
      port: 0,
    });
  });
  after(async () => {
    await server?.close();
    await rm(cache, { recursive: true, force: true });
  });

  const frames = ['data:image/png;base64,', 'data:image/png;base64,'];

  test('refuses a short history and a cursor outside the capture', async () => {
    const short = await post(server.url, {
      task: 'x',
      frames,
      states: history().slice(1),
      times: clock(),
    });
    assert.equal(short.status, 400);
    assert.equal((await short.json()).error.param, 'states');
    const states = history();
    states[59] = [1.5, 0.5, 0, 0, 0];
    const outside = await post(server.url, { task: 'x', frames, states, times: clock() });
    assert.equal(outside.status, 400);
    assert.match((await outside.json()).error.message, /between 0 and 1/);
  });

  test('takes epoch timestamps and names the download for an uncached model', async () => {
    const res = await post(server.url, {
      task: 'x',
      frames,
      states: history(),
      times: clock(1735689600),
    });
    assert.equal(res.status, 404);
    assert.match((await res.json()).error.message, /hf download ai-ecoverse\/Dexter-1-0\.8B-ONNX/);
  });

  test('reads bodies past the default 16 MiB limit', async () => {
    const body = JSON.stringify({ task: '', frames: ['x'.repeat(20 * 2 ** 20), 'x'] });
    const res = await post(server.url, body);
    assert.equal(res.status, 400);
    assert.equal((await res.json()).error.param, 'task');
  });
});

describe('Dexter-1 steps', { skip }, () => {
  let server;
  let fixture;
  let frames;
  let home;

  before(async () => {
    home = await mkdtemp(join(tmpdir(), 'ortllama-dexter-'));
    server = await startServer({
      env: { ...process.env, ORTLLAMA_API_KEY: '', ORTLLAMA_HOME: home, ORTLLAMA_MODEL_PATH: '' },
      port: 0,
    });
    fixture = JSON.parse(await readFile(FIXTURE, 'utf8')).fixtures[1];
    frames = [];
    for (const rel of fixture.frames)
      frames.push(
        `data:image/png;base64,${(await readFile(join(FIXTURES, 'ai-ecoverse', rel))).toString('base64')}`
      );
  });
  after(async () => {
    await server?.close();
    await rm(home, { recursive: true, force: true });
  });

  const step = (body) =>
    fetch(`${server.url}/v1/dexter/step`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });

  test('passes check against the PyTorch fixtures on the default runner', async () => {
    const { status, report } = await check({});
    assert.equal(status, 0, report.summary);
    assert.equal(report.steps, 8);
    assert.ok(report.maxPx <= 3, report.summary);
  });

  test('passes check on onnxruntime when a hint asks for it', async () => {
    const hinted = await mkdtemp(join(tmpdir(), 'ortllama-dexter-'));
    try {
      await writeFile(
        join(hinted, 'config.json'),
        JSON.stringify({ hints: { [MODEL]: { runner: 'onnxruntime' } } })
      );
      const { status, report } = await check({ ORTLLAMA_HOME: hinted });
      assert.equal(status, 0, report.summary);
      assert.equal(report.runner, 'onnxruntime');
    } finally {
      await rm(hinted, { recursive: true, force: true });
    }
  });

  test('answers a step with the reference click', async () => {
    const res = await step({
      task: fixture.task,
      frames,
      states: fixture.states,
      times: fixture.times,
    });
    const body = await res.json();
    assert.equal(res.status, 200, JSON.stringify(body));
    assert.equal(body.model, 'computer-use');
    assert.equal(body.gesture, fixture.gesture);
    assert.ok(Math.abs(body.pixel[0] - fixture.pointer_px[0]) <= 3);
    assert.ok(Math.abs(body.pixel[1] - fixture.pointer_px[1]) <= 3);
    assert.deepEqual(
      body.rows.map((r) => r[2]),
      [1, 0, 0, 0]
    );
    assert.equal(body.usage.input_tokens, 1113);
  });

  test('answers the same step with epoch timestamps', async () => {
    const epoch = fixture.times.map((t) => t + 1735689600);
    const res = await step({ task: fixture.task, frames, states: fixture.states, times: epoch });
    const body = await res.json();
    assert.equal(res.status, 200, JSON.stringify(body));
    assert.equal(body.gesture, fixture.gesture);
    assert.ok(Math.abs(body.pixel[0] - fixture.pointer_px[0]) <= 3);
    assert.ok(Math.abs(body.pixel[1] - fixture.pointer_px[1]) <= 3);
  });

  test('refuses frames of different sizes', async () => {
    const small = `data:image/png;base64,${(await readFile(join(FIXTURES, 'ai-ecoverse', 'Dexter-1-0.8B-ONNX/form-1366x768-0.png'))).toString('base64')}`;
    const mixed = await step({
      task: 'x',
      frames: [small, frames[1]],
      states: fixture.states,
      times: fixture.times,
    });
    assert.equal(mixed.status, 400);
    assert.match((await mixed.json()).error.message, /same size/);
  });
});
