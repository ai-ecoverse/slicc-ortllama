import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { promisify } from 'node:util';
import { FIXTURES, readFixtures } from '../../src/cli.js';
import { silero } from '../../src/engines/silero.js';
import { createRuntime, openCatalog } from '../../src/index.js';
import { defaultProviders } from '../../src/ort/node.js';
import { foxWav } from './audio.mjs';
import { downloadCache } from './hub.mjs';

const WHISPER = 'onnx-community/whisper-tiny';
const SILERO = 'onnx-community/silero-vad';
const SILERO_FILE = {
  repo: SILERO,
  revision: 'e71cae966052b992a7eca6b17738916ce0eca4ec',
  file: 'onnx/model.onnx',
  sha: 'a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808',
};
const SILERO_FIXTURES = join(FIXTURES, `${SILERO}.json`);
const BIN = new URL('../../src/bin.js', import.meta.url).pathname;

async function cached(env, ...models) {
  try {
    const catalog = await openCatalog({ env: { ...env, ORTLLAMA_MODEL_PATH: '' } });
    for (const model of models) await catalog.resolve(model);
    return true;
  } catch {
    return false;
  }
}

const have = await cached(process.env, WHISPER, SILERO);
const skip =
  !have && !process.env.ORTLLAMA_REQUIRE_MODEL && `${WHISPER} or ${SILERO} is not cached`;

const pinned = `${SILERO}@${SILERO_FILE.revision}`;
let hostEnv = { ...process.env, ORTLLAMA_EP: '' };
let fetched = null;
if (process.env.CI && !(await cached(hostEnv, pinned))) {
  fetched = await downloadCache(SILERO_FILE);
  hostEnv = { ...hostEnv, HF_HUB_CACHE: fetched };
}
const skipHost =
  !(await cached(hostEnv, pinned)) &&
  !process.env.ORTLLAMA_REQUIRE_MODEL &&
  `${pinned} is not cached`;

async function homeWith(hints) {
  const home = await mkdtemp(join(tmpdir(), 'ortllama-ep-'));
  await writeFile(join(home, 'config.json'), JSON.stringify({ aliases: {}, hints }));
  return home;
}

async function loaded(env, id) {
  const warnings = [];
  const runtime = createRuntime({ env, keepAlive: '0' });
  runtime.warn = (m) => warnings.push(m);
  const catalog = await openCatalog({ env: { ...env, ORTLLAMA_MODEL_PATH: '' } });
  const resolved = await catalog.resolve(id);
  const entry = await runtime.acquire(resolved);
  const [ps] = runtime.ps();
  await runtime.close();
  return { resolved, entry, ps, warnings };
}

describe('execution providers on real models', { skip }, () => {
  const env = { ...process.env, ORTLLAMA_EP: '' };

  test('Whisper and Silero VAD default to their engine preference, cpu', async () => {
    for (const id of [WHISPER, SILERO]) {
      const { ps } = await loaded({ ...env, ORTLLAMA_HOME: await homeWith({}) }, id);
      assert.deepEqual([ps.executionProviders, ps.providerSource], [['cpu'], 'engine']);
      assert.ok(ps.modelBytes > 1_000_000);
    }
  });

  test('a hint moves Whisper to WebGPU and keys it apart', async () => {
    const home = await homeWith({ [WHISPER]: { executionProviders: ['webgpu', 'cpu'] } });
    const { resolved, ps } = await loaded({ ...env, ORTLLAMA_HOME: home }, WHISPER);
    assert.match(resolved.key, /\+ep=webgpu,cpu$/);
    assert.equal(ps.providerSource, 'hint');
    if (process.platform === 'darwin' && process.arch === 'arm64')
      assert.deepEqual(ps.executionProviders, ['webgpu', 'cpu']);
    else assert.equal(ps.executionProviders.at(-1), 'cpu');
  });

  test('a provider this onnxruntime lacks is skipped, and ORTLLAMA_EP beats hints', async () => {
    const home = await homeWith({ [SILERO]: { executionProviders: ['nope', 'cpu'] } });
    const hinted = await loaded({ ...env, ORTLLAMA_HOME: home }, SILERO);
    assert.deepEqual(hinted.ps.executionProviders, ['cpu']);
    assert.match(hinted.warnings.join('\n'), /has no nope execution provider/);
    const pinned = await loaded({ ...env, ORTLLAMA_HOME: home, ORTLLAMA_EP: 'cpu' }, SILERO);
    assert.deepEqual([pinned.ps.executionProviders, pinned.ps.providerSource], [['cpu'], 'env']);
  });
});

describe('Silero VAD on the execution providers of this host', { skip: skipHost }, () => {
  after(() => fetched && rm(fetched, { recursive: true, force: true }));

  async function checked(t, order, change = {}) {
    const warnings = [];
    const runtime = createRuntime({ env: hostEnv, keepAlive: '0' });
    runtime.warn = (m) => warnings.push(m);
    const catalog = await openCatalog({ env: { ...hostEnv, ORTLLAMA_MODEL_PATH: '' } });
    const resolved = { ...(await catalog.resolve(pinned)), ...change };
    try {
      const entry = await runtime.acquire(resolved);
      const { fixtures } = await readFixtures(SILERO_FIXTURES);
      const result = await resolved.engine.check(entry.instance, { fixtures });
      t.diagnostic(
        `${process.platform}/${process.arch} ${order.join(',')} -> ${entry.executionProviders.join(',')}, load ${Math.round(entry.loadMs)} ms, 32 frames ${Math.round(result.requestMs)} ms, ${result.summary}`
      );
      for (const warning of warnings) t.diagnostic(warning);
      assert.ok(result.ok, result.summary);
      return entry;
    } finally {
      await runtime.close();
    }
  }

  test('its own default is the CPU', async (t) => {
    const entry = await checked(t, silero.providers.node);
    assert.deepEqual([entry.executionProviders, entry.providerSource], [['cpu'], 'engine']);
  });

  const linux = process.platform === 'linux' && process.arch === 'x64';
  const skip = !linux && 'for Linux x64';

  test("the host's default order loads on a working provider", { skip }, async (t) => {
    const engine = { ...silero, providers: undefined };
    const entry = await checked(t, defaultProviders(), { engine });
    assert.equal(entry.providerSource, 'default');
  });

  test('a webgpu-first order loads on a working provider', { skip }, async (t) => {
    const providers = ['webgpu', 'cpu'];
    const entry = await checked(t, providers, { providers });
    assert.equal(entry.providerSource, 'hint');
  });
});

describe('ortllama ps --json on a running server', { skip }, () => {
  let child;
  let url;
  let env;

  before(async () => {
    env = {
      ...process.env,
      ORTLLAMA_EP: '',
      ORTLLAMA_API_KEY: '',
      ORTLLAMA_HOME: await homeWith({}),
    };
    child = spawn(process.execPath, [BIN, 'serve', '--port', '0'], { env });
    url = await new Promise((resolve, reject) => {
      let out = '';
      child.stdout.on('data', (chunk) => {
        out += chunk;
        const match = /listening on (\S+)/.exec(out);
        if (match) resolve(match[1]);
      });
      child.once('exit', (code) => reject(new Error(`serve exited with ${code}`)));
    });
  });
  after(() => child?.kill('SIGTERM'));

  test('shows the providers, size and process memory of a loaded model', async () => {
    const form = new FormData();
    form.append('model', WHISPER);
    form.append('file', new Blob([await foxWav()], { type: 'audio/wav' }), 'fox.wav');
    const response = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: form });
    assert.equal(response.status, 200);
    const { stdout } = await promisify(execFile)(process.execPath, [BIN, 'ps', '--json'], { env });
    const report = JSON.parse(stdout);
    const [model] = report.models;
    assert.deepEqual(
      [model.id, model.executionProviders, model.providerSource],
      [WHISPER, ['cpu'], 'engine']
    );
    assert.ok(model.modelBytes > 1_000_000);
    for (const field of ['rss', 'heapUsed', 'external', 'arrayBuffers'])
      assert.ok(report.memory[field] > 0, field);
  });
});
