import assert from 'node:assert/strict';
import { rm } from 'node:fs/promises';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { FIXTURES, main, readFixtures } from '../../src/cli.js';
import { decisionMeta, ggufBytes, ggufCache } from './gguf.mjs';

const MODEL = 'ggml-org/Laya-GGUF:Q8_0';
const FLIPPED = 'contrastive/authorization/v3-legacy-transfer-authorization-0004/b';
const CPU_4 = {
  'readme-ticket': [
    [0.304928, 0.356811, 0.338261],
    [0.872852, 0.127148],
    [0.019493, 0.861478, 0.11903],
  ],
  'sdk-ticket': [
    [0.063404, 0.936596],
    [0.025635, 0.41271, 0.561655],
    [0.007869, 0.025122, 0.967009],
  ],
  'structured-state-and-delimiters': [
    [0.386676, 0.613324],
    [1],
    [0.062372, 0.269911, 0.504791, 0.136815, 0.026111],
  ],
  'qnli/validation/886': [[0.978463, 0.021537]],
  'emotion/test/230/none_absent': [[0.000459, 0.991717, 0.002082, 0.003034, 0.0023, 0.000409]],
  'mmlu/test/12163': [[0.289619, 0.195723, 0.329448, 0.18521]],
  'paws/test/7174': [[0.055143, 0.944857]],
  [FLIPPED]: [[0.347029, 0.652971]],
  'tweet_offensive/test/160': [[0.801035, 0.198965]],
  'sciq/test/651': [[0.352373, 0.115193, 0.14895, 0.383484]],
  'composition/v3-composition-transfer/held_or_not/0/relevant/a': [[0.376877, 0.623123]],
  'contrastive/deadline/v3-legacy-transfer-deadline-0002/b': [[0.270123, 0.56532, 0.164557]],
};

function fakeRuntime(executionProviders, probs) {
  return {
    async acquire() {
      return {
        backend: 'onnxruntime-node',
        executionProviders,
        loadMs: 1,
        instance: {
          systemOne: async () => ({ answers: {} }),
          probs: async (request) => probs.get(JSON.stringify(request)),
        },
      };
    },
    async close() {},
  };
}

describe('ortllama check on Laya with the known wllama 4 CPU drift', () => {
  let cache;
  let fixtures;

  before(async () => {
    cache = await ggufCache({
      'ggml-org/Laya-GGUF': { 'Laya-Q8_0.gguf': ggufBytes(decisionMeta()) },
    });
    ({ fixtures } = await readFixtures(join(FIXTURES, 'ggml-org/Laya-GGUF.json')));
  });
  after(() => rm(cache, { recursive: true, force: true }));

  const measured = (change = () => null) =>
    new Map(
      fixtures.map((f) => [JSON.stringify(f.request), change(f.name, f.probs) ?? CPU_4[f.name]])
    );

  async function check(executionProviders, change, args = []) {
    const probs = measured(change);
    let out = '';
    const status = await main(['check', MODEL, ...args], {
      env: { HF_HUB_CACHE: cache, ORTLLAMA_HOME: cache, ORTLLAMA_MODEL_PATH: '' },
      runtime: fakeRuntime(executionProviders, probs),
      out: { write: (s) => (out += s) },
      err: { write: (s) => (out += s) },
    });
    return { status, out };
  }

  test('passes with the known drift on the host CPU and says so', async () => {
    const { status, out } = await check(['cpu']);
    assert.equal(status, 0, out);
    assert.match(out, /mean \|dp\| 0\.0231, max 0\.2729 .*, 1 changed\n/);
    assert.match(out, /passed with known drift on cpu \(wllama 4's new CPU kernels\): 1 of 18/);
    assert.ok(out.includes(`(${FLIPPED}#0)`), out);
    assert.doesNotMatch(out, /check failed/);
  });

  test('reports the drift and its limits in the JSON report on kernel wasm', async () => {
    const { status, out } = await check(['wasm'], undefined, ['--json']);
    const report = JSON.parse(out);
    assert.equal(status, 0, report.summary);
    assert.equal(report.ok, true);
    assert.equal(report.flips.length, 1);
    assert.equal(report.knownDrift.provider, 'wasm');
    assert.deepEqual(report.knownDrift.changed, [`${FLIPPED}#0`]);
    assert.equal(report.knownDrift.questions, 18);
    assert.equal(Number(report.knownDrift.mean.toFixed(4)), 0.0231);
    assert.equal(Number(report.knownDrift.max.toFixed(4)), 0.2729);
    assert.deepEqual(report.knownDrift.limits, {
      answers: [`${FLIPPED}#0`],
      mean: 0.025,
      max: 0.28,
    });
  });

  test('reports a clean pass without drift when the answers match', async () => {
    const { status, out } = await check(['webgpu', 'cpu'], (_, probs) => probs);
    assert.equal(status, 0, out);
    assert.match(out, /mean \|dp\| 0\.0000, max 0\.0000 .*, 0 changed\n$/);
  });

  test('stays strict on WebGPU', async () => {
    const { status, out } = await check(['webgpu', 'cpu']);
    assert.equal(status, 1);
    assert.match(out, /1 changed\ncheck failed\n/);
    assert.doesNotMatch(out, /known drift/);
  });

  test('fails when a further answer flips, even a near tie', async () => {
    const { status, out } = await check(['cpu'], (name) =>
      name === 'readme-ticket' ? [[0.3049, 0.347, 0.3481], ...CPU_4[name].slice(1)] : null
    );
    assert.equal(status, 1);
    assert.match(out, /mean \|dp\| 0\.0235, .*, 2 changed\ncheck failed\n/);
  });

  test('fails when the known answer drifts further', async () => {
    const { status, out } = await check(['cpu'], (name, [[no, yes]]) =>
      name === FLIPPED ? [[no - 0.29, yes + 0.29]] : null
    );
    assert.equal(status, 1);
    assert.match(out, /mean \|dp\| 0\.0240, max 0\.2900 .*\ncheck failed\n/);
  });

  test('fails when the other answers drift more on average', async () => {
    const { status, out } = await check(['cpu'], (name, [[no, yes]]) =>
      name === 'tweet_offensive/test/160' ? [[no + 0.05, yes - 0.05]] : null
    );
    assert.equal(status, 1);
    assert.match(out, /mean \|dp\| 0\.025[1-9], max 0\.2729 .*\ncheck failed\n/);
  });

  test('fails when another answer moves past the usual limit', async () => {
    const { status, out } = await check(['cpu'], (name, [[no, yes]]) => {
      if (name === FLIPPED) return [[no, yes]];
      if (name === 'qnli/validation/886') return [[no - 0.26, yes + 0.26]];
      return null;
    });
    assert.equal(status, 1);
    assert.match(out, /max 0\.2600 \(qnli\/validation\/886#0\), 0 changed\ncheck failed\n/);
  });

  test('stays strict for another model with the same drift', async () => {
    const other = await ggufCache({
      'test/Laya-GGUF': { 'Laya-Q8_0.gguf': ggufBytes(decisionMeta()) },
    });
    try {
      const probs = measured();
      let out = '';
      const status = await main(
        ['check', 'test/Laya-GGUF:Q8_0', '--fixtures', join(FIXTURES, 'ggml-org/Laya-GGUF.json')],
        {
          env: { HF_HUB_CACHE: other, ORTLLAMA_HOME: other, ORTLLAMA_MODEL_PATH: '' },
          runtime: fakeRuntime(['cpu'], probs),
          out: { write: (s) => (out += s) },
          err: { write: (s) => (out += s) },
        }
      );
      assert.equal(status, 1, out);
      assert.match(out, /check failed\n/);
    } finally {
      await rm(other, { recursive: true, force: true });
    }
  });
});
