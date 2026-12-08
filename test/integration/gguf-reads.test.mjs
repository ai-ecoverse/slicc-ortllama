import assert from 'node:assert/strict';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { openWllama } from '../../src/engines/gguf/load.js';

const MIB = 2 ** 20;
const RealFile = globalThis.File;
const byteAt = (position) => position % 251;
const PATTERN = Uint8Array.from({ length: 251 * 4096 }, (_, i) => i % 251);

function fill(buffer, offset, n, position) {
  for (let done = 0; done < n; ) {
    const from = (position + done) % 251;
    const part = PATTERN.subarray(from, from + Math.min(n - done, PATTERN.length - 251));
    buffer.set(part, offset + done);
    done += part.length;
  }
}

function virtualFiles(size) {
  const reads = [];
  const handle = {
    async read(buffer, offset, length, position) {
      const n = Math.max(0, Math.min(length, size - position));
      reads.push({ position, length: n });
      fill(buffer, offset, n, position);
      return { bytesRead: n, buffer };
    },
    async stat() {
      return { size };
    },
    async close() {},
  };
  return { reads, files: { open: async () => handle } };
}

function wllamaLike(access, log) {
  class Wllama {
    static getLibllamaVersion() {
      return 'b1-fake';
    }

    async loadModel([blob]) {
      log.blob = blob;
      log.bad = 0;
      for (const [from, length] of access(blob.size, blob)) {
        const bytes = new Uint8Array(await blob.slice(from, from + length).arrayBuffer());
        log.bytes = (log.bytes ?? 0) + bytes.length;
        for (let i = 0; i < bytes.length; i += 4093) if (bytes[i] !== byteAt(from + i)) log.bad++;
        if (bytes.at(-1) !== byteAt(from + bytes.length - 1)) log.bad++;
      }
    }

    getLoadedContextInfo() {
      return { n_vocab: 3, n_layer: 2 };
    }

    async exit() {}
  }
  const url = pathToFileURL(join(tmpdir(), 'fake-wllama', 'index.js')).href;
  return async () => ({ module: { Wllama }, url });
}

function* tensors(size) {
  yield [0, 131072];
  yield [0, MIB];
  yield [MIB - 1, MIB];
  for (let at = 2 * MIB; at < size; at += MIB - 2304) yield [at, MIB];
  for (let at = 20 * MIB; at < 60 * MIB; at += MIB - 2304) yield [at, MIB];
}

function* far(size) {
  yield [0, 4096];
  for (let at = size - 100 * MIB; at < size; at += MIB - 2304) yield [at, MIB];
}

function* scattered(size) {
  for (let at = 5 * MIB; at < size; at += 70 * MIB) yield [at, MIB];
  for (let at = 3 * MIB; at < size; at += 70 * MIB) yield [at, 2 * MIB];
  for (let at = 9 * MIB; at + 15 * MIB < size; at += 70 * MIB) yield [at, 15 * MIB];
}

async function load(size, access) {
  const { reads, files } = virtualFiles(size);
  const log = {};
  const { release } = await openWllama({
    backend: { executionProviders: ['cpu'], track: 'node' },
    files,
    rels: ['model.gguf'],
    contextLength: 512,
    library: wllamaLike(access, log),
    wasm: { Suspending() {}, promising() {} },
    read: async () => new Uint8Array(8),
  });
  await release();
  return { reads, log };
}

describe('gguf model files are read in large aligned chunks', () => {
  test('wllama’s 1 MiB tensor reads are coalesced into ≥ 16 MiB chunks', async () => {
    const size = 80 * MIB + 12345;
    const requests = [...tensors(size)].length;
    const { reads, log } = await load(size, tensors);
    assert.equal(log.bad, 0);
    assert.ok(log.bytes > size);
    assert.ok(reads.length < requests / 2, `${reads.length} reads for ${requests}`);
    const chunked = reads.filter((r) => r.length >= 16 * MIB && r.position % (16 * MIB) === 0);
    const bytes = chunked.reduce((a, r) => a + r.length, 0);
    assert.ok(bytes >= size / 2, `${bytes} bytes in chunks`);
  });

  test('scattered reads are not inflated into chunks', async () => {
    const size = 2 * 2 ** 30;
    const requested = [...scattered(size)].reduce((a, [, n]) => a + n, 0);
    const { reads, log } = await load(size, scattered);
    assert.equal(log.bad, 0);
    assert.equal(
      reads.reduce((a, r) => a + r.length, 0),
      requested
    );
  });

  test('a file over 2 GiB is never read whole', async () => {
    const size = 3 * 2 ** 30 + 777;
    const { reads, log } = await load(size, far);
    assert.equal(log.bad, 0);
    assert.ok(reads.length < [...far(size)].length / 2, `${reads.length} reads`);
    assert.ok(Math.max(...reads.map((r) => r.length)) <= 64 * MIB);
    assert.equal(reads.at(-1).position + reads.at(-1).length, size);
  });

  test('a file of 4 GiB or more reads through the virtual shards wllama 4 makes', async () => {
    const size = 5 * 2 ** 30 + 4321;
    const cut = 3 * 2 ** 30;
    const header = new Uint8Array([71, 71, 85, 70]);
    const shards = [];
    const { reads, log } = await load(size, (_, blob) => {
      shards.push(new File([header, blob.slice(0, cut)], 'model-00001-of-00002.gguf'));
      shards.push(new File([header, blob.slice(cut, size)], 'model-00002-of-00002.gguf'));
      for (const shard of shards) shard.from = shard === shards[0] ? 0 : cut;
      return [];
    });
    assert.equal(log.bad, 0);
    assert.deepEqual(
      shards.map((f) => [f.name, f.size]),
      [
        ['model-00001-of-00002.gguf', cut + 4],
        ['model-00002-of-00002.gguf', size - cut + 4],
      ]
    );
    for (const shard of shards) {
      const head = new Uint8Array(await shard.slice(0, 8).arrayBuffer());
      assert.deepEqual([...head.subarray(0, 4)], [...header]);
      assert.deepEqual(
        [...head.subarray(4)],
        [0, 1, 2, 3].map((i) => byteAt(shard.from + i))
      );
      const tail = new Uint8Array(await shard.slice(shard.size - MIB).arrayBuffer());
      assert.equal(tail.at(-1), byteAt(shard.from + shard.size - 5));
    }
    assert.ok(Math.max(...reads.map((r) => r.length)) <= 64 * MIB);
    assert.equal(globalThis.File, RealFile);
  });

  test('overlapping loads leave the real fetch and File behind', async () => {
    const realFetch = globalThis.fetch;
    const order = [];
    const after = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    const gated = (name, gate) => {
      class Wllama {
        static getLibllamaVersion() {
          return 'b1-fake';
        }

        async loadModel() {
          order.push(`${name} in`);
          await after(gate);
          order.push(`${name} out`);
        }

        getLoadedContextInfo() {
          return { n_vocab: 3, n_layer: 2 };
        }

        async exit() {}
      }
      const url = pathToFileURL(join(tmpdir(), 'fake-wllama', 'index.js')).href;
      return async () => ({ module: { Wllama }, url });
    };
    const open = (name, gate) =>
      openWllama({
        backend: { executionProviders: ['cpu'], track: 'node' },
        files: virtualFiles(MIB).files,
        rels: ['model.gguf'],
        contextLength: 512,
        library: gated(name, gate),
        wasm: { Suspending() {}, promising() {} },
        read: async () => new Uint8Array(8),
      });
    const loads = [open('first', 10), open('second', 50)];
    for (const { release: done } of await Promise.all(loads)) await done();
    assert.equal(globalThis.File, RealFile);
    assert.equal(globalThis.fetch, realFetch);
    assert.deepEqual(order, ['first in', 'first out', 'second in', 'second out']);
  });

  test('the chunks are dropped once the model has loaded', async () => {
    const { reads, log } = await load(20 * MIB, function* () {
      yield [0, MIB];
    });
    const before = reads.length;
    await log.blob.slice(0, 16).arrayBuffer();
    assert.equal(reads.length, before + 1);
  });
});
