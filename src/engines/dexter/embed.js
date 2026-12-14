import { toFloat32 } from '../decoder/session.js';

export const MAX_ROWS = 16384;

export async function readRange(handle, position, length) {
  const out = new Uint8Array(length);
  let at = 0;
  while (at < length) {
    const { bytesRead } = await handle.read(out, at, length - at, position + at);
    if (!bytesRead) throw new RangeError(`the file ends before byte ${position + length}`);
    at += bytesRead;
  }
  return out;
}

function runs(ids) {
  const groups = [];
  for (const id of [...new Set(ids)].sort((a, b) => a - b)) {
    const last = groups.at(-1);
    if (last && last[1] + 1 === id) last[1] = id;
    else groups.push([id, id]);
  }
  return groups;
}

export function embedTable(files, rel, { hidden, vocab, maxRows = MAX_ROWS }) {
  const rows = new Map();
  const stride = hidden * 2;
  let handle = null;
  return {
    async fill(ids, out) {
      for (const id of ids)
        if (!Number.isInteger(id) || id < 0 || id >= vocab)
          throw new RangeError(`token ${id} is outside the embedding table`);
      if (rows.size + ids.length > maxRows) rows.clear();
      handle ??= await files.open(rel);
      for (const [start, end] of runs(ids.filter((id) => !rows.has(id)))) {
        const bytes = await readRange(handle, start * stride, (end - start + 1) * stride);
        const halves = new Uint16Array(bytes.buffer);
        for (let id = start; id <= end; id++)
          rows.set(
            id,
            toFloat32(halves.subarray((id - start) * hidden, (id - start + 1) * hidden))
          );
      }
      ids.forEach((id, i) => {
        out.set(rows.get(id), i * hidden);
      });
      return out;
    },
    async release() {
      rows.clear();
      await handle?.close();
      handle = null;
    },
  };
}
