const UNREACHABLE = Number.NEGATIVE_INFINITY;

export function forcedAlign(logProbs, vocab, frames, labels, blank) {
  const states = 2 * labels.length + 1;
  const back = new Uint8Array(frames * states);
  let previous = new Float64Array(states).fill(UNREACHABLE);
  let current = new Float64Array(states);
  const label = (s) => (s % 2 === 0 ? blank : labels[(s - 1) / 2]);
  previous[0] = logProbs[label(0)];
  if (states > 1) previous[1] = logProbs[label(1)];
  for (let t = 1; t < frames; t++) {
    const row = t * vocab;
    for (let s = 0; s < states; s++) {
      const stay = previous[s];
      const step = s > 0 ? previous[s - 1] : UNREACHABLE;
      const skip =
        s > 1 && s % 2 === 1 && labels[(s - 1) / 2] !== labels[(s - 3) / 2]
          ? previous[s - 2]
          : UNREACHABLE;
      let best = stay;
      let move = 0;
      if (skip > step && skip > stay) {
        best = skip;
        move = 2;
      } else if (step > stay) {
        best = step;
        move = 1;
      }
      current[s] = best + logProbs[row + label(s)];
      back[t * states + s] = move;
    }
    [previous, current] = [current, previous];
  }
  let s = states > 1 && previous[states - 2] >= previous[states - 1] ? states - 2 : states - 1;
  const path = new Int32Array(frames);
  for (let t = frames - 1; t >= 0; t--) {
    path[t] = label(s);
    s -= back[t * states + s];
  }
  return path;
}

export function labelSpans(path, blank) {
  const spans = [];
  for (let i = 0; i < path.length; ) {
    const start = i++;
    while (i < path.length && path[i] === path[start]) i++;
    if (path[start] !== blank) spans.push([start, i]);
  }
  return spans;
}

function stage(scores, anchor, previous, { window, penalty, gap }) {
  const low = Math.max(0, Math.floor(anchor - window));
  const high = Math.min(scores.length - 1, Math.ceil(anchor + window));
  if (low > high) return null;
  const values = new Float64Array(high - low + 1);
  const parents = new Int32Array(values.length);
  let reached = false;
  for (let p = low; p <= high; p++) {
    const own = scores[p] - penalty * Math.abs(p - anchor);
    const latest = previous
      ? Math.min(p - gap, previous.low + previous.values.length - 1) - previous.low
      : 0;
    const value = !previous ? own : latest >= 0 ? own + previous.best[latest] : UNREACHABLE;
    if (previous && latest >= 0) parents[p - low] = previous.low + previous.index[latest];
    values[p - low] = value;
    reached ||= value > UNREACHABLE;
  }
  return reached ? { low, values, parents } : null;
}

function runningBest(values) {
  const best = new Float64Array(values.length);
  const index = new Int32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const keep = i > 0 && best[i - 1] > values[i];
    best[i] = keep ? best[i - 1] : values[i];
    index[i] = keep ? index[i - 1] : i;
  }
  return { best, index };
}

export function placeBoundaries(starts, ends, anchors, { window, penalty, minDuration }) {
  let previous = null;
  const back = [];
  for (let b = 0; b < 2 * anchors.length; b++) {
    const gap = b % 2 === 1 ? minDuration : 0;
    const scores = b % 2 === 0 ? starts : ends;
    const next = stage(scores, anchors[b >> 1][b % 2], previous, { window, penalty, gap });
    if (!next) return null;
    back.push(next);
    previous = { ...next, ...runningBest(next.values) };
  }
  let top = 0;
  for (let i = 1; i < previous.values.length; i++)
    if (previous.values[i] > previous.values[top]) top = i;
  let position = previous.low + top;
  const path = [];
  for (let b = back.length - 1; b >= 0; b--) {
    path[b] = position;
    position = back[b].parents[position - back[b].low];
  }
  return anchors.map((_, w) => [path[2 * w], path[2 * w + 1]]);
}

const logSigmoid = (x) => Math.min(x, 0) - Math.log1p(Math.exp(-Math.abs(x)));

export function boundaryScores(logits, frames) {
  const starts = new Float64Array(frames + 1);
  const ends = new Float64Array(frames + 1);
  for (let f = 0; f < frames; f++) {
    starts[f] = logSigmoid(logits[2 * f]);
    ends[f] = logSigmoid(logits[2 * f + 1]);
  }
  starts[frames] = starts[frames - 1];
  ends[frames] = ends[frames - 1];
  return { starts, ends };
}

export function timeWords(
  words,
  { alignment, blank, timestamps, boundary, frames, vocab, processor }
) {
  const labelled = words.map((w) =>
    alignment.encode(w.text, { add_special_tokens: false }).ids.filter((id) => id !== blank)
  );
  const labels = labelled.flat();
  const none = words.map(() => null);
  if (labels.length === 0) return none;
  const encoded = timestamps.length / vocab;
  const repeats = labels.filter((id, i) => i > 0 && id === labels[i - 1]).length;
  const split = [1, 2].find((parts) => encoded * parts >= labels.length + repeats);
  if (!split) return none;
  let logProbs = timestamps;
  if (split > 1) {
    logProbs = new Float32Array(timestamps.length * 2);
    for (let t = 0; t < encoded; t++) {
      const row = timestamps.subarray(t * vocab, (t + 1) * vocab);
      logProbs.set(row, 2 * t * vocab);
      logProbs.set(row, (2 * t + 1) * vocab);
    }
  }
  const path = forcedAlign(logProbs, vocab, encoded * split, labels, blank);
  const step = processor.subsampling_factor / split;
  const spans = labelSpans(path, blank).map(([s, e]) => [s * step, e * step]);
  const anchors = [];
  let at = 0;
  for (const word of labelled) {
    if (word.length === 0) continue;
    anchors.push([spans[at][0], spans[at + word.length - 1][1]]);
    at += word.length;
  }
  const { starts, ends } = boundaryScores(boundary, frames);
  const placed = placeBoundaries(starts, ends, anchors, {
    window: processor.word_boundary_window_frames,
    penalty: processor.word_boundary_penalty,
    minDuration: processor.word_boundary_min_duration_frames,
  });
  const chosen = placed ?? anchors.map(([s, e]) => [s, Math.min(e, frames)]);
  let next = 0;
  return labelled.map((w) => (w.length === 0 ? null : chosen[next++]));
}

const isCjk = (c) => {
  const p = c.codePointAt(0);
  return (
    (p >= 0x4e00 && p <= 0x9fff) ||
    (p >= 0x3400 && p <= 0x4dbf) ||
    (p >= 0x20000 && p <= 0x2ceaf) ||
    (p >= 0xf900 && p <= 0xfaff) ||
    (p >= 0x2f800 && p <= 0x2fa1f) ||
    (p >= 0x3040 && p <= 0x30ff) ||
    (p >= 0x31f0 && p <= 0x31ff) ||
    (p >= 0xff66 && p <= 0xff9f)
  );
};

export function mostlyCjk(text) {
  const letters = text.match(/\p{L}/gu) ?? [];
  return 2 * letters.filter(isCjk).length > letters.length;
}

const BYTE = /^<0x[0-9A-F]{2}>$/;

export function wordsOf(ids, tokenizer, { noSpace, special }) {
  const groups = [];
  for (const id of ids) {
    if (special.has(id)) continue;
    const piece = tokenizer.id_to_token(id);
    const group = groups.at(-1);
    const bare = group?.pieces.every((p) => p === '\u2581');
    const continues = noSpace
      ? BYTE.test(piece) && group && BYTE.test(group.pieces.at(-1))
      : !piece.startsWith('\u2581');
    if (group && (continues || bare)) {
      group.ids.push(id);
      group.pieces.push(piece);
    } else groups.push({ ids: [id], pieces: [piece] });
  }
  return groups
    .map((g) => ({
      text: tokenizer.decode(g.ids, { skip_special_tokens: true }).trim(),
      ids: g.ids,
    }))
    .filter((w) => w.text !== '');
}
