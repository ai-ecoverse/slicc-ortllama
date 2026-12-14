export const CONFIG = {
  historyRows: 60,
  actionOffset: 2,
  chunkRows: 4,
  foveaCropPx: 224,
  foveaRenderPx: 672,
  factor: 32,
  patch: 16,
  merge: 2,
  minPixels: 65536,
  maxPixels: 518400,
  pixelMeanXY: [650.0169387569567, 382.25309131441554],
  pixelScalePx: 296.3851072094528,
  visionStartId: 248053,
  visionEndId: 248054,
  headTokens: 4,
  textSlots: 256,
  positionSide: 48,
  visionHeadDim: 64,
  hidden: 1024,
  completeThreshold: 0.9,
  impossibleThreshold: 0.9,
};

export const SEGMENT = { TEXT: 0, STATE: 1, FOVEA: 2, HEAD: 4, FRAME: 5 };
export const GESTURES = [
  'move',
  'hold',
  'click',
  'double_click',
  'right_click',
  'scroll_up',
  'scroll_down',
];
export const STATUSES = ['in_progress', 'complete', 'impossible'];

const f32 = Math.fround;

export function roundHalfEven(x) {
  const r = Math.round(x);
  if (Math.abs(x % 1) === 0.5 && r % 2 !== 0) return r - 1;
  return r;
}

export function smartResize(height, width, c = CONFIG) {
  const { factor, minPixels, maxPixels } = c;
  let hBar = roundHalfEven(height / factor) * factor;
  let wBar = roundHalfEven(width / factor) * factor;
  if (hBar * wBar > maxPixels) {
    const beta = Math.sqrt((height * width) / maxPixels);
    hBar = Math.max(factor, Math.floor(height / beta / factor) * factor);
    wBar = Math.max(factor, Math.floor(width / beta / factor) * factor);
  } else if (hBar * wBar < minPixels) {
    const beta = Math.sqrt(minPixels / (height * width));
    hBar = Math.ceil((height * beta) / factor) * factor;
    wBar = Math.ceil((width * beta) / factor) * factor;
  }
  return [hBar, wBar];
}

function aaCoefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const support = Math.max(scale, 1);
  const ss = 1 / support;
  const starts = new Int32Array(outSize);
  const counts = new Int32Array(outSize);
  const width = Math.ceil(support) * 2 + 1;
  const weights = new Float64Array(outSize * width);
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    let total = 0;
    for (let j = 0; j < xmax; j++) {
      const w = Math.max(0, 1 - Math.abs((j + xmin - center + 0.5) * ss));
      weights[i * width + j] = w;
      total += w;
    }
    for (let j = 0; j < xmax; j++) weights[i * width + j] /= total;
    starts[i] = xmin;
    counts[i] = xmax;
  }
  return { starts, counts, weights, width };
}

const matrixCache = new Map();

export function resizeMatrix(src, dst, transpose) {
  const key = `${src}:${dst}:${transpose ? 1 : 0}`;
  if (matrixCache.has(key)) return matrixCache.get(key);
  const c = aaCoefficients(src, dst);
  const m = new Float32Array(src * dst);
  for (let i = 0; i < dst; i++) {
    for (let k = 0; k < c.counts[i]; k++) {
      const j = c.starts[i] + k;
      const v = c.weights[i * c.width + k];
      if (transpose) m[j * dst + i] = v;
      else m[i * src + j] = v;
    }
  }
  matrixCache.set(key, m);
  return m;
}

export function foveaOrigin(w, h, cursor, window) {
  const scale = [f32(w), f32(h)];
  const center = [0, 1].map((i) => roundHalfEven(f32(f32(cursor[i]) * scale[i])));
  const slack = [w - window, h - window];
  const origin = [0, 1].map((i) =>
    Math.min(Math.max(center[i] - (window >> 1), Math.min(slack[i], 0)), Math.max(slack[i], 0))
  );
  const box = [
    f32(origin[0] / scale[0]),
    f32(origin[1] / scale[1]),
    f32(window / scale[0]),
    f32(window / scale[1]),
  ];
  return { origin, box };
}

function linspace(start, end, steps) {
  const out = new Float64Array(steps);
  const step = f32((end - start) / (steps - 1));
  const half = Math.floor(steps / 2);
  for (let i = 0; i < steps; i++)
    out[i] = i < half ? f32(start + step * i) : f32(end - step * (steps - 1 - i));
  return out;
}

function mergeOrder(gh, gw, m) {
  const order = new Int32Array(gh * gw);
  let k = 0;
  for (let bh = 0; bh < gh / m; bh++)
    for (let bw = 0; bw < gw / m; bw++)
      for (let m1 = 0; m1 < m; m1++)
        for (let m2 = 0; m2 < m; m2++) order[k++] = (bh * m + m1) * gw + bw * m + m2;
  return order;
}

const tableCache = new Map();

export function visionTables(gh, gw, c = CONFIG) {
  const key = `${gh}x${gw}`;
  if (tableCache.has(key)) return tableCache.get(key);
  const side = c.positionSide;
  const rows = linspace(0, side - 1, gh);
  const cols = linspace(0, side - 1, gw);
  const n = gh * gw;
  const order = mergeOrder(gh, gw, c.merge);
  const posIndex = new BigInt64Array(4 * n);
  const posWeight = new Float32Array(4 * n);
  const half = c.visionHeadDim / 2;
  const inv = [];
  for (let i = 0; i < half; i += 2) inv.push(f32(1 / f32(10000 ** f32(i / half))));
  const nf = inv.length;
  const cos = new Float32Array(n * c.visionHeadDim);
  const sin = new Float32Array(n * c.visionHeadDim);
  for (let k = 0; k < n; k++) {
    const src = order[k];
    const r = Math.floor(src / gw);
    const col = src % gw;
    const rf = Math.trunc(rows[r]);
    const cf = Math.trunc(cols[col]);
    const rc = Math.min(rf + 1, side - 1);
    const cc = Math.min(cf + 1, side - 1);
    const dh = f32(rows[r] - rf);
    const dw = f32(cols[col] - cf);
    posIndex[k] = BigInt(rf * side + cf);
    posIndex[n + k] = BigInt(rf * side + cc);
    posIndex[2 * n + k] = BigInt(rc * side + cf);
    posIndex[3 * n + k] = BigInt(rc * side + cc);
    posWeight[k] = f32(f32(1 - dh) * f32(1 - dw));
    posWeight[n + k] = f32(f32(1 - dh) * dw);
    posWeight[2 * n + k] = f32(dh * f32(1 - dw));
    posWeight[3 * n + k] = f32(dh * dw);
    const o = k * c.visionHeadDim;
    for (let j = 0; j < nf; j++) {
      const a = f32(r * inv[j]);
      const b = f32(col * inv[j]);
      for (const base of [0, half]) {
        cos[o + base + j] = Math.cos(a);
        sin[o + base + j] = Math.sin(a);
        cos[o + base + nf + j] = Math.cos(b);
        sin[o + base + nf + j] = Math.sin(b);
      }
    }
  }
  const result = { posIndex, posWeight, cos, sin, count: n };
  tableCache.set(key, result);
  return result;
}

export function formatTimestamp(seconds) {
  return `<${seconds.toFixed(2)} seconds>`;
}

export function rebasedTimes(times) {
  const ts = times.map((t) => f32(t));
  const last = ts[ts.length - 1];
  const dt = ts.map((t) => f32(t - last));
  return dt.map((d) => f32(d - dt[0]));
}

export function formatTaskPrompt(task, width, height) {
  const baked = /^Device: \S+\. /.exec(task);
  const instruction = baked ? task.slice(baked[0].length) : task;
  return `Device: pc. Screen: ${width}x${height}. Task: ${instruction}`;
}

function patchUnder(point, grid) {
  const [rows, columns] = grid;
  const clamp = (v) => Math.min(Math.max(v, 0), 1);
  const cx = Math.min(Math.floor(f32(clamp(point[0]) * columns)), columns - 1);
  const cy = Math.min(Math.floor(f32(clamp(point[1]) * rows)), rows - 1);
  return [cy, cx];
}

export class Layout {
  constructor() {
    this.tokenIds = [];
    this.segment = [];
    this.index = [];
    this.pos = [[], [], []];
    this.imagePositions = [];
    this.imageSizes = [];
    this.next = 0;
    this.promptLength = 0;
  }

  push(segment, index, t, hh, ww, ip = [0, 0], is = [0, 0]) {
    this.segment.push(segment);
    this.index.push(index);
    this.pos[0].push(t);
    this.pos[1].push(hh);
    this.pos[2].push(ww);
    this.imagePositions.push(ip);
    this.imageSizes.push(is);
  }

  addText(ids) {
    for (let k = 0; k < ids.length; k++) {
      const at = this.next + k;
      this.push(SEGMENT.TEXT, this.tokenIds.length + k, at, at, at);
    }
    this.tokenIds.push(...ids);
    this.next += ids.length;
  }

  addImage(segment, grid, box, inside) {
    const [gh, gw] = grid;
    const start = this.next;
    const size = [f32(box[2] / gw), f32(box[3] / gh)];
    let k = 0;
    for (let r = 0; r < gh; r++) {
      for (let col = 0; col < gw; col++, k++) {
        const centre = [
          f32(box[0] + f32((col + 0.5) * size[0])),
          f32(box[1] + f32((r + 0.5) * size[1])),
        ];
        let t = start;
        let hh = start + r;
        let ww = start + col;
        if (inside) {
          const [pr, pc] = patchUnder(centre, inside.grid);
          t = inside.start;
          hh = inside.start + pr;
          ww = inside.start + pc;
        }
        this.push(segment, k, t, hh, ww, centre, size);
      }
    }
    this.next += Math.max(gh, gw);
    return { start, grid };
  }

  addState(row, cursor, span) {
    const [pr, pc] = patchUnder(cursor, span.grid);
    this.push(SEGMENT.STATE, row, span.start, span.start + pr, span.start + pc);
  }

  addHead(count) {
    for (let k = 0; k < count; k++) {
      const at = this.next + k;
      this.push(SEGMENT.HEAD, k, at, at, at);
    }
    this.next += count;
  }
}

export function pickGesture(gestureLogits, held) {
  const logits = Array.from(gestureLogits);
  if (held) for (const g of [4, 5, 6]) logits[g] = Number.NEGATIVE_INFINITY;
  let gesture = 0;
  for (let g = 1; g < logits.length; g++) if (logits[g] > logits[gesture]) gesture = g;
  return gesture;
}

export function softmax(logits) {
  const max = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - max));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

export function actionRows(gesture, held, x, y, count) {
  const leftFree = gesture >= 4;
  const rows = [];
  for (let r = 0; r < count; r++) {
    const first = r === 0;
    const left =
      !leftFree &&
      (gesture === 1 || (first && (gesture !== 0 || held)) || (gesture === 3 && r === 2));
    const right = gesture === 4 && first;
    const scroll = first && gesture === 5 ? 1 : first && gesture === 6 ? -1 : 0;
    rows.push([x, y, left ? 1 : 0, right ? 1 : 0, scroll]);
  }
  return rows;
}

export function verdictOf(status, c = CONFIG) {
  const complete = status[1] >= c.completeThreshold;
  const impossible = status[2] >= c.impossibleThreshold;
  if (complete && (!impossible || status[1] >= status[2])) return 'complete';
  return impossible ? 'impossible' : null;
}

export class DexterHost {
  constructor(tokenizer, c = CONFIG) {
    this.tokenizer = tokenizer;
    this.c = c;
    this.timestampIds = new Map();
  }

  encode(text) {
    return Array.from(this.tokenizer.encode(text, { add_special_tokens: false }).ids, Number);
  }

  timestampTokens(seconds) {
    const text = formatTimestamp(seconds);
    if (!this.timestampIds.has(text)) this.timestampIds.set(text, this.encode(text));
    return this.timestampIds.get(text);
  }

  promptIds(task, width, height) {
    return this.encode(`${formatTaskPrompt(task, width, height)}\n`);
  }

  layout({ promptIds, frameTokens, foveaTokens, foveaBox, states, times }) {
    const c = this.c;
    const L = new Layout();
    L.addText(promptIds);
    L.addText([c.visionStartId]);
    const span = L.addImage(SEGMENT.FRAME, frameTokens, [0, 0, 1, 1], null);
    L.addText([c.visionEndId]);
    L.addText([c.visionStartId]);
    L.addImage(SEGMENT.FOVEA, foveaTokens, foveaBox, span);
    L.addText([c.visionEndId]);
    const ts = rebasedTimes(times);
    const n = states.length;
    for (let row = 0; row < n; row++) {
      const before = n - 1 - row;
      if (before && (before - c.actionOffset) % c.chunkRows === 0)
        L.addText(this.timestampTokens(ts[row]));
      L.addState(row, [states[row][0], states[row][1]], span);
    }
    L.addHead(c.headTokens);
    L.promptLength = promptIds.length;
    return L;
  }

  projection(states, width, height) {
    const c = this.c;
    const out = new Float32Array(states.length * 5);
    const [mx, my] = c.pixelMeanXY.map(f32);
    const scale = f32(c.pixelScalePx);
    states.forEach((s, i) => {
      const norm = s.map((v) => f32((f32(v) - 0.5) / 0.5));
      out[i * 5] = f32((f32(f32(f32(norm[0] + 1) * 0.5) * width) - mx) / scale);
      out[i * 5 + 1] = f32((f32(f32(f32(norm[1] + 1) * 0.5) * height) - my) / scale);
      out[i * 5 + 2] = norm[2];
      out[i * 5 + 3] = norm[3];
      out[i * 5 + 4] = norm[4];
    });
    return out;
  }

  preparePixels(width, height, cursor) {
    const c = this.c;
    const [rh, rw] = smartResize(height, width, c);
    const { origin, box } = foveaOrigin(width, height, cursor, c.foveaCropPx);
    const fg = c.foveaRenderPx / c.factor;
    return {
      resized: [rh, rw],
      resizeW: [resizeMatrix(width, rw, true), [width, rw]],
      resizeH: [resizeMatrix(height, rh, false), [rh, height]],
      origin: BigInt64Array.from(origin.map(BigInt)),
      frameTokens: [rh / c.factor, rw / c.factor],
      foveaTokens: [fg, fg],
      foveaBox: box,
      frameGrid: [rh / c.patch, rw / c.patch],
      foveaGrid: [c.foveaRenderPx / c.patch, c.foveaRenderPx / c.patch],
    };
  }

  stepFeeds(layout, text, projection) {
    const c = this.c;
    const length = layout.segment.length;
    const fovea = layout.segment.filter((s) => s === SEGMENT.FOVEA).length;
    const frame = layout.segment.filter((s) => s === SEGMENT.FRAME).length;
    const head = c.textSlots + c.historyRows + fovea;
    const starts = {
      [SEGMENT.TEXT]: 0,
      [SEGMENT.STATE]: c.textSlots,
      [SEGMENT.FOVEA]: c.textSlots + c.historyRows,
      [SEGMENT.HEAD]: head,
      [SEGMENT.FRAME]: head + c.headTokens,
    };
    const gather = new BigInt64Array(length);
    const positions = new BigInt64Array(3 * length);
    const imagePositions = new Float32Array(length * 2);
    const imageSizes = new Float32Array(length * 2);
    const crop = new Uint8Array(length);
    const prompt = new Uint8Array(length);
    for (let i = 0; i < length; i++) {
      gather[i] = BigInt(starts[layout.segment[i]] + layout.index[i]);
      for (let r = 0; r < 3; r++) positions[r * length + i] = BigInt(layout.pos[r][i]);
      imagePositions.set(layout.imagePositions[i], i * 2);
      imageSizes.set(layout.imageSizes[i], i * 2);
      crop[i] = layout.segment[i] === SEGMENT.FOVEA ? 1 : 0;
    }
    prompt.fill(1, 0, layout.promptLength);
    return {
      text_embeds: [text, [1, c.textSlots, c.hidden]],
      projection: [projection, [1, c.historyRows, 5]],
      gather_index: [gather, [1, length]],
      position_ids: [positions, [3, 1, length]],
      image_positions: [imagePositions, [1, length, 2]],
      image_sizes: [imageSizes, [1, length, 2]],
      crop_mask: [crop, [1, length], 'bool'],
      prompt_mask: [prompt, [1, length], 'bool'],
      valid_length: [BigInt64Array.of(BigInt(length)), []],
      real: length,
      frame,
      fovea,
    };
  }

  decide(pointer, statusLogits, gestureLogits, states) {
    const held = states[states.length - 1][2] > 0.5;
    const gesture = pickGesture(gestureLogits, held);
    const status = softmax(statusLogits);
    const x = Math.min(Math.max(pointer[0], 0), 1);
    const y = Math.min(Math.max(pointer[1], 0), 1);
    const rows = actionRows(gesture, held, x, y, this.c.chunkRows);
    return { gesture, status, verdict: verdictOf(status, this.c), rows, pointer: [x, y] };
  }
}
