import { sessionFor } from '../decoder/session.js';
import { externalFiles } from '../external.js';
import { CONFIG, resizeMatrix, visionTables } from './host.js';

const TYPES = [
  [Float32Array, 'float32'],
  [BigInt64Array, 'int64'],
  [Uint8Array, 'uint8'],
];

const typeOf = (data) => TYPES.find(([kind]) => data instanceof kind)[1];

export function tensors(ort, feeds) {
  const out = {};
  for (const [name, value] of Object.entries(feeds)) {
    if (!Array.isArray(value)) continue;
    const [data, dims, type] = value;
    out[name] = new ort.Tensor(type ?? typeOf(data), data, dims);
  }
  return out;
}

export function visionFeeds(frames, width, height, pixels, c = CONFIG) {
  const plane = width * height * 4;
  const rgba = new Uint8Array(2 * plane);
  rgba.set(frames[0]);
  rgba.set(frames[1], plane);
  const crop = c.foveaCropPx;
  const render = c.foveaRenderPx;
  const feeds = {
    frames: [rgba, [2, height, width, 4]],
    resize_w: pixels.resizeW,
    resize_h: pixels.resizeH,
    fovea_origin: [pixels.origin, [2]],
    fovea_resize_w: [resizeMatrix(crop, render, true), [crop, render]],
    fovea_resize_h: [resizeMatrix(crop, render, false), [render, crop]],
  };
  for (const name of ['frame', 'fovea']) {
    const { posIndex, posWeight, cos, sin, count } = visionTables(...pixels[`${name}Grid`], c);
    feeds[`${name}_pos_index`] = [posIndex, [4, count]];
    feeds[`${name}_pos_weight`] = [posWeight, [4, count]];
    feeds[`${name}_cos`] = [cos, [count, c.visionHeadDim]];
    feeds[`${name}_sin`] = [sin, [count, c.visionHeadDim]];
  }
  return feeds;
}

async function open(backend, files, graph) {
  const options = { ...backend.sessionOptions, executionProviders: backend.executionProviders };
  const part = { model: graph, data: await externalFiles(files, graph) };
  return sessionFor({ backend, files, part, options, node: backend.track === 'node' });
}

export async function onnxRunner({ backend, files, part }) {
  const { ort } = backend;
  const vision = await open(backend, files, part.vision);
  let step;
  try {
    step = await open(backend, files, part.step);
  } catch (error) {
    await vision.release?.();
    throw error;
  }
  return {
    name: 'onnxruntime',
    maxPixels: Number.POSITIVE_INFINITY,
    async run({ frames, width, height, pixels, feeds }) {
      const images = await vision.run(tensors(ort, visionFeeds(frames, width, height, pixels)));
      const out = await step.run({
        ...tensors(ort, feeds),
        frame_tokens: images.frame_tokens,
        fovea_tokens: images.fovea_tokens,
      });
      return {
        pointer: out.pointer_xy.data,
        status: out.status_logits.data,
        gesture: out.gesture_logits.data,
      };
    },
    async release() {
      await vision.release?.();
      await step.release?.();
    },
  };
}
