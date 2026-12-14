import { gpuFor } from '../../gguf/load.js';
import { readRange } from '../embed.js';
import { decoder } from './decoder.js';
import { Gpu } from './gpu.js';
import { heads } from './heads.js';
import { vision } from './vision.js';

export const INDEX = 'onnx/webgpu.json';
export const VARIANT = 'q8';
export const GRAPHS = ['step_q8', 'vision_fp16'];
const FEATURES = ['shader-f16', 'subgroups'];
const BINDINGS = 10;
const SUBGROUP = 32;

export function unsupported(adapter) {
  if (!adapter) return 'no WebGPU adapter was found';
  const lacking = FEATURES.filter((f) => !adapter.features.has(f));
  if (lacking.length > 0) return `the WebGPU adapter lacks ${lacking.join(' and ')}`;
  if (adapter.limits.maxStorageBuffersPerShaderStage < BINDINGS)
    return `the WebGPU adapter has fewer than ${BINDINGS} storage buffers per shader stage`;
  return null;
}

async function subgroupSize(gpu) {
  const count = gpu.buffer(4);
  try {
    gpu.begin();
    gpu.dispatch(
      'Subgroup check',
      [1],
      {},
      { count: [count, 'f32'] },
      SUBGROUP,
      `
      let n = subgroupAdd(1.0f);
      if (lane == 0) { count[0] = n; }
    `
    );
    const [size] = await gpu.read(count, 1);
    return size;
  } finally {
    count.destroy();
  }
}

const inline = (text) => new Uint8Array(Buffer.from(text, 'base64'));

export async function openWebGpu({ backend, files, gpus = gpuFor }) {
  const { gpu: entry } = await gpus(backend.track, { what: 'Dexter' });
  const adapter = await entry.requestAdapter();
  const why = unsupported(adapter);
  if (why) throw new Error(why);
  const device = await adapter.requestDevice({
    requiredFeatures: FEATURES,
    requiredLimits: { maxStorageBuffersPerShaderStage: BINDINGS },
  });
  const gpu = new Gpu(device);
  const handles = [];
  try {
    const size = await subgroupSize(gpu);
    if (size !== SUBGROUP)
      throw new Error(`WebGPU subgroups here hold ${size} threads, not ${SUBGROUP}`);
    const index = await files.json(INDEX);
    const weights = {};
    for (const name of GRAPHS) {
      const handle = await files.open(`onnx/${name}.onnx_data`);
      handles.push(handle);
      weights[name] = await gpu.load(index[name], (at) =>
        Array.isArray(at) ? readRange(handle, at[0], at[1]) : inline(at)
      );
    }
    await device.queue.onSubmittedWorkDone();
    gpu.check();
    return { gpu, step: weights.step_q8, image: weights.vision_fp16 };
  } catch (error) {
    gpu.destroy();
    throw error;
  } finally {
    for (const handle of handles) await handle.close();
  }
}

export function webgpuRunner({ gpu, step, image }) {
  return {
    name: 'webgpu',
    maxPixels: Math.floor(gpu.device.limits.maxStorageBufferBindingSize / 8),
    async run({ frames, width, height, pixels, feeds }) {
      gpu.check();
      gpu.begin();
      const [frame, fovea] = vision(gpu, image, frames, width, height, pixels);
      gpu.submit();
      gpu.begin();
      const hidden = decoder(gpu, step, feeds, frame, fovea);
      const result = await heads(gpu, step, hidden, feeds);
      gpu.check();
      return result;
    },
    release: () => gpu.destroy(),
  };
}
