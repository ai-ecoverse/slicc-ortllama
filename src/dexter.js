import { refuse } from './chat.js';
import { CONFIG } from './engines/dexter/host.js';
import { badRequest } from './http/errors.js';
import { IMAGE_LIMITS, imageFromUrl } from './images.js';
import { PRIORITY } from './runtime.js';

export const DEXTER_ROLE = 'computer-use';
export const MAX_BODY = 64 * 2 ** 20;

const isObject = (v) => typeof v === 'object' && v !== null && !Array.isArray(v);
const BASE64 = /^[A-Za-z0-9+/]*={0,2}$/;

function rawFrame(frame, param, limits) {
  const { rgba, width, height } = frame;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1)
    throw badRequest(`${param}.width and ${param}.height must be positive integers`, 'frames');
  if (width * height > limits.maxPixels)
    throw badRequest(`${param} has more than ${limits.maxPixels} pixels`, 'frames');
  if (typeof rgba !== 'string' || !BASE64.test(rgba))
    throw badRequest(`${param}.rgba must be base64 RGBA bytes`, 'frames');
  const data = new Uint8Array(Buffer.from(rgba, 'base64'));
  if (data.length !== width * height * 4)
    throw badRequest(`${param}.rgba must hold ${width * height * 4} bytes`, 'frames');
  return { width, height, data };
}

export async function decodeFrame(frame, param, limits = IMAGE_LIMITS) {
  if (isObject(frame) && 'rgba' in frame) return rawFrame(frame, param, limits);
  const url = typeof frame === 'string' ? frame : frame?.url;
  if (typeof url !== 'string')
    throw badRequest(`${param} must be a data: URL or { rgba, width, height }`, 'frames');
  return imageFromUrl(url, { param: 'frames', limits });
}

function rows(value, param, check) {
  if (!Array.isArray(value) || value.length !== CONFIG.historyRows)
    throw badRequest(`${param} must hold ${CONFIG.historyRows} entries, at 30 Hz`, param);
  for (const [i, v] of value.entries()) check(v, `${param}[${i}]`);
  return value;
}

function state(v, at) {
  if (!Array.isArray(v) || v.length !== 5 || !v.every(Number.isFinite))
    throw badRequest(`${at} must be [x, y, left, right, scroll]`, 'states');
  if (v[0] < 0 || v[0] > 1 || v[1] < 0 || v[1] > 1)
    throw badRequest(`${at} must hold x and y between 0 and 1`, 'states');
}

export function parseStep(body) {
  if (!isObject(body)) throw badRequest('request body must be a JSON object');
  if (typeof body.task !== 'string' || body.task.trim() === '')
    throw badRequest('task must be a non-empty string', 'task');
  if (!Array.isArray(body.frames) || body.frames.length !== 2)
    throw badRequest('frames must hold two captures, the older first', 'frames');
  const states = rows(body.states, 'states', state);
  const times = rows(body.times, 'times', (t, at) => {
    if (!Number.isFinite(t)) throw badRequest(`${at} must be a number of seconds`, 'times');
  });
  for (let i = 1; i < times.length; i++)
    if (times[i] < times[i - 1]) throw badRequest('times must not decrease', 'times');
  return { model: body.model ?? DEXTER_ROLE, task: body.task, frames: body.frames, states, times };
}

export async function stepFrames(list) {
  const frames = [];
  for (const [i, frame] of list.entries()) frames.push(await decodeFrame(frame, `frames[${i}]`));
  const [older, newest] = frames;
  if (older.width !== newest.width || older.height !== newest.height)
    throw badRequest('both frames must have the same size', 'frames');
  const { width, height } = newest;
  if (Math.min(width, height) < CONFIG.foveaCropPx)
    throw badRequest(
      `frames must be at least ${CONFIG.foveaCropPx} pixels on each side, for the cursor crop`,
      'frames'
    );
  return { width, height, frames: [older.data, newest.data] };
}

export function dexterRoute({ catalog, runtime }) {
  return {
    maxBody: MAX_BODY,
    async handle({ body, signal }) {
      const request = parseStep(body);
      const resolved = await catalog.resolve(request.model);
      refuse(resolved, 'dexter', 'Dexter steps');
      const capture = await stepFrames(request.frames);
      const result = await runtime.use(
        resolved,
        PRIORITY.decisions,
        (instance) => instance.step({ ...request, ...capture }),
        signal
      );
      return { body: { ...result, model: request.model } };
    },
  };
}
