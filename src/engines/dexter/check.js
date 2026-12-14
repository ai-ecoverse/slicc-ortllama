import { decodeImage } from '../../images.js';
import { CONFIG, STATUSES } from './host.js';

export const POINTER_PX = 3;
export const SMOKE_TASK = 'Click the blue Submit button';
const SMOKE = { width: 1280, height: 800, button: [80, 500, 240, 550] };

export function smokeRequest({ width, height, button } = SMOKE) {
  const frame = new Uint8Array(width * height * 4).fill(244);
  const [x0, y0, x1, y1] = button;
  for (let y = y0; y < y1; y++)
    for (let x = x0; x < x1; x++) frame.set([40, 110, 230, 255], (y * width + x) * 4);
  const rows = CONFIG.historyRows;
  return {
    frames: [frame, frame],
    width,
    height,
    task: SMOKE_TASK,
    states: Array.from({ length: rows }, () => [0.5, 0.3, 0, 0, 0]),
    times: Array.from({ length: rows }, (_, i) => i / 30),
  };
}

const statusOf = (status) =>
  STATUSES.reduce((best, name) => (status[name] > status[best] ? name : best));

export function compareSteps(results, fixtures) {
  let worst = 0;
  let worstAt = '';
  const gestures = [];
  const statuses = [];
  results.forEach((got, i) => {
    const f = fixtures[i];
    const px = Math.max(
      Math.abs(got.pointer[0] * got.width - f.pointer_px[0]),
      Math.abs(got.pointer[1] * got.height - f.pointer_px[1])
    );
    if (px > worst) {
      worst = px;
      worstAt = f.name;
    }
    if (got.gesture !== f.gesture) gestures.push(f.name);
    if (statusOf(got.status) !== f.status) statuses.push(f.name);
  });
  return {
    steps: results.length,
    maxPx: worst,
    worstAt,
    gestures,
    statuses,
    ok: worst <= POINTER_PX && gestures.length === 0 && statuses.length === 0,
  };
}

async function fixtureStep(instance, f) {
  const frames = [];
  for (const bytes of f.frames) frames.push(await decodeImage(bytes, { param: 'frames' }));
  const { width, height } = frames[1];
  const request = { ...f, width, height, frames: frames.map((frame) => frame.data) };
  return { ...(await instance.step(request)), width, height };
}

export async function checkDexter(instance, { fixtures, now = () => performance.now() } = {}) {
  const smoke = smokeRequest();
  let started = now();
  await instance.step(smoke);
  const firstMs = now() - started;
  started = now();
  const answer = await instance.step(smoke);
  const requestMs = now() - started;
  const base = {
    ok: true,
    firstMs,
    requestMs,
    runner: instance.runner,
    answer: { pixel: answer.pixel, gesture: answer.gesture, status: answer.status },
  };
  if (!fixtures) return base;
  const results = [];
  for (const f of fixtures) results.push(await fixtureStep(instance, f));
  const compared = compareSteps(results, fixtures);
  const changed = [...compared.gestures, ...compared.statuses];
  return {
    ...base,
    ...compared,
    summary: `fixtures: ${compared.steps} steps on ${instance.runner}, max pointer error ${compared.maxPx.toFixed(2)} px (${compared.worstAt}), ${compared.gestures.length} gestures and ${compared.statuses.length} statuses changed${changed.length ? ` (${changed.join(', ')})` : ''}`,
  };
}
