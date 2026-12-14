const block = 2560;
const frame = block / 2;
const maxDelay = 2 * block;

function power(signal) {
  let sum = 0;
  for (let i = 0; i < signal.length; i++) sum += signal[i] * signal[i];
  return sum;
}

function subtractEcho(mic, history, first, last, energy, threshold) {
  let best = 0;
  let offset;
  for (let start = first; start <= last; start++) {
    let dot = 0;
    let sum = 0;
    for (let i = 0; i < frame; i += 4) {
      const sample = history[start + i];
      dot += mic[i] * sample;
      sum += sample * sample;
    }
    if (sum > 0.001 && dot * dot > best * sum) {
      best = (dot * dot) / sum;
      offset = start;
    }
  }
  if (best * 4 < energy * threshold * 0.8) return;
  const reference = history.subarray(offset, offset + frame);
  let dot = 0;
  for (let i = 0; i < frame; i++) dot += mic[i] * reference[i];
  const gain = dot / power(reference);
  if (dot * gain < energy * threshold) return;
  for (let i = 0; i < frame; i++) mic[i] -= gain * reference[i];
  return offset;
}

export function echoFilter() {
  const history = new Float32Array(maxDelay + block);
  return (pcm, playback) => {
    history.copyWithin(0, block);
    history.set(playback, maxDelay);
    if (!history.some(Boolean)) return;
    for (let i = 0; i < block; i += frame) {
      const mic = pcm.subarray(i, i + frame);
      const energy = power(mic);
      if (!energy) continue;
      const start = subtractEcho(mic, history, i, maxDelay + i, energy, 0.5);
      if (start === undefined) continue;
      let residual = power(mic);
      for (let tap = 0; tap < 2 && residual >= energy * 0.1; tap++) {
        if (
          subtractEcho(mic, history, Math.max(i, start - 480), start, residual, 0.2) === undefined
        )
          break;
        residual = power(mic);
      }
      if (residual < energy * 0.1) mic.fill(0);
    }
  };
}
