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
      const start = subtractEcho(mic, history, i, maxDelay + i, energy, 0.16);
      if (start === undefined) continue;
      let residual = power(mic);
      const first = Math.max(i, start - 640);
      const last = Math.min(maxDelay + i, start + 640);
      for (let tap = 0; tap < 7 && residual >= energy * 0.15; tap++) {
        if (subtractEcho(mic, history, first, last, residual, 0.1) === undefined) break;
        residual = power(mic);
      }
      if (residual < energy * 0.15) mic.fill(0);
    }
  };
}

export function inputQueue() {
  const blocks = [];
  let tail = false;
  let quiet;

  function enqueue(block) {
    if (blocks.length >= 18) {
      const silence = blocks.findIndex((item) => item.level < 0.005);
      blocks.splice(Math.max(0, silence), 1);
    }
    blocks.push(block);
  }

  function resume() {
    tail = false;
    if (quiet) enqueue(quiet);
    quiet = null;
  }

  return {
    get length() {
      return blocks.length;
    },
    shift: () => blocks.shift(),
    clear() {
      blocks.length = 0;
      quiet = null;
      tail = false;
    },
    playbackTail() {
      tail = true;
    },
    resume,
    push(pcm, level, utterance) {
      const block = { pcm, level, utterance };
      if (tail && level < 0.003 && !pcm.some((sample) => Math.abs(sample) >= 0.01)) {
        if (!quiet) {
          quiet = block;
          return;
        }
        quiet = null;
      } else resume();
      enqueue(block);
    },
  };
}
