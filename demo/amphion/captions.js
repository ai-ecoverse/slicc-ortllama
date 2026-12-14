const samples = 2560;

export function captions(worker, manifest, line, unavailable, onFinal = () => {}) {
  let utterance = 0;
  let blocks = [];
  let row;
  let voiced = 0;
  let pause = 0;
  let ready = false;
  let closed = false;
  let timer;
  let active;
  const queue = [];

  function stop() {
    clearTimeout(timer);
    worker.terminate();
    closed = true;
    ready = false;
    for (const target of [row, active?.row, ...queue.map((item) => item.row)])
      if (target) target.data = 'Caption unavailable';
    blocks = [];
    queue.length = 0;
    row = active = null;
  }

  function fail() {
    if (!closed) unavailable();
    stop();
  }

  function dispatch() {
    if (!ready || active) return;
    if (!queue.length) {
      if (closed) stop();
      return;
    }
    active = queue.shift();
    const pcm = new Float32Array(active.blocks.length * samples);
    for (const [index, block] of active.blocks.entries()) pcm.set(block, index * samples);
    worker.postMessage({ type: 'transcribe', pcm }, [pcm.buffer]);
  }

  function flush() {
    if (row) {
      if (row.data === 'Listening…') row.data = 'Transcribing…';
      if (queue.length >= 4) queue.shift().row.data = 'Caption unavailable';
      queue.push({ row, blocks, final: true, utterance });
      row = null;
      dispatch();
    }
    blocks = [];
    voiced = pause = 0;
  }

  worker.onerror = fail;
  worker.onmessage = ({ data }) => {
    if (data.type === 'error') return fail();
    if (data.type === 'ready') ready = true;
    if (data.type === 'caption' && active) {
      if (active.final) {
        active.row.data = data.text || 'Speech unclear';
        onFinal(active.utterance, data.text ?? '');
      } else if (data.text) active.row.data = data.text + ' …';
      active = null;
    }
    dispatch();
  };
  worker.postMessage({ type: 'loadCaptions', manifest });

  return {
    push(pcm, level) {
      if (closed) return;
      blocks.push(pcm.slice());
      if (level >= 0.008) {
        if (!voiced) utterance++;
        voiced++;
        pause = 0;
      } else pause++;
      if (!row) {
        if (pause >= 2) voiced = 0;
        if (voiced < 2) {
          if (blocks.length > 4) blocks.shift();
          return voiced ? utterance : undefined;
        }
        row = line();
      }
      if (pause >= 3 || blocks.length >= 100) flush();
      else if (ready && !active && !pause && blocks.length % 14 === 0) {
        queue.push({ row, blocks: blocks.slice(), final: false });
        dispatch();
      }
      return utterance;
    },
    flush,
    clear() {
      row = null;
      queue.length = 0;
      flush();
    },
    end() {
      if (closed) return;
      flush();
      closed = true;
      if (!active && !queue.length) stop();
      else timer = setTimeout(stop, 20000);
    },
  };
}
