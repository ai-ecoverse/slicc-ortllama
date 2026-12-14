import { argmax } from '../engines/decoder/sample.js';

function outputLocations({ name, states }) {
  const targets = Object.fromEntries(
    Object.keys(states).map((key) => [`next_${key}`, 'gpu-buffer'])
  );
  const outputs = {
    perception: { encoded: 'cpu' },
    yield: { probability: 'cpu' },
    readout: { logits: 'cpu', hidden: 'gpu-buffer' },
    'patch-encoder': { embedding: 'gpu-buffer' },
    'talker-llm-24': { hidden: 'cpu', eos: 'cpu' },
    flow: { result: 'gpu-buffer' },
    'vocoder-5': { pcm: 'cpu' },
  };
  return { ...targets, ...(outputs[name] ?? { y: 'gpu-buffer' }) };
}

export async function openGraph(backend, files, dir, spec) {
  const path = `${dir}/${spec.name}`;
  const options = { ...backend.sessionOptions, executionProviders: backend.executionProviders };
  if (backend.track === 'node') {
    const { graphSession } = await import('../engines/external.js');
    return graphSession(backend, files, `${path}.onnx`, [`${path}.bin`], options);
  }
  if (backend.executionProviders.includes('webgpu'))
    options.preferredOutputLocation = outputLocations(spec);
  options.externalData = [{ path: `${spec.name}.bin`, data: await files.read(`${path}.bin`) }];
  return backend.ort.InferenceSession.create(await files.read(`${path}.onnx`), options);
}

export async function loadGraphs(backend, files, variant, config, shared) {
  const sessions = new Map();
  const release = () => Promise.all(Array.from(sessions.values(), (s) => s.release()));
  try {
    for (const spec of [...shared.graphs, ...config.graphs]) {
      const dir = spec.name === 'perception' ? 'shared' : variant;
      sessions.set(spec.name, await openGraph(backend, files, dir, spec));
    }
    const weights = await files.read(`${variant}/embeddings.bin`);
    return {
      release,
      stream: () => createStream(backend.ort, sessions, weights, config, shared),
    };
  } catch (error) {
    await release();
    throw error;
  }
}

function createStream(ort, sessions, weights, config, shared) {
  const { dim, ropeDim, theta, pad } = config;
  const float = (data, dims) => new ort.Tensor('float32', data, dims);
  const zeros = (dims) => float(new Float32Array(dims.reduce((a, b) => a * b)), dims);
  const flags = [0, 1].map((n) => float(Float32Array.of(n), [1]));
  const audio = (pcm) => float(pcm, [1, 1024]);
  const silent = zeros([1, 1024]);
  const layers = config.graphs.filter((g) => g.name.startsWith('layers-'));
  const states = new Map();
  for (const spec of [...shared.graphs, ...config.graphs]) {
    const state = {};
    for (const [key, dims] of Object.entries(spec.states))
      state[key] = zeros(dims.map((n) => (typeof n === 'number' ? n : 0)));
    states.set(spec.name, state);
  }
  const view = new DataView(weights.buffer, weights.byteOffset, weights.byteLength);
  const frequencies = Float32Array.from(
    { length: ropeDim / 2 },
    (_, i) => theta ** ((-2 * i) / ropeDim)
  );
  let position = 0;
  let saved;

  async function run(name, feeds) {
    const state = states.get(name);
    const out = await sessions.get(name).run({ ...state, ...feeds });
    for (const key of Object.keys(state)) {
      if (state[key] !== saved?.get(name)[key]) state[key].dispose();
      state[key] = out[`next_${key}`];
    }
    return out;
  }

  function embedding(id) {
    const start = id * (dim + 4);
    const scale = view.getFloat32(start, true);
    const row = new Int8Array(view.buffer, view.byteOffset + start + 4, dim);
    return float(
      Float32Array.from(row, (v) => v * scale),
      [1, dim]
    );
  }

  async function fuse(id, frame, closed, yielded, prime) {
    const { y } = await run('fusion', {
      text: embedding(id),
      encoded: frame ? audio(frame) : silent,
      has_audio: flags[Number(!!frame)],
      closed: flags[Number(closed)],
      yielded: flags[Number(yielded)],
      prime: flags[Number(prime)],
    });
    return y;
  }

  async function step(
    id,
    {
      frame,
      closed = false,
      yielded = false,
      skip = false,
      bias = 0,
      allowTools = true,
      allowed,
    } = {}
  ) {
    let x = await fuse(id, frame, closed, yielded, false);
    const angles = frequencies.map((f) => f * position);
    const dims = [1, angles.length];
    const cos = float(angles.map(Math.cos), dims);
    const sin = float(angles.map(Math.sin), dims);
    position++;
    for (const layer of layers) {
      const out = await run(layer.name, { x, cos, sin });
      x.dispose();
      x = out.y;
    }
    if (skip) {
      x.dispose();
      return;
    }
    const { logits, hidden } = await run('readout', { x });
    x.dispose();
    const scores = logits.data;
    scores[pad] += bias;
    if (!allowTools) scores[config.tool] = -Infinity;
    const token = allowed ? allowed[argmax(allowed.map((id) => scores[id]))] : argmax(scores);
    logits.dispose();
    let probability = 0;
    if (frame) {
      const out = await run('yield', {
        encoded: audio(frame),
        hidden,
        use_null: flags[Number(!closed && config.preset.yield_readout === 'null')],
      });
      probability = out.probability.data[0];
      out.probability.dispose();
    }
    hidden.dispose();
    return { token, probability };
  }

  async function encode(features) {
    const { encoded } = await run('perception', { mel: float(features, [1, 1, 16, 128]) });
    const result = encoded.data.slice();
    encoded.dispose();
    return result;
  }

  async function choose(id, paths) {
    const start = position;
    saved = new Map(Array.from(states, ([name, state]) => [name, { ...state }]));
    try {
      for (let i = 0; paths.length > 1; i++) {
        const allowed = paths.map((path) => path[i]);
        const { token } = await step(id, { allowed });
        paths = paths.filter((path) => path[i] === token);
        id = token;
      }
      return paths[0];
    } finally {
      for (const [name, state] of states) {
        const original = saved.get(name);
        for (const key of Object.keys(state)) {
          if (state[key] !== original[key]) state[key].dispose();
        }
        states.set(name, original);
      }
      position = start;
      saved = undefined;
    }
  }

  return {
    step,
    encode,
    choose,
    get position() {
      return position;
    },
    async prime() {
      const quiet = new Float32Array(16 * 128).fill(Math.log(2 ** -24));
      for (let i = 0; i < 38; i++) await encode(quiet);
      for (let i = 0; i < 36; i++) (await fuse(pad, null, false, false, true)).dispose();
    },
    close() {
      for (const state of states.values())
        for (const tensor of Object.values(state)) tensor.dispose();
      states.clear();
    },
  };
}
