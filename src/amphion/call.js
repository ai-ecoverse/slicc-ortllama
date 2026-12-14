import { decodeCall, message, prompt, toolOptions } from './text.js';

export const SAMPLES = 2560;
export const CONTEXT = 3500;

function rms(pcm) {
  let sum = 0;
  for (const x of pcm) sum += x * x;
  return Math.sqrt(sum / pcm.length);
}

function turns(preset) {
  let voiced = 0;
  let gap = Infinity;
  let over = 0;
  let pending = false;
  const scores = [];
  const recent = [];
  return {
    observe(level, frame, speaking) {
      voiced = level >= 0.01 ? voiced + 1 : 0;
      gap = voiced >= 3 ? 0 : gap + 1;
      over = level >= 0.02 ? over + 1 : 0;
      if (speaking) {
        recent.push(frame);
        if (recent.length > 25) recent.shift();
      }
      return voiced === 2;
    },
    bias() {
      const [min, max] = preset.bias_window;
      return gap >= min && gap <= max ? preset.start_pad_bias : 0;
    },
    due: () => gap >= 20 && Number.isFinite(gap),
    answered() {
      gap = Infinity;
    },
    interrupt(probability) {
      scores.push(probability);
      if (scores.length > preset.yield_window) scores.shift();
      const p = 1 - scores.reduce((keep, score) => keep * (1 - score), 1);
      pending ||= p >= preset.yield_threshold;
      return over >= preset.min_user_speech_frames && (pending || over >= 8);
    },
    finish() {
      const replay = recent.slice(-Math.max(1, over + 2));
      recent.length = 0;
      pending = false;
      scores.length = 0;
      return replay;
    },
  };
}

function mailbox(emit) {
  const waiting = new Map();
  const pending = [];
  let callId = 0;
  let textId = 0;

  function send(text) {
    if (pending.length >= 16) return false;
    pending.push({ role: 'user', text: `[USER TEXT #${++textId}] ${text.slice(0, 512)}` });
    return true;
  }

  function result(id, text, failed = false) {
    const label = waiting.get(id);
    if (!waiting.delete(id)) return false;
    pending.push({
      role: 'tool',
      text: `result ${failed ? 'failed' : 'done'}\n${label}${text.slice(0, 512)}`,
    });
    return true;
  }

  function dispatch(call, raw) {
    const key = ++callId;
    waiting.set(key, call ? `${call.name} #${key}: ` : '');
    if (call) emit({ type: 'tool_call', id: key, ...call });
    else {
      emit({ type: 'tool_rejected', id: key, raw });
      result(key, 'Invalid tool call. No action was taken.', true);
    }
  }

  return { pending, send, result, dispatch };
}

async function prepare(graphs, config, vocab, definitions, instructions, progress) {
  if (new Set(definitions.map((fn) => fn.name)).size !== definitions.length)
    throw new Error('Duplicate tool name');
  await graphs.prime();
  const ids = prompt(config, vocab, definitions, instructions);
  for (const [i, id] of ids.entries()) {
    await graphs.step(id, { skip: true });
    if (i % 8 === 0) progress((i + 1) / ids.length);
  }
}

export async function startCall(graphs, features, config, vocab, options = {}) {
  const {
    tools = [],
    instructions,
    emit = () => {},
    progress = () => {},
    requireInput = false,
  } = options;
  const { pad, header, end, tool } = config;
  const turn = turns(config.preset);
  const decode = vocab.decoder();
  const allowTools = tools.length > 0;
  const { choices, routes, definitions } = toolOptions(vocab, tools, options.routeTools);
  const { pending, send, result, dispatch } = mailbox(emit);
  let previous = pad;
  let speaking = false;
  let replay;
  let closed = false;
  let busy = false;
  let resultWait = Infinity;
  let request = requireInput ? null : 'user';
  let utterance;

  async function insert(ids) {
    for (const id of ids) await graphs.step(id, { skip: true });
  }

  async function route(fromVoice) {
    const path = await graphs.choose(tool, routes);
    if (path === routes.at(-1)) return false;
    const name = tools[routes.indexOf(path)].name;
    if (fromVoice && options.allowVoiceTool && !(await options.allowVoiceTool(name, utterance)))
      return false;
    await insert([tool, ...path]);
    previous = end;
    dispatch({ name, arguments: {} });
    return true;
  }

  function finish(interrupted) {
    const tail = decode();
    if (tail && !interrupted) emit({ type: 'text', delta: tail });
    const frames = turn.finish();
    if (interrupted) replay = frames;
    if (speaking) emit({ type: interrupted ? 'interrupt' : 'end' });
    speaking = false;
  }

  async function accept(token) {
    if (token === header[0]) {
      const source = request;
      request = null;
      resultWait = Infinity;
      finish(false);
      turn.answered();
      await insert(header.slice(0, -1));
      const first = await graphs.step(header.at(-1), {
        bias: -Infinity,
        allowTools: allowTools && !routes,
      });
      if (routes && (source === 'user' || source === 'voice') && (await route(source === 'voice')))
        return;
      token = first.token;
      if (token !== tool && token !== end) {
        speaking = true;
        emit({ type: 'start' });
      }
    }
    previous = token;
    if (token === tool) {
      request = null;
      finish(false);
      const { call, raw } = await decodeCall(graphs, config, vocab, tools, choices);
      previous = end;
      dispatch(call, raw);
    } else if (token === end) finish(false);
    else if (speaking && token !== pad) {
      const delta = decode(token);
      if (delta) emit({ type: 'text', delta });
    }
  }

  async function readPending() {
    if (pending.length && previous !== end && !speaking && !replay) {
      const { role, text } = pending.shift();
      await insert(message(config, vocab, role, text));
      request = role;
      resultWait = role === 'user' ? 0 : 16;
    }
  }

  function respond(token, level) {
    if (requireInput && !speaking && !request) {
      previous = pad;
      return;
    }
    if (requireInput && speaking && token === header[0]) return accept(end);
    if (level >= 0.01) resultWait = Infinity;
    const force = !speaking && token === pad && (turn.due() || resultWait <= 0);
    resultWait--;
    return accept(force ? header[0] : token);
  }

  async function slot(frame, level, inputId) {
    await readPending();
    const onset = turn.observe(level, frame, speaking);
    if (requireInput ? onset && !speaking : level >= 0.02) {
      request = 'voice';
      utterance = inputId;
    }
    const { token, probability } = await graphs.step(previous, {
      frame,
      allowTools: allowTools && !routes,
      closed: !replay && (previous === pad || (!speaking && previous !== end)),
      yielded: !!replay,
      bias: speaking ? 0 : turn.bias(),
    });
    if (replay) {
      for (const sample of [...replay, frame])
        await graphs.step(pad, { frame: sample, closed: true, skip: true });
      replay = null;
    } else if (speaking && turn.interrupt(probability)) {
      previous = pad;
      finish(true);
      request = 'voice';
      utterance = inputId;
    } else await respond(token, level);
    return probability;
  }

  function close() {
    if (closed) return;
    closed = true;
    if (!busy) graphs.close();
  }

  try {
    await prepare(graphs, config, vocab, definitions, instructions, progress);
  } catch (error) {
    close();
    throw error;
  }

  return {
    send: (text) => !closed && send(text),
    result: (id, text, failed) => !closed && result(id, text, failed),
    close,
    cancel() {
      if (busy || closed || !speaking) return false;
      previous = pad;
      finish(true);
      replay = null;
      return true;
    },
    async push(pcm, inputId) {
      if (closed || busy) throw new Error('Call is closed or busy');
      if (pcm.length !== SAMPLES) throw new RangeError('Expected 2560 mono samples at 16 kHz');
      busy = true;
      try {
        const encoded = await graphs.encode(features(pcm));
        const first = await slot(encoded.subarray(0, 1024), rms(pcm.subarray(0, 1280)), inputId);
        const second = await slot(encoded.subarray(1024), rms(pcm.subarray(1280)), inputId);
        if (graphs.position >= CONTEXT) {
          finish(false);
          close();
          emit({ type: 'limit' });
        }
        return [first, second];
      } finally {
        busy = false;
        if (closed) graphs.close();
      }
    },
  };
}
