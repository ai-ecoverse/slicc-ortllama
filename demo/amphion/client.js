import { captions } from './captions.js';
import { echoFilter, inputQueue } from './echo.js';
import { scope } from './scope.js';
import { execute, requestsRoll } from './tools.js';

const el = (name) => document.getElementById(name);
const start = el('start');
const mute = el('mute');
const sound = el('sound');
const state = el('state');
const feed = el('feed');
const issue = el('issue');
const elapsed = el('elapsed');
const samples = document.querySelectorAll('.sample');
const meter = scope(document.querySelector('canvas'));
const panel = document.querySelector('.console');
const bar = el('progress');
const size = el('size');
const captionModel = el('captions');
const captionModes = {
  whisper: { engine: 'whisper', label: 'Whisper' },
  cohere: { engine: 'cohere', label: 'Cohere · Auto' },
  'cohere-en': { engine: 'cohere', label: 'Cohere · English', language: 'en' },
};
let session;
let quiet = false;

function report(message = '') {
  issue.textContent = message;
  issue.hidden = !message;
}

function status(label, progress) {
  state.textContent = label;
  bar.hidden = progress === undefined;
  document.querySelector('.legend').hidden = !bar.hidden;
  if (!bar.hidden) bar.firstElementChild.style.width = `${progress * 100}%`;
}

function log(label, text = '', kind = '') {
  el('empty').hidden = true;
  el('clear').hidden = false;
  const row = document.createElement('article');
  row.className = kind;
  const title = document.createElement('strong');
  title.textContent = label;
  const content = document.createTextNode(text);
  row.append(title, content);
  feed.append(row);
  feed.scrollTop = feed.scrollHeight;
  return content;
}

function toggle(button, on, device) {
  button.setAttribute('aria-pressed', String(on));
  button.title = `${on ? 'Unmute' : 'Mute'} ${device}`;
  button.setAttribute('aria-label', button.title);
}

function stopAudio(s) {
  s.queue.resume();
  s.epoch++;
  if (s.voice) {
    s.voice.postMessage({ type: 'cancel' });
    s.rendering = 0;
    s.buffers.length = 0;
    s.arrival = s.interval = 0;
  }
  s.phrase = '';
  for (const source of s.sources) source.stop();
  s.sources.clear();
  s.next = 0;
}

function finish(s, label = 'Call ended') {
  if (s !== session) return;
  session = null;
  stopAudio(s);
  for (const track of s.stream?.getTracks() ?? []) track.stop();
  s.capture?.disconnect();
  s.worker?.terminate();
  s.voice?.terminate();
  s.vocoder?.terminate();
  s.captions?.end();
  s.context?.close();
  clearInterval(s.timer);
  panel.classList.remove('live', 'active');
  meter.active(false);
  mute.disabled = true;
  size.disabled = size.options.length < 2;
  captionModel.disabled = captionModel.options.length < 2;
  toggle(mute, false, 'microphone');
  start.querySelector('span').textContent = 'Start call';
  for (const sample of samples) sample.disabled = false;
  status(label);
  el('speed').textContent = (s.sample && s.stats) || 'WebGPU';
  el('playback').textContent = s.voice ? 'Dots Talker · 48 kHz' : 'Full duplex';
}

function fail(s, error) {
  if (s !== session) return;
  finish(s, 'Call unavailable');
  report(
    error.name === 'NotAllowedError'
      ? 'Microphone access was denied. Allow access in site settings or try a sample below.'
      : error.message || String(error)
  );
}

function play(s, audio) {
  const node = s.context.createBufferSource();
  node.buffer = audio;
  node.connect(s.capture, 0, 1);
  s.sources.add(node);
  node.onended = () => s.sources.delete(node);
  const when = Math.max(s.context.currentTime + 0.015, s.next);
  node.start(when);
  s.next = when + audio.duration;
}

function playback(s, event) {
  if (event.epoch !== s.epoch || quiet || s.interrupted) return;
  if (event.type === 'pcm') {
    const now = performance.now();
    if (s.arrival) {
      const gap = now - s.arrival;
      s.interval = s.interval ? 0.7 * s.interval + 0.3 * gap : gap;
    }
    s.arrival = now;
    const buffer = s.context.createBuffer(1, event.pcm.length, event.rate);
    buffer.copyToChannel(event.pcm, 0);
    s.buffers.push(buffer);
    s.duration += buffer.duration;
    const ratio = s.interval / (buffer.duration * 1000);
    const lead = Math.min(8, 2 + Math.ceil(Math.max(0, ratio - 1) * 10));
    if (s.next <= s.context.currentTime && s.buffers.length < lead) return;
  } else {
    s.queue.resume();
    s.rendering = 0;
    const seconds = (performance.now() - s.voiceStart) / 1000;
    s.stats = `${s.duration.toFixed(1)} s of speech in ${seconds.toFixed(1)} s`;
  }
  for (const buffer of s.buffers.splice(0)) play(s, buffer);
}

async function renderSpeech(s, phrase, epoch) {
  const { default: voice } = await import('./espeak-ng.js');
  if (session !== s || s.epoch !== epoch) return;
  const engine = await voice({
    arguments: ['-w', 'out.wav', '-v', 'en-us', '-s', '165', '--', phrase],
  });
  const audio = await s.context.decodeAudioData(engine.FS.readFile('out.wav').slice().buffer);
  if (session === s && s.epoch === epoch) play(s, audio);
}

function speak(s) {
  const phrase = s.phrase.trim();
  s.phrase = '';
  if (!phrase || quiet || s.interrupted) return;
  const epoch = s.epoch;
  s.rendering++;
  s.audio = s.audio
    .then(() => renderSpeech(s, phrase, epoch))
    .catch(() => {
      if (s === session && epoch === s.epoch)
        report('Voice playback unavailable. Read the replies in the transcript.');
    })
    .finally(() => {
      s.rendering--;
    });
}

function playing(s) {
  return s.sources.size || s.rendering;
}

function rms(pcm) {
  return Math.sqrt(pcm.reduce((sum, x) => sum + x * x, 0) / pcm.length);
}

function drain(s) {
  if (s.busy || !s.queue.length) return;
  const { pcm, utterance } = s.queue.shift();
  s.busy = true;
  s.worker.postMessage({ type: 'audio', pcm, utterance }, [pcm.buffer]);
}

function audio(s, { pcm, playback }) {
  if (s !== session) return;
  if (s.muted) pcm.fill(0);
  s.filter(pcm, playback);
  const level = rms(pcm);
  const utterance = s.muted ? undefined : s.captions?.push(pcm, level);
  meter.signal(0, level * 10);
  meter.signal(1, rms(playback) * 10);
  s.voiced = playing(s) && level > 0.02 ? s.voiced + 1 : 0;
  if (s.voiced === 2) {
    s.interrupted = true;
    stopAudio(s);
  }
  s.queue.push(pcm, level, utterance);
  drain(s);
}

async function listen(s) {
  if (s.sample) {
    sendRequest(s, s.sample);
  } else {
    status('Waiting for microphone');
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        advanced: [{ echoCancellation: 'all' }],
        noiseSuppression: true,
        autoGainControl: false,
        channelCount: 1,
      },
    });
    if (s !== session) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    s.stream = stream;
    stream.getAudioTracks()[0].onended = () => finish(s, 'Microphone disconnected');
    mute.disabled = false;
    for (const button of samples) button.disabled = false;
  }
  s.capture = new AudioWorkletNode(s.context, 'capture', {
    numberOfInputs: 2,
    outputChannelCount: [1],
  });
  el('playback').textContent = s.voice ? 'Dots Talker · 48 kHz' : 'eSpeak NG';
  if (s.stream) s.context.createMediaStreamSource(s.stream).connect(s.capture);
  s.capture.port.onmessage = ({ data }) => audio(s, data);
  s.capture.connect(s.context.destination);
  s.start = performance.now();
  panel.classList.add('live');
  meter.active(true);
  status(s.sample ? 'Sample call' : 'Listening');
  s.timer = setInterval(() => {
    const seconds = Math.floor((performance.now() - s.start) / 1000);
    elapsed.textContent = [Math.floor(seconds / 60), seconds % 60]
      .map((n) => String(n).padStart(2, '0'))
      .join(':');
    if (s.sample && seconds >= 60) finish(s, 'Sample ended');
  }, 500);
}

function processed(s, ms) {
  s.busy = false;
  s.ms = s.ms ? 0.9 * s.ms + 0.1 * ms : ms;
  el('speed').textContent = `WebGPU · ${Math.round(s.ms / 2)} ms/frame`;
  if (s.queue.length > 6) status('Catching up');
  else if (s.rendering && !s.sources.size) status('Generating speech');
  else if ((s.reply && !s.interrupted) || playing(s)) status('Speaking');
  else status(s.sample ? 'Sample call' : s.muted ? 'Microphone muted' : 'Listening');
  if (s.sample && s.done && !s.reply && !playing(s) && performance.now() - s.done > 2500) {
    finish(s, 'Sample ended');
  } else drain(s);
}

function receive(s, event) {
  if (s !== session) return;
  switch (event.type) {
    case 'progress':
      status(event.label, event.value);
      break;
    case 'ready':
      start.querySelector('span').textContent = s.sample ? 'Stop sample' : 'End call';
      listen(s).catch((e) => fail(s, e));
      break;
    case 'pcm':
    case 'complete':
      playback(s, event);
      break;
    case 'processed':
      processed(s, event.ms);
      break;
    case 'start':
      s.interrupted = false;
      if (s.voice && !quiet) {
        stopAudio(s);
        s.voiceStart = performance.now();
        s.duration = 0;
        s.voice.postMessage({ type: 'begin', epoch: s.epoch });
        s.rendering = 1;
      }
      s.reply = log('AmphionLive', '', 'agent');
      break;
    case 'text':
      s.reply.appendData(event.delta);
      feed.scrollTop = feed.scrollHeight;
      if (s.voice) {
        if (s.rendering) s.voice.postMessage({ ...event, epoch: s.epoch });
        break;
      }
      s.phrase += event.delta;
      if (
        /[.!?,;。！？]\s*$/.test(s.phrase) ||
        (s.phrase.length > 55 && event.delta.startsWith(' '))
      )
        speak(s);
      break;
    case 'end':
      s.reply = null;
      if (!s.voice) speak(s);
      else if (s.rendering) {
        if (!s.voiced) s.queue.playbackTail();
        s.voice.postMessage({ type: 'end', epoch: s.epoch });
      }
      s.done = performance.now();
      break;
    case 'interrupt':
      s.reply?.appendData(' …');
      s.reply = null;
      stopAudio(s);
      status('Listening');
      break;
    case 'tool_call': {
      s.queue.resume();
      const text = execute(event.name);
      log('Tool result', `${event.name}() → ${text}`, 'tool');
      s.worker.postMessage({ type: 'result', id: event.id, text });
      s.done = 0;
      break;
    }
    case 'tool_rejected':
      log('Invalid tool call', 'No action was taken.', 'tool');
      break;
    case 'limit':
      finish(s, 'Context full · start a new call');
      break;
    case 'error':
      fail(s, new Error(event.message));
      break;
  }
}

async function getManifest(variant) {
  const query = new URLSearchParams();
  if (variant) query.set('variant', variant);
  if (captionModel.value) query.set('captions', captionModes[captionModel.value].engine);
  const response = await fetch(query.size ? '/model?' + query : '/model');
  if (!response.ok) throw new Error('Model unavailable. Reload to see the cached models.');
  return response.json();
}

function startCaptions(s, manifest) {
  const unavailable = () => {
    if (session === s)
      report('Captions unavailable. You can still talk. Use the Roll the dice button for rolls.');
  };
  if (!manifest) return unavailable();
  try {
    s.captions = captions(
      new Worker('./worker.js', { type: 'module' }),
      { ...manifest, language: captionModes[captionModel.value]?.language },
      () => log('You', 'Listening…', 'user'),
      unavailable,
      (utterance, text) => {
        if (session === s)
          s.worker.postMessage({ type: 'rollIntent', utterance, allowed: requestsRoll(text) });
      }
    );
  } catch {
    unavailable();
  }
}

async function begin(sample) {
  const s = {
    sample,
    queue: inputQueue(),
    phrase: '',
    sources: new Set(),
    buffers: [],
    filter: echoFilter(),
    voiced: 0,
    rendering: 0,
    epoch: 0,
    next: 0,
    audio: Promise.resolve(),
  };
  session = s;
  size.disabled = true;
  captionModel.disabled = true;
  panel.classList.add('active');
  start.querySelector('span').textContent = 'Cancel';
  elapsed.textContent = '00:00';
  for (const button of samples) button.disabled = true;
  status('Connecting', 0);
  report();
  try {
    s.context = new AudioContext();
    await s.context.resume();
    await s.context.audioWorklet.addModule('./capture.js');
    const manifest = await getManifest(size.value);
    if (s !== session) return;
    const loading = new Map();
    function launch(type, port) {
      const worker = new Worker('./worker.js', { type: 'module' });
      loading.set(worker, 0);
      worker.onerror = (e) => fail(s, new Error(e.message || 'The model worker stopped.'));
      worker.onmessage = ({ data }) => {
        if (s !== session) return;
        if (data.type === 'ready') {
          loading.delete(worker);
          if (loading.size) return;
        }
        if (data.type === 'progress' && loading.size > 1) {
          loading.set(worker, data.value);
          const value = Array.from(loading.values()).reduce((a, b) => a + b, 0) / loading.size;
          status('Loading AmphionLive and Dots Talker · ' + Math.round(100 * value) + '%', value);
        } else receive(s, data);
      };
      worker.postMessage({ type, manifest, port }, port ? [port] : []);
      return worker;
    }
    if (manifest.talker) {
      const { port1, port2 } = new MessageChannel();
      s.voice = launch('loadVoice', port1);
      s.vocoder = launch('loadVocoder', port2);
    }
    s.worker = launch('start');
    if (!sample) startCaptions(s, manifest.captions);
  } catch (error) {
    fail(s, error);
  }
}

start.onclick = () => (session ? finish(session) : begin());
function sendRequest(s, sample) {
  s.queue.resume();
  const text =
    sample === 'time' ? 'Please use the get_time tool.' : 'Please use the roll_dice tool.';
  log('You · text', text, 'user');
  s.worker.postMessage({ type: 'text', text });
}
for (const button of samples)
  button.onclick = () =>
    session ? sendRequest(session, button.dataset.clip) : begin(button.dataset.clip);
mute.onclick = () => {
  session.muted = !session.muted;
  session.stream.getAudioTracks()[0].enabled = !session.muted;
  session.queue.clear();
  if (session.muted) session.captions?.flush();
  toggle(mute, session.muted, 'microphone');
};
sound.onclick = () => {
  quiet = !quiet;
  if (quiet && session) stopAudio(session);
  toggle(sound, quiet, 'speaker');
};
el('clear').onclick = () => {
  session?.captions?.clear();
  const reply = session?.reply?.parentNode;
  feed.replaceChildren();
  el('empty').hidden = Boolean(reply);
  el('clear').hidden = !reply;
  if (reply) feed.append(reply);
};
window.addEventListener('pagehide', () => {
  if (session) finish(session);
});
getManifest()
  .then(({ variants, variant, talker, captions, captionSizes = {} }) => {
    for (const name of Object.keys(variants)) {
      const option = document.createElement('option');
      option.value = option.textContent = name;
      size.append(option);
    }
    const params = new URLSearchParams(window.location.search);
    const requested = params.get('model');
    size.value = Object.hasOwn(variants, requested) ? requested : variant;
    size.disabled = Boolean(session) || size.options.length < 2;
    for (const [mode, { engine, label }] of Object.entries(captionModes)) {
      if (!Object.hasOwn(captionSizes, engine)) continue;
      const option = document.createElement('option');
      option.value = mode;
      option.textContent = label;
      captionModel.append(option);
    }
    const choice = params.get('captions');
    captionModel.value = Object.hasOwn(captionSizes, captionModes[choice]?.engine)
      ? choice
      : (captions?.engine ?? '');
    captionModel.hidden = !captionModel.options.length;
    captionModel.disabled = Boolean(session) || captionModel.options.length < 2;
    function showWeight() {
      const selected = captionModes[captionModel.value]?.engine;
      const delta = (captionSizes[selected] ?? 0) - (captionSizes[captions?.engine] ?? 0);
      el('weight').textContent =
        `${((variants[size.value] + delta) / 1e9).toFixed(2)} GB on first use`;
    }
    size.onchange = captionModel.onchange = () => {
      showWeight();
      const url = new URL(window.location.href);
      url.searchParams.set('model', size.value);
      if (captionModel.value) url.searchParams.set('captions', captionModel.value);
      window.history.replaceState(null, '', url);
    };
    showWeight();
    if (!session) el('playback').textContent = talker ? 'Dots Talker · 48 kHz' : 'eSpeak NG';
  })
  .catch(() => report('Model cache unavailable.'));
