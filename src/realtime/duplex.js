import { createResampler, decodePcm16, encodePcm16 } from '../audio/pcm.js';
import { badRequest, errorBody, HttpError } from '../http/errors.js';
import { PRIORITY } from '../runtime.js';
import { randomId } from './session.js';
import { speech } from './speech.js';

const MAX_QUEUED = 512 * 1024;
const MAX_EVENTS = 128;
const MAX_PENDING = 16;

function options(session) {
  if (!session || (session.type !== undefined && session.type !== 'duplex'))
    throw badRequest('expected a duplex session', 'session.type');
  const { model, tools = [], instructions = '', output_modalities: output } = session;
  if (typeof model !== 'string' || !model.trim())
    throw badRequest('model is required', 'session.model');
  const { type = 'audio/pcm', rate = 16000 } = session.audio?.input?.format ?? {};
  if (type !== 'audio/pcm' || !Number.isInteger(rate) || rate < 8000 || rate > 48000)
    throw badRequest('expected audio/pcm at 8000–48000 Hz', 'session.audio.input.format');
  if (
    output !== undefined &&
    (!Array.isArray(output) || output.length !== 1 || !['text', 'audio'].includes(output[0]))
  )
    throw badRequest('choose one output modality, text or audio', 'session.output_modalities');
  if (
    typeof instructions !== 'string' ||
    !Array.isArray(tools) ||
    tools.length > MAX_PENDING ||
    JSON.stringify([instructions, tools]).length > 4096
  )
    throw badRequest('invalid or oversized instructions or tools', 'session');
  const names = new Set();
  for (const tool of tools) {
    const name = tool?.name;
    const params = tool?.parameters;
    if (
      tool?.type !== 'function' ||
      typeof name !== 'string' ||
      !/^[\w-]{1,64}$/.test(name) ||
      names.has(name) ||
      name === 'answer' ||
      params?.type !== 'object' ||
      !params.properties ||
      typeof params.properties !== 'object' ||
      Array.isArray(params.properties) ||
      Object.values(params.properties).some(
        (p) => p?.type !== 'string' || (p.enum !== undefined && !Array.isArray(p.enum))
      ) ||
      (params.required !== undefined &&
        (!Array.isArray(params.required) ||
          params.required.some((k) => !Object.hasOwn(params.properties, k))))
    )
      throw badRequest('expected unique functions with string parameters', 'session.tools');
    names.add(name);
  }
  return {
    model,
    rate,
    output: output?.[0],
    instructions,
    tools: tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
  };
}

export class DuplexSession {
  constructor({ catalog, runtime, send, end }) {
    this.catalog = catalog;
    this.runtime = runtime;
    this.send = send;
    this.end = end;
    this.session = { id: randomId('sess'), object: 'realtime.session', type: 'duplex' };
    this.inbox = Promise.resolve();
    this.bytes = this.count = 0;
    this.calls = new Map();
    this.abort = new AbortController();
  }

  emit(type, fields) {
    if (!this.closed) this.send({ type, event_id: randomId('event'), ...fields });
  }

  start() {
    this.emit('session.created', { session: this.session });
  }

  fail(error, eventId = null) {
    this.emit('error', { error: { ...errorBody(error).body.error, event_id: eventId } });
  }

  receive(text) {
    if (this.closed) return;
    const bytes = Buffer.byteLength(text);
    if (this.count >= MAX_EVENTS || this.bytes + bytes > MAX_QUEUED) {
      this.fail(new HttpError(429, 'duplex input queue is full', { code: 'input_overflow' }));
      this.finish('input_overflow');
      return;
    }
    this.count++;
    this.bytes += bytes;
    this.inbox = this.inbox.then(async () => {
      let event;
      try {
        if (this.closed) return;
        event = JSON.parse(text);
        await this.dispatch(event);
      } catch (error) {
        this.fail(
          error instanceof SyntaxError ? badRequest('invalid JSON') : error,
          event?.event_id
        );
      } finally {
        this.count--;
        this.bytes -= bytes;
      }
    });
    return this.inbox;
  }

  async dispatch(event) {
    if (event?.type === 'session.update') return this.configure(event.session);
    if (!this.call) throw badRequest('send session.update before starting a call');
    switch (event?.type) {
      case 'input_audio_buffer.append':
        return this.append(event);
      case 'input_audio_buffer.clear':
        this.reset();
        this.emit('input_audio_buffer.cleared');
        return;
      case 'conversation.item.create':
        return this.item(event.item);
      case 'response.cancel':
        if (!this.response || (event.response_id && event.response_id !== this.response))
          throw badRequest('no matching active response', 'response_id');
        this.call.cancel();
        this.complete('cancelled');
        return;
      default:
        throw badRequest('unsupported duplex event', 'type');
    }
  }

  run(task) {
    return this.runtime.run(PRIORITY.realtime, task, this.abort.signal);
  }

  async configure(session) {
    if (this.call) throw badRequest('open a new session to change models or instructions');
    const { model, rate, output, instructions, tools } = options(session);
    const resolved = await this.catalog.resolve(model);
    if (resolved.engine.capability !== 'duplex')
      throw badRequest('expected a duplex model', 'session.model');
    const held = await this.runtime.hold(resolved, this.abort.signal);
    try {
      const instance = held.instance;
      const audio = output ? output === 'audio' : Boolean(instance.speaker);
      if (audio && !instance.speaker)
        throw badRequest('model has no speech output', 'session.output_modalities');
      const speaker = audio && (await this.run(() => instance.speaker()));
      this.call = await this.run(() =>
        instance.call({
          instructions,
          tools,
          routeTools: true,
          emit: (event) => this.onModel(event),
        })
      );
      this.held = held;
      this.session = {
        ...this.session,
        model,
        instructions,
        tools: session.tools ?? [],
        output_modalities: [audio ? 'audio' : 'text'],
        audio: {
          input: { format: { type: 'audio/pcm', rate } },
          output: audio ? { format: { type: 'audio/pcm', rate: speaker.sampleRate } } : null,
        },
      };
      this.reset();
      if (audio)
        this.voice = speech(
          speaker,
          (event) => this.onVoice(event),
          (step) => this.run(step)
        );
      this.emit('session.updated', { session: this.session });
    } catch (error) {
      this.runtime.unhold(held);
      throw error;
    }
  }

  reset() {
    const { sampleRate, blockSize } = this.held.instance;
    this.resample = createResampler(this.session.audio.input.format.rate, sampleRate);
    this.block = new Float32Array(blockSize);
    this.used = 0;
  }

  async append({ audio, event_id }) {
    if (
      typeof audio !== 'string' ||
      !audio.length ||
      audio.length > 128 * 1024 ||
      audio.length % 4 ||
      /[^A-Za-z0-9+/=]/.test(audio)
    )
      throw badRequest('expected base64 PCM16 audio', 'audio');
    const bytes = Buffer.from(audio, 'base64');
    if (bytes.length % 2 || bytes.toString('base64') !== audio)
      throw badRequest('invalid PCM16 audio', 'audio');
    const samples = this.resample(decodePcm16(bytes, this.session.audio.input.format.rate).samples);
    try {
      for (let i = 0; i < samples.length && !this.closed; ) {
        const n = Math.min(samples.length - i, this.block.length - this.used);
        this.block.set(samples.subarray(i, i + n), this.used);
        i += n;
        this.used += n;
        if (this.used === this.block.length) {
          this.used = 0;
          await this.run(() => this.call.push(this.block));
        }
      }
      this.emit('input_audio_buffer.processed', { client_event_id: event_id });
    } catch (error) {
      this.fail(error, event_id);
      this.finish('inference_failed');
    }
  }

  item(item) {
    if (item?.type === 'function_call_output') {
      const id = this.calls.get(item.call_id);
      if (
        id === undefined ||
        typeof item.output !== 'string' ||
        item.output.length > 512 ||
        !this.call.result(id, item.output, item.failed === true)
      )
        throw badRequest('expected a pending call_id and up to 512 characters of output', 'item');
      this.calls.delete(item.call_id);
    } else {
      const part = item?.content?.[0];
      if (
        item?.type !== 'message' ||
        item.role !== 'user' ||
        !Array.isArray(item.content) ||
        item.content.length !== 1 ||
        part?.type !== 'input_text' ||
        typeof part.text !== 'string' ||
        !part.text.trim() ||
        part.text.length > 512 ||
        !this.call.send(part.text)
      )
        throw badRequest('expected one user input_text up to 512 characters', 'item');
    }
    this.emit('conversation.item.done', { item });
  }

  onModel(event) {
    if (this.closed) return;
    switch (event.type) {
      case 'start':
        this.complete('cancelled');
        this.response = randomId('resp');
        this.emit('response.created', { response: { id: this.response, status: 'in_progress' } });
        this.speak('begin');
        break;
      case 'text':
        this.emit('response.output_text.delta', { response_id: this.response, delta: event.delta });
        this.speak('text', event.delta);
        break;
      case 'end':
        if (this.voice) this.speak('end');
        else this.complete('completed');
        break;
      case 'interrupt':
        this.complete('cancelled');
        break;
      case 'tool_call': {
        if (this.calls.size >= MAX_PENDING) return this.finish('too_many_calls');
        const callId = randomId('call');
        this.calls.set(callId, event.id);
        this.emit('response.output_item.done', {
          item: {
            type: 'function_call',
            call_id: callId,
            name: event.name,
            arguments: JSON.stringify(event.arguments),
          },
        });
        break;
      }
      case 'tool_rejected':
        this.fail(badRequest('invalid function call'));
        break;
      case 'limit':
        this.finish('context_limit');
        break;
    }
  }

  speak(type, delta) {
    this.voice?.({ type, delta, epoch: this.response }).catch((error) => {
      if (this.closed) return;
      this.fail(error);
      this.finish('speech_failed');
    });
  }

  onVoice({ type, epoch, pcm }) {
    if (this.response !== epoch) return;
    if (type === 'complete') this.complete('completed');
    else
      this.emit('response.output_audio.delta', {
        response_id: epoch,
        delta: Buffer.from(encodePcm16(pcm)).toString('base64'),
      });
  }

  complete(status) {
    if (!this.response) return;
    if (status === 'cancelled') this.speak('cancel');
    this.emit('response.done', { response: { id: this.response, status } });
    this.response = null;
  }

  finish(reason) {
    if (this.closed) return;
    this.complete('cancelled');
    this.emit('session.done', { reason });
    this.close();
    this.end();
  }

  close() {
    if (!this.closed) {
      this.closed = true;
      this.abort.abort();
      this.closing = this.shutdown();
    }
    return this.closing;
  }

  async shutdown() {
    await this.inbox;
    await this.voice?.({ type: 'cancel' }).catch(() => {});
    this.call?.close();
    if (this.held) this.runtime.unhold(this.held);
    this.calls.clear();
  }
}
