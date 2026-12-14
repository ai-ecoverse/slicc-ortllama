import { on } from 'node:events';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import WebSocket from 'ws';
import { encodePcm16, toMono16k, wavHeader } from '../../src/audio/pcm.js';
import { DEFAULT_PORT } from '../../src/config.js';
import { execute, instructions, tools } from './tools.js';

export async function example({
  port = process.env.ORTLLAMA_PORT ?? DEFAULT_PORT,
  apiKey = process.env.ORTLLAMA_API_KEY,
  model = process.env.AMPHION_MODEL ?? 'mohsenvand/AmphionLive-1.0-WebGPU:1.7B',
  input,
  run = execute,
  signal = AbortSignal.timeout(180000),
}) {
  const ws = new WebSocket(`ws://127.0.0.1:${port}/v1/realtime?intent=duplex`, 'realtime', {
    headers: apiKey ? { authorization: `Bearer ${apiKey}` } : {},
  });
  const send = (event) => ws.send(JSON.stringify(event));
  const item = (item) => send({ type: 'conversation.item.create', item });
  const chunks = [];
  let at = 0;
  let text = '';
  let rate;
  try {
    for await (const [data] of on(ws, 'message', { close: ['close'], signal })) {
      const event = JSON.parse(data);
      switch (event.type) {
        case 'session.created':
          send({
            type: 'session.update',
            session: {
              type: 'duplex',
              model,
              instructions,
              output_modalities: ['audio'],
              tools: tools.map((tool) => ({ type: 'function', ...tool })),
            },
          });
          break;
        case 'session.updated':
          rate = event.session.audio.output.format.rate;
          if (!input)
            item({
              type: 'message',
              role: 'user',
              content: [{ type: 'input_text', text: 'Please use the get_time tool.' }],
            });
          break;
        case 'response.output_item.done': {
          const { name, call_id } = event.item;
          const result = (output, failed = false) => {
            if (ws.readyState === ws.OPEN)
              item({ type: 'function_call_output', call_id, output, failed });
          };
          Promise.resolve()
            .then(() => run(name))
            .then(
              (value) => result(String(value)),
              () => result('Tool failed', true)
            );
          break;
        }
        case 'response.output_audio.delta':
          chunks.push(Buffer.from(event.delta, 'base64'));
          break;
        case 'response.output_text.delta':
          text += event.delta;
          break;
        case 'response.done':
          if (event.response.status === 'completed') {
            const pcm = Buffer.concat(chunks);
            return { text, wav: Buffer.concat([wavHeader(rate, pcm.length), pcm]) };
          }
          chunks.length = 0;
          text = '';
          break;
        case 'error':
          throw new Error(event.error.message);
      }
      if (event.type === 'session.updated' || event.type === 'input_audio_buffer.processed') {
        const block = new Float32Array(2560);
        if (input) block.set(input.subarray(at, at + block.length));
        at += block.length;
        send({
          type: 'input_audio_buffer.append',
          audio: Buffer.from(encodePcm16(block)).toString('base64'),
        });
      }
    }
    throw new Error('Session closed before a reply');
  } finally {
    ws.close();
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const input = process.argv[2] && toMono16k(await readFile(process.argv[2]));
  const { text, wav } = await example({ input });
  console.error(text);
  if (!process.stdout.isTTY) process.stdout.write(wav);
}
