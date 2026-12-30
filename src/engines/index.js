import { amphion } from './amphion.js';
import { cohere } from './cohere.js';
import { decoder } from './decoder/index.js';
import { dexter } from './dexter/index.js';
import { embedding } from './embedding.js';
import { gguf, ggufDecisions } from './gguf.js';
import { jev } from './jev.js';
import { kokoro } from './kokoro.js';
import { parakeet } from './parakeet.js';
import { phonon } from './phonon.js';
import { silero } from './silero.js';
import { systemone } from './systemone.js';
import { tinyasr } from './tinyasr.js';
import { whisper } from './whisper.js';

export const ENGINES = [
  amphion,
  systemone,
  jev,
  whisper,
  parakeet,
  cohere,
  tinyasr,
  dexter,
  silero,
  kokoro,
  phonon,
  embedding,
  decoder,
  ggufDecisions,
  gguf,
];

export async function detectEngine(files, engines = ENGINES) {
  for (const engine of engines) {
    const info = await engine.detect(files);
    if (info) return { engine, info };
  }
  return null;
}
