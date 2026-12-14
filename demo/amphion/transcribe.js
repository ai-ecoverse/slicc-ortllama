import { createWhisper } from '../../src/whisper/model.js';
import { createTokenizer } from '../../src/whisper/tokenizer.js';

export async function transcriber(ort, files) {
  const session = async (name) =>
    ort.InferenceSession.create(await files.read('onnx/' + name + '_quantized.onnx'), {
      executionProviders: ['wasm'],
    });
  return createWhisper({
    ort,
    encoder: await session('encoder_model'),
    decoder: await session('decoder_model_merged'),
    tokenizer: createTokenizer(await files.json('tokenizer.json')),
    config: await files.json('config.json'),
    generation: await files.json('generation_config.json'),
    preprocessor: await files.json('preprocessor_config.json'),
  });
}
