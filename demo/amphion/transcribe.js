import { createWhisper } from '../../src/whisper/model.js';
import { createTokenizer } from '../../src/whisper/tokenizer.js';

export function captionGraphs(variant) {
  const suffix = variant === 'q8' ? 'quantized' : variant;
  return ['encoder_model', 'decoder_model_merged'].map(
    (name) => 'onnx/' + name + '_' + suffix + '.onnx'
  );
}

export async function transcriber(
  ort,
  files,
  { engine = 'whisper', variant = 'q8', Tokenizer } = {}
) {
  async function session(name) {
    const weights = name + '_data';
    const options = { executionProviders: ['wasm'] };
    if (await files.exists(weights))
      options.externalData = [{ path: weights.split('/').at(-1), data: await files.read(weights) }];
    return ort.InferenceSession.create(await files.read(name), options);
  }
  const [encoder, decoder] = captionGraphs(variant);
  const config = {
    ort,
    config: await files.json('config.json'),
    generation: await files.json('generation_config.json'),
    preprocessor: await files.json('preprocessor_config.json'),
  };
  const tokenizer = await files.json('tokenizer.json');
  let create = createWhisper;
  if (engine === 'cohere') {
    const { createCohere } = await import('../../src/cohere/model.js');
    create = createCohere;
    config.processor = await files.json('processor_config.json');
    config.tokenizer = new Tokenizer(tokenizer, await files.json('tokenizer_config.json'));
    config.alignment = new Tokenizer(
      await files.json('alignment_tokenizer/tokenizer.json'),
      await files.json('alignment_tokenizer/tokenizer_config.json')
    );
  } else config.tokenizer = createTokenizer(tokenizer);
  config.encoder = await session(encoder);
  try {
    config.decoder = await session(decoder);
    return create(config);
  } catch (error) {
    await config.decoder?.release();
    await config.encoder.release();
    throw error;
  }
}
