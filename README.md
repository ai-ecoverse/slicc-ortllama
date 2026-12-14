# slicc-ortllama

[![npm](https://img.shields.io/npm/v/@ai-ecoverse/slicc-ortllama)](https://www.npmjs.com/package/@ai-ecoverse/slicc-ortllama)
[![CI](https://github.com/ai-ecoverse/slicc-ortllama/actions/workflows/ci.yml/badge.svg)](https://github.com/ai-ecoverse/slicc-ortllama/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/ai-ecoverse/slicc-ortllama)](LICENSE)

A local model server. ortllama runs ONNX models on [ONNX Runtime](https://onnxruntime.ai) and serves them over OpenAI-style HTTP APIs, so any OpenAI client can chat, decide, embed, transcribe and speak without a cloud model. The same code runs in two places:
- **In the browser**, as a [slicc-kernel](https://github.com/ai-ecoverse/slicc-kernel) program on [slicc-jsh](https://github.com/ai-ecoverse/slicc-jsh)'s `node`, on `onnxruntime-web` (WebGPU, single-threaded WASM as the fallback). It listens on the kernel's loopback, which the page and the [slicc-agent](https://github.com/ai-ecoverse/slicc-agent) worker reach as `http://<port>.kernel.localhost` ([how the kernel names its loopback](https://github.com/ai-ecoverse/slicc-kernel#network)).
- **On a host**, on Node 24+ with `onnxruntime-node`.

Models come only from the Hugging Face cache: ortllama downloads nothing, and fetches nothing while it serves.

| For                  | Route                                                     | Default model (role)                                                           |
| -------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------ |
| chat, tools, images  | `POST /v1/chat/completions`                               | Ministral 3 3B Instruct (`chat`), Ministral 3 3B Reasoning (`chat-reasoning`)  |
| decisions            | `POST /v1/systemone`                                      | Kev 0.8B on [kev.js](https://github.com/ai-ecoverse/kev.js) (`decisions`)      |
| embeddings           | `POST /v1/embeddings`                                     | EmbeddingGemma 2 (`embed`)                                                     |
| computer use         | `POST /v1/dexter/step`                                    | Dexter-1 0.8B (`computer-use`)                                                 |
| transcription        | `POST /v1/audio/transcriptions`, `GET /v1/realtime`       | Whisper tiny (`transcribe`, `realtime-transcribe`), Silero VAD (`vad`)         |
| speech               | `POST /v1/audio/speech`                                   | Kokoro-82M (`speech`)                                                          |

Clients ask for a role, and `ortllama alias` decides which model fills it, so swapping a model changes no client.

## Quick start

```sh
npm install -g @ai-ecoverse/slicc-ortllama onnxruntime-node @ai-ecoverse/kev.js
hf download ai-ecoverse/kev.js --include 'kev-0.8b/*'
hf download mistralai/Ministral-3-3B-Instruct-2512-ONNX --include '*.json' chat_template.jinja 'onnx/decoder_model_merged_q4f16.onnx*' 'onnx/embed_tokens_q4f16.onnx*' 'onnx/vision_encoder_fp16.onnx*'
ortllama serve
```

Chat:

```sh
curl -s localhost:11435/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "chat",
  "messages": [{ "role": "user", "content": "What is the capital of France?" }]
}'
```

A System One decision:

```sh
curl -s localhost:11435/v1/systemone -H 'content-type: application/json' -d '{
  "state": "I was charged twice. Please fix this ASAP.",
  "questions": { "billing": { "type": "noul", "instructions": "Is this ticket about billing?" } }
}'
```

A transcription:

```sh
hf download onnx-community/whisper-tiny --include '*.json' 'onnx/encoder_model.onnx' 'onnx/decoder_model_merged.onnx'
curl -s localhost:11435/v1/audio/transcriptions -F file=@clip.wav -F response_format=verbose_json
```

A model that is not cached answers `404` with the `hf download` command that fetches it; [Roles](#roles) lists the downloads for every default, and [Speech](#speech) the phonemizer Kokoro needs.

### Without onnxruntime-node

When `onnxruntime-node` cannot be imported (not installed, or no binary for the host), ortllama on Node falls back to `onnxruntime-web`'s single-threaded WASM and writes one notice to stderr with the reason. Only `wasm` (also called `cpu`) is available there; other providers in the [order](#execution-providers) are skipped. Models load as in slicc-kernel, with their weights read into memory, so large models take more memory and run slower. `ortllama ps` shows `onnxruntime-web` as the backend.

### As a library

`createRuntime({ backend })` takes the function that loads the ONNX Runtime backend, and `startServer({ runtime })` serves that runtime. `@ai-ecoverse/slicc-ortllama/ort/node` and `@ai-ecoverse/slicc-ortllama/ort/web` export the two loaders, each as `loadBackend({ env })`: `ort/node` loads `onnxruntime-node`, falling back as above; `ort/web` loads `onnxruntime-web` (WebGPU when `navigator.gpu` is there, else WASM), on Node as in the browser.

```js
import { createRuntime } from '@ai-ecoverse/slicc-ortllama';
import { loadBackend } from '@ai-ecoverse/slicc-ortllama/ort/web';

const runtime = createRuntime({ backend: () => loadBackend() });
```

For voice, [`@ai-ecoverse/slicc-ortllama/pi-audio`](#pi-audio) builds [pi-audio](https://github.com/ai-ecoverse/pi-audio) models that point at ortllama.

### In slicc-kernel

`onnxruntime-node` is not needed: the `slicc` export condition picks `onnxruntime-web`. ortllama needs slicc-jsh 0.31.0 or later, which keeps a program alive while WebGPU work is pending and has the `tls` module that `ws`, which serves `/v1/realtime`, loads. Install it with pnpm in the kernel, as [slicc-jsh describes](https://github.com/ai-ecoverse/slicc-jsh#inside-slicc-kernel).

### Security and data

- `ortllama serve` listens on `127.0.0.1` by default. Requests must name a loopback, `*.localhost` or `host.slicc.internal` host, which stops DNS rebinding, and only loopback and `*.localhost` origins pass CORS. `ORTLLAMA_API_KEY` requires a bearer key on every route but the `GET /` liveness answer. See [Configuration](#configuration).
- ortllama reaches no network: images and audio come in the request, and `http(s)` image URLs are refused.
- Every cached file is checked against the hub's ETag before a model loads, so a damaged download is refused rather than run ([Models](#models)).
- Prompts and inputs that exceed a context window are refused, never truncated.
- ortllama sets `ORT_DISABLE_TELEMETRY=1`, so onnxruntime-node sends Microsoft no usage telemetry.

## Related projects

### In ai-ecoverse

- [slicc-kernel](https://github.com/ai-ecoverse/slicc-kernel): the wasm process kernel ortllama runs in, in the browser.
- [slicc-jsh](https://github.com/ai-ecoverse/slicc-jsh): the kernel's `node` that runs ortllama there.
- [slicc-agent](https://github.com/ai-ecoverse/slicc-agent): the agent core that talks to ortllama from its worker.
- [slicc](https://github.com/ai-ecoverse/slicc): SLICC, the browser-native agent ortllama serves models to.
- [pi-audio](https://github.com/ai-ecoverse/pi-audio): voice bindings for pi that `@ai-ecoverse/slicc-ortllama/pi-audio` builds models for.
- [kev.js](https://github.com/ai-ecoverse/kev.js) and [jev-omni.js](https://github.com/ai-ecoverse/jev-omni.js): the decision models behind `/v1/systemone`.
- [models](https://github.com/ai-ecoverse/models): conversion recipes for the ONNX models ai-ecoverse publishes on [Hugging Face](https://huggingface.co/ai-ecoverse), and the [slicc-ortllama gate](https://github.com/ai-ecoverse/models#slicc-ortllama-gate) they pass.
- [cua-s1.js](https://github.com/ai-ecoverse/cua-s1.js): Cua's form-filling and next-action models, compared with Kev and Jev-Omni in [decision-vision-bench](https://github.com/ai-ecoverse/decision-vision-bench).
- [slicc-shared-web](https://github.com/ai-ecoverse/slicc-shared-web): the shared lint, Renovate and CI configuration this repo uses.

### Elsewhere

- [ONNX Runtime](https://github.com/microsoft/onnxruntime): `onnxruntime-web` and `onnxruntime-node`, the runtimes ortllama injects into its engines.
- [Ollama](https://github.com/ollama/ollama) and [llama.cpp](https://github.com/ggml-org/llama.cpp): the servers ortllama's name, port and `timings` take after; ortllama serves only OpenAI-style APIs.
- [pi](https://github.com/earendil-works/pi): pi-ai is the reference client for ortllama's chat completions.
- [transformers.js](https://github.com/huggingface/transformers.js): the export layout the decoder and Whisper engines read, and the preprocessing they match.
- [huggingface.js](https://github.com/huggingface/huggingface.js) and [tokenizers.js](https://github.com/huggingface/tokenizers.js): chat templates and tokenizers.
- [Kev](https://github.com/jaredpalmer/kev): the decision models kev.js runs.
- [Underdog Bark 3.0](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0) by Conway Research, from NVIDIA's [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) and Moondream's [parakeet-ultra](https://huggingface.co/moondream/parakeet-ultra), all CC-BY-4.0: the model the Parakeet TDT engine runs.
- [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere and Cohere Labs, Apache-2.0, in [onnx-community's export](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX): the model the Cohere Transcribe engine runs.
- [Ministral 3](https://huggingface.co/collections/mistralai/ministral-3), [Whisper](https://github.com/openai/whisper), [Silero VAD](https://github.com/snakers4/silero-vad), [Kokoro](https://github.com/hexgrad/kokoro) and [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2): the default models.
- [sentence-transformers](https://github.com/huggingface/sentence-transformers): the reference the embedding fixtures come from.
- [Phonon](https://github.com/gradium-ai/xn-ptts) (Gradium, built on Kyutai's [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)): the `phonon` speech engine's model, and `ptts`, its reference runtime.
- [jSquash](https://github.com/jamsinclair/jSquash): libwebp in WebAssembly for WebP images.

## License

[Apache-2.0](LICENSE)

---

## Reference

Everything below is the contract the code and its reviewers hold to: each rule ortllama follows, by command, route, model and setting. Measurements and the history behind them are in git history; the tests and `fixtures/` are the source of truth for exact values.

## CLI

| Command                                             |                                                                                                                                                              |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ortllama serve [--port N] [--host H] [--detach]`   | start the server (default `127.0.0.1:11435`); `--detach` runs it in the background                                                                           |
| `ortllama ls [--json]`                              | models in the Hugging Face cache that ortllama can run; cached repos and `ORTLLAMA_MODEL_PATH` folders with ONNX files in an unknown layout are noted on stderr |
| `ortllama ps [--json]`                              | models the running server has loaded                                                                                                                         |
| `ortllama alias [role [model]] [--unset role]`      | show or set [role aliases](#roles)                                                                                                                           |
| `ortllama check <model> [--fixtures file] [--json]` | load a model on this device, time a request, and compare it with [reference fixtures](#check): the ones shipped for the model, or `--fixtures file`          |

## APIs

| Route                                   |                                                                                                                                                                                                   |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /v1/models`                        | models and role aliases; System One models list `decisions` in `architecture.output_modalities`, Dexter `actions`, and embedding models `embeddings`, with their sizes in `ortllama.dimensions` |
| `POST /v1/chat/completions`             | [chat completions](#chat-completions) on the decoder engine, on [kev-ministral's base weights](#kev-ministrals-base-weights) and, experimentally, on [GGUF models](#gguf-experimental)            |
| `POST /v1/systemone`                    | TypeSafe's [System One](#system-one) protocol, on kev.js, jev-omni.js and, experimentally, [GGUF decision models](#gguf-experimental)                                                            |
| `POST /v1/embeddings`                   | OpenAI's [embeddings](#embeddings) API, on EmbeddingGemma 2's text model                                                                                                                          |
| `POST /v1/dexter/step`                  | one [Dexter](#dexter) step: where a computer-use model moves the cursor next, and which gesture it plays there                                                                                    |
| `POST /v1/audio/transcriptions`         | OpenAI's [transcription](#transcription) API, on Whisper, Parakeet TDT and Cohere Transcribe 2                                                                                                    |
| `GET /v1/realtime?intent=transcription` | OpenAI's [realtime transcription](#realtime-transcription) over WebSocket                                                                                                                         |
| `POST /v1/audio/speech`                 | OpenAI's [text to speech](#speech), on Kokoro-82M and [Phonon 31m English](#phonon)                                                                                                               |
| `GET /v1/audio/voices[?model=<id>]`     | the [voices](#voices) of the cached speech models, with engine, language and gender                                                                                                               |
| `GET /ortllama/ps`                      | loaded models, their [execution providers](#execution-providers) and size, and the process's memory                                                                                               |

Errors use OpenAI's envelope, `{ "error": { "message", "type", "param", "code" } }`. A model sent to a route it does not answer gets `400` naming the route that does, such as `model onnx-community/embeddinggemma-2-ONNX does not answer chat completions; it answers POST /v1/embeddings`.

### Chat completions

Requests take `messages` (`system`, `developer`, `user`, `assistant` with `tool_calls`, `tool`), `tools`, `tool_choice`, `stream`, `stream_options.include_usage`, `max_completion_tokens` or `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop` and `reasoning_effort`, and ignore `store`.
- **Streaming.** `stream: true` sends `chat.completion.chunk`s with `delta.content`, `delta.reasoning_content` and `delta.tool_calls`. The last chunk has `finish_reason` (`stop`, `length` or `tool_calls`) and llama.cpp-style `timings`, then a usage chunk when asked. The next token is generated only once the previous chunks are written to the socket, or after 250 ms if the client is not reading, so tokens arrive as they are made even on single-threaded WASM. While it waits, the generation gives up the runtime, so more urgent work such as a realtime decode runs first, and another chat request waits. A closed connection stops generation.
- **Prefix cache.** The attention state of recent conversations is kept, so a resent history costs only the new turn. `usage.prompt_tokens_details.cached_tokens` counts the tokens served from it.
- **Context window.** A prompt longer than the context window (the model's, at most 32768 tokens) is refused with `400` and `code: "context_length_exceeded"`, never truncated.
- **Token limit.** A request without `max_tokens` or `max_completion_tokens` stops after `ORTLLAMA_MAX_TOKENS` tokens (8192), always within the context window, with `finish_reason: "length"`.
- **Sampling.** Omitted `temperature`, `top_p` or `top_k` take the model's `generation_config.json` (`do_sample: false` is greedy), else the family's recommendation (Ministral 3 Instruct 0.1; Reasoning 0.7 with `top_p` 0.95). A request value always wins, and `temperature: 0` is greedy. The response and last chunk report what was used in `generation_settings` (`temperature`, `top_p`, `top_k`, `max_tokens`).
- **Reasoning.** The Reasoning model thinks, streamed as `reasoning_content`, when a request has no system message, because its template's default system prompt asks for a `[THINK]` block. A request with its own system message gets no thinking unless it appends the repo's `SYSTEM_PROMPT.txt`. `reasoning_effort: "none"` keeps `[THINK]` out, and renders a request without a system message with a direct-answer instruction instead of that default.

#### Images

User messages may carry OpenAI `image_url` parts, as pi-ai sends for a model with `input: ["text", "image"]`:

```json
{ "type": "image_url", "image_url": { "url": "data:image/png;base64,…", "detail": "auto" } }
```

- **Input.** Only inline `data:` URLs of PNG, JPEG or WebP; `http(s)` URLs answer `400`. At most 8 images a request, each at most 10 MiB and 40 megapixels. A PNG whose data inflates past its declared size is refused before decoding, and its compressed side chunks (such as `iCCP`) are skipped. An image too thin for the encoder (aspect ratio past 1540:1 for Ministral 3, 200:1 for kev.js) answers `400`.
- **Decoding.** The same on both tracks (pure-JS PNG and JPEG, libwebp in WebAssembly), with EXIF orientation applied and transparency dropped as transformers does, and resized as the model's preprocessing asks: for Ministral 3, Pixtral's, to fit 1540 pixels on the longest edge, or 512 with `"detail": "low"`.
- **Vision encoder.** Loads on the first image. ortllama picks the most precise encoder the export has, `fp16`, else `fp32`, else the decoder variant's quantization, because the 4-bit encoders drift far from fp32; among those it prefers one already cached, and the `hf download` hint names the most precise. A per-model hint overrides the choice: `{ "hints": { "mistralai/Ministral-3-3B-Instruct-2512-ONNX": { "vision": "q4f16" } } }`. A hinted encoder that is not cached leaves the model text-only: image requests get `400` with the `hf download` command, and the next request after the download loads a new session.
- **Reporting.** `/v1/models` names the encoder as `ortllama.vision_encoder`, with `vision_encoder_preferred` when a cached fallback stands in, and `generation_settings` reports the same. A model without a cached encoder lists only `text` in `architecture.input_modalities` and answers images with `400`.
- **Caching.** The prefix cache keys image tokens on the image's SHA-256, so a resent image is not encoded again.

#### kev-ministral's base weights

`ai-ecoverse/kev-ministral/kev-ministral-3b:base` is [kev-ministral](#system-one) with its decision LoRA off (`lora_scale = 0`), which leaves the stock Ministral-3-3B-Base, generating through kev.js's `generate`. It shares one kev.js load with `/v1/systemone`'s `ai-ecoverse/kev-ministral/kev-ministral-3b`: to the runtime both IDs are one model, listed once by `ortllama ps`, counted once against `ORTLLAMA_MAX_LOADED`, loaded and unloaded together. `/v1/models` lists the `:base` ID with `text` output. Each ID answers only on its own route; the other route answers `400` naming the ID that does.
- **Prompt.** The base model has no chat template, so messages become a transcript, one `System:`, `User:` or `Assistant:` line each, ending in `Assistant:`. Generation stops when the model starts another such line, at `stop`, at `</s>` or at the token limit. Control token names in client text are escaped.
- **Images.** One per request, as an `image_url` part, decoded as above where the part is and resized as Pixtral does to fit 1540 pixels (`detail` is not applied). A second image answers `400`.
- **Sampling.** `temperature` defaults to 0 (greedy), `top_k` to 40; `seed` works, `top_p` is not applied and reported as 1. Tools, tool calls and `tool` messages answer `400`; `reasoning_effort` is ignored. There is no prefix cache. The context window is 73,728 tokens.
- **Streaming.** kev.js generates in one call, so ortllama gates kev-ministral's ONNX sessions: after each token the next run waits until its chunk is written (at most 250 ms) and gives up the runtime meanwhile. kev.js runs one request at a time, so a System One request for kev-ministral, or a second `:base` request, waits until the generation ends.

Use it when a client already runs kev-ministral for decisions and also needs text or image descriptions: one load then serves both (8.5 GB on host WebGPU against 12.5 GB with the Instruct model beside it, and no model swaps at the default `ORTLLAMA_MAX_LOADED=1`). A client that only chats is better served by `chat`, a smaller download and much faster.

### System One

`POST /v1/systemone` speaks TypeSafe's System One protocol on [kev.js](https://github.com/ai-ecoverse/kev.js). Requests to a kev.js vision bundle (such as `ai-ecoverse/kev.js/kev-0.8b-vision`) or to kev-ministral take an `image` field, a `data:` URL string or `{ "url": … }`, decoded to RGBA for kev.js; text-only bundles answer it with `400`. pi-ai's System One client does not send images yet.

| Model                                                      | Download         |
| ---------------------------------------------------------- | ---------------- |
| `ai-ecoverse/kev.js/kev-0.8b` (default), `kev-0.8b-vision` | 0.84 GB, +0.2 GB |
| `ai-ecoverse/kev.js/kev-4b`, `kev-4b-vision`               | 4.7 GB, +0.7 GB  |
| `ai-ecoverse/kev.js/kev-9b`                                | 8.9 GB           |

Loading a bundle takes about its size in memory. On a host, onnxruntime-node opens the graph by path and reads the weights itself. In the kernel, onnxruntime-web asks for each weight's bytes while it builds the session, and ortllama reads them then, holding at most 1 GiB of weight files. Both need kev.js 1.1 or later; 1.0 reads every weight into memory first.

[kev-ministral](https://huggingface.co/ai-ecoverse/kev-ministral) (`ai-ecoverse/kev-ministral/kev-ministral-3b`, variant `q8f32`, 6.6 GB) is the decision model for browser-agent steps: Ministral-3-3B-Base with a Kev decision LoRA, left unmerged behind the decoder's `lora_scale` input, plus a Kev pointer head and Pixtral's vision encoder. kev.js 1.2 or later runs it through `loadKevMinistral`, and the System One engine finds it by its `manifest.json` (graphs in `onnx/`, no `variants`). It takes an `image` like the kev.js vision bundles, with Pixtral's resize. Fetch it with `hf download ai-ecoverse/kev-ministral --include 'kev-ministral-3b/*'`. `decisions` stays on Kev-0.8B: kev-ministral is eight times its size and slower to load and answer, and Kev-4B is the better general model at a smaller size. The same weights serve chat as [`:base`](#kev-ministrals-base-weights).

[Jev-Omni](https://github.com/ai-ecoverse/jev-omni.js) (`ai-ecoverse/jev-omni.js/jev-omni`, Gemma 4 12B with a 256-way decision head, 13.6 GB) answers the same requests through jev-omni.js 0.2 or later (`@ai-ecoverse/jev-omni.js` installed; 0.1 reads every weight into memory first). Each question is one forward pass over the state, its instructions and its options: a choice's criteria, `no` and `yes` for a noul, a score's levels. Answers, confidences and `usage` follow Kev's rules. It takes 2 to 256 options per question, so a choice with one criterion answers `400`. An `image` is embedded once per request. On WebGPU, onnxruntime-web limits a prompt to about 8,000 tokens; a longer one answers `422` with code `context_length_exceeded`.

### Embeddings

`POST /v1/embeddings` is OpenAI's embeddings API, on the text model of Google's [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) in [onnx-community's export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX). It takes `model`, `input`, `dimensions`, `encoding_format` and `user` (ignored), and answers `{ "object": "list", "data": [{ "object": "embedding", "index", "embedding" }], "model", "usage": { "prompt_tokens", "total_tokens" } }`.

```sh
hf download onnx-community/embeddinggemma-2-ONNX --include '*.json' 'onnx/model_quantized.onnx*'
curl -s localhost:11435/v1/embeddings -H 'content-type: application/json' -d '{
  "input": ["Which planet is known as the Red Planet?"], "task": "search result", "dimensions": 256
}'
```

- **Input.** `model` defaults to the `embed` role. `input` is a string or an array of up to 2048 non-empty strings. Token IDs answer `400`: IDs belong to the tokenizer that made them, and the tiktoken IDs OpenAI clients send would embed as noise.
- **Context.** An input may have 8,192 tokens, counting its prefix and the `<bos>` and `<eos>` the tokenizer adds; a longer one answers `400` with `code: "context_length_exceeded"` and its index, never truncated. A request takes at most 300,000 tokens.
- **Dimensions.** 768 (the default), 512, 256 or 128, the Matryoshka sizes EmbeddingGemma 2 was trained for. ortllama keeps the leading dimensions and L2-normalizes them again, so the dot product stays the cosine; other values answer `400`. Embed queries and documents at the same size.
- **Encoding.** `encoding_format` is `float` (the default) or `base64`, the float32 little-endian bytes, as with OpenAI.
- **Batching.** Inputs are sorted by length and run in batches of at most 32 inputs and 2,048 padded tokens, below the size at which WebGPU kernels exceed a dispatch limit. A longer input runs alone. Between batches the request gives up the runtime, and a closed connection stops it.

EmbeddingGemma 2 is trained with a task prefix. Input that already starts with one, `task: … | query: ` or `title: … | text: `, is embedded as sent. For other input, three ortllama fields build the prefix:

| Field        | Values                                                                                                                          | Prefix                                                                                                                                                                       |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `task`       | `search result`, `question answering`, `fact checking`, `code retrieval`, `classification`, `clustering`, `sentence similarity` | `task: {task} \| query: {text}`; `search result` when only `input_type` is set                                                                                               |
| `input_type` | `query` (the default when `task` is set), `document`                                                                            | a document of the four retrieval tasks, or of none, becomes `title: {title} \| text: {text}`; `classification`, `clustering` and `sentence similarity` prefix every input with their task |
| `title`      | a non-empty string, or an array with a string or `null` for each input                                                          | the document's title, or its file name for code; `none` without one. Only with `input_type: "document"`                                                                     |

Without these fields text is embedded unchanged, which works but loses some precision. Other values answer `400`. `task: "search result"` with `input_type` `query` and `document` gives sentence-transformers' `Retrieval-query` and `Retrieval-document` prompts, and `code retrieval` its `CodeRetrieval`.

`/v1/models` lists the model with `embeddings` in `architecture.output_modalities`, a `context_length` of 8192 and `ortllama.dimensions`. Only the text graph, `onnx/model{suffix}.onnx` with its `.onnx_data`, is fetched and loaded; the export's vision and audio encoders are not. Variants are its quantizations; the default is `q8` when cached, else the first cached of `q4`, `fp16`, `q4f16` and `fp32`. `q8` is the default rather than Google's browser recommendation `q4` because it is as fast on WebGPU and keeps its vectors within a cosine of 0.9999 of PyTorch's. A hint picks another, such as `{ "hints": { "onnx-community/embeddinggemma-2-ONNX": { "variant": "q4" } } }`. Vectors from different variants differ slightly, so build and query an index with one variant.

onnxruntime-web's WASM backend (slicc-kernel without WebGPU, and Node [without onnxruntime-node](#without-onnxruntime-node)) has no kernel for the quantized token embedding (`GatherBlockQuantized`) that `q8`, `q4` and `q4f16` start with, so these answer `422` with code `model_unsupported` there, naming `fp16` and `fp32` when they are cached. Those two run.

### Dexter

`POST /v1/dexter/step` runs one step of [Dexter-1 0.8B](https://huggingface.co/ai-ecoverse/Dexter-1-0.8B-ONNX), Steelman Labs' vision-language-action model, which drives a mouse cursor from one short instruction. It keeps no state: the client keeps the history, sends it with every step, and plays the answer. Dexter clicks what it sees, so point it only at screens you are willing to have clicked, such as a sandboxed page, a virtual desktop or a VM.

```json
{
  "model": "computer-use",
  "task": "Click the blue Submit button",
  "frames": ["data:image/png;base64,…", "data:image/png;base64,…"],
  "states": [[0.5, 0.3, 0, 0, 0], …],
  "times": [0, 0.033, …]
}
```

- **Request.** `model` defaults to the `computer-use` role. `frames` are two captures of the same size, the one at least 200 ms older first, each at least 224 pixels on each side, as PNG, JPEG or WebP `data:` URLs or as raw `{ "rgba": "<base64>", "width": 1280, "height": 800 }`, which skips decoding. Prefer lossless captures: JPEG moves the pixels the model reads. `states` are the last 60 cursor states at 30 Hz, oldest first, as `[x, y, left, right, scroll]` with `x` and `y` in `0`–`1` of the capture, and `times` their timestamps in seconds. A body may be up to 64 MiB.
- **Response.** `pointer` is the target in `0`–`1` and `pixel` in capture pixels; `gesture` is one of `move`, `hold`, `click`, `double_click`, `right_click`, `scroll_up` and `scroll_down` (right click and scrolls are masked while the left button is held); `status` holds the probabilities of `in_progress`, `complete` and `impossible`, and `verdict` is `complete` or `impossible` once one passes 0.9, else `null`. `rows` are the four cursor states, 33 ms apart, that play the gesture, in the format of `states`. `logits` has the raw head outputs, `usage.input_tokens` the sequence length, and `runner` what ran the step.
- **Runners.** On WebGPU, `q8` runs on the export's standalone WebGPU client (`onnx/webgpu.json` with the `.onnx_data` files), which needs `shader-f16`, 32-thread subgroups and ten storage buffers per shader stage; on Node it needs the `webgpu` package (Dawn). Everywhere else, and when that client cannot start, the step runs the vision and step graphs on ONNX Runtime, and the response names the reason as `webgpu_fallback`. A hint picks one: `{ "hints": { "ai-ecoverse/Dexter-1-0.8B-ONNX": { "runner": "onnxruntime" } } }` (`auto`, `webgpu` or `onnxruntime`). Text embedding rows are read from `onnx/embed_tokens_fp16.bin` as a step needs them, so the 0.5 GB table never loads whole.

Fetch it with `hf download ai-ecoverse/Dexter-1-0.8B-ONNX --include dexter.json 'processor/*' 'onnx/vision_fp16.onnx*' 'onnx/step_q8.onnx*' onnx/embed_tokens_fp16.bin onnx/webgpu.json`.

### Transcription

`POST /v1/audio/transcriptions` takes a multipart `file`, `model`, `language`, `prompt` and `response_format` (`json`, `verbose_json`, `text`, `srt`, `vtt`), and answers `{ text, language, duration, segments, usage: { type: "duration", seconds } }`.
- **Formats.** WAV, mp3 (MPEG-1, 2 and 2.5 Layer III, also free format), FLAC, M4A or MP4 (also fragmented) with AAC, ADTS `.aac`, Ogg Opus or Vorbis, WebM Opus, or 16-bit `audio/pcm` (`;rate=N`, default 24 kHz). The format comes from the file's first bytes, else its content type or file name, after skipping a leading ID3 tag. Decoding is the same on both tracks: Opus on libopus in WebAssembly; mp3, FLAC and Vorbis in JavaScript; AAC through WebCodecs or an optional peer, as [AAC](#aac) explains. MP4 edit lists and iTunes gapless data trim the encoder delay, and Vorbis ends at the last granule position. The first audio track of an MP4 is used, and everything is mixed down to mono.
- **Refused with `400`.** Audio over 30 minutes, or more samples than 30 minutes at 48 kHz; FLAC above 192 kHz; a stream that changes its sample rate; other MP4 codecs (ALAC, Opus, mp3); AAC with no codec or that the codec refuses; ADTS frames with several raw data blocks; Vorbis floor 0; MPEG Layer I and II; other formats.
- **Long audio.** Whisper decodes audio over 30 seconds in windows that follow its timestamps and detects the language when the request names none. [Parakeet TDT](#engines) cuts at the quietest 20 ms of each window's last 10 seconds and transcribes English only. [Cohere Transcribe 2](#engines) takes up to 35 seconds in one pass and cuts longer audio at the quietest 0.1 s of each 35-second window's last 5 seconds; it transcribes 14 languages and reports the language only when the request names it.

#### AAC

AAC input and `aac` output use the first of these that can do it. Which ones exist is settled once per process; WebCodecs is still asked about each stream's configuration, and a stream it refuses goes to the peer.
1. **WebCodecs**, `AudioDecoder` and `AudioEncoder` with `mp4a.40.2`, when `isConfigSupported` says yes: slicc-kernel in Chrome. Chrome and Chrome for Testing decode AAC-LC and HE-AAC everywhere; Chromium builds without Google's codecs don't. Chrome encodes AAC only on macOS, Windows and Android, at 44.1 or 48 kHz (on Windows also only at 96 to 192 kbit/s), so 24 kHz speech is resampled to 48 kHz first. Chrome on Linux has no AAC encoder.
2. **An optional peer**, found like the [model libraries](#model-libraries): next to ortllama, in pnpm's global directory (`pnpm add -g` in slicc-kernel) or in `ORTLLAMA_MODULE_PATH`.

| Peer                                                                                                                                           | Does     | Get it                                                              | Licence                                                                                                        |                                                                        |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| [`@audio/decode-aac`](https://github.com/audiojs/decode/tree/master/packages/decode-aac)                                                       | decoding | `npm install @audio/decode-aac` (0.4 MB)                            | GPL-2.0, for the FAAD2 decoder it runs in WebAssembly                                                          | the only decoding peer; host Node and jsh                              |
| [`@audio/encode-aac`](https://github.com/audiojs/encode/tree/main/packages/encode-aac)                                                         | encoding | `npm install @audio/encode-aac` (0.5 MB)                            | MIT, and the Fraunhofer FDK AAC licence for the encoder it runs in WebAssembly, which grants no patent licence | tried first; host Node and jsh                                         |
| [`mediabunny`](https://github.com/Vanilagy/mediabunny) with [`@mediabunny/aac-encoder`](https://www.npmjs.com/package/@mediabunny/aac-encoder) | encoding | `npm install mediabunny @mediabunny/aac-encoder` (11 MB and 4.6 MB) | MPL-2.0; the encoder is FFmpeg's, in WebAssembly                                                               | tried second; host Node only, since the encoder does not load under jsh |
3. **Neither**: AAC, M4A and MP4 input and `aac` output answer `400` with a message that names these packages. WAV, mp3, FLAC, Ogg and WebM need none of them.

The decoders' own delays are taken out, so MP4 edit lists and gapless data trim the same way on each. mediabunny has no AAC decoder of its own (it decodes through WebCodecs), and [slicc-media](https://github.com/ai-ecoverse/slicc-media) has commands but no library API, so ortllama calls WebCodecs directly.

### Realtime transcription

`GET /v1/realtime?intent=transcription` is OpenAI's realtime transcription over WebSocket (subprotocol `realtime`).

| Direction | Events                                                                                                                                                                                                                                                                                              |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| in        | `session.update`, `input_audio_buffer.append`, `input_audio_buffer.commit`, `input_audio_buffer.clear`                                                                                                                                                                                              |
| out       | `session.created`, `session.updated`, `input_audio_buffer.speech_started`, `input_audio_buffer.speech_stopped`, `input_audio_buffer.committed`, `input_audio_buffer.cleared`, `conversation.item.input_audio_transcription.delta`, `conversation.item.input_audio_transcription.completed`, `error` |

Audio is `audio/pcm` at 8–48 kHz (24 kHz by default). Turns are detected by `server_vad` on Silero VAD, or committed manually with `turn_detection: null`.
- **Decoding.** A session re-decodes the growing turn about every 500 ms of audio and sends the words two decodes agree on as deltas, then the full transcript when the turn ends: after `silence_duration_ms` of silence (500 ms by default), when no audio has arrived for that long, on `commit`, after 30 seconds of speech, or when the socket closes. `clear` drops transcripts still being decoded.
- **Limits.** `threshold` is kept between 0.2 and 0.95, `prefix_padding_ms` between 0 and 2000 and `silence_duration_ms` between 100 and 10000. A socket that sends nothing for 60 seconds is closed.
- **Security.** The WebSocket takes the API key as `Authorization: Bearer` or as the `openai-insecure-api-key.<key>` subprotocol browsers use, and answers only loopback, `*.localhost` and `ORTLLAMA_ORIGINS` origins.
- **Models.** `realtime-transcribe` is Whisper; a session's `transcription.model` may name any transcription model, such as a Parakeet TDT or Cohere Transcribe 2 export. A language or prompt the model cannot take is refused at `session.update` with an `error` whose `param` is `session.audio.input.transcription.language` or `.prompt`, and the session keeps its settings.
- **Memory.** The transcription model and the one Silero VAD session all sockets share stay loaded while a session is open, so open sessions can push the loaded models past `ORTLLAMA_MAX_LOADED`.

### Speech

`POST /v1/audio/speech` takes `{ model, input, voice, response_format, speed, instructions }`, on [Kokoro-82M](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) and on [Phonon 31m English](#phonon).
- `model` defaults to the `speech` role, `voice` to `af_heart`, and `instructions` is accepted and ignored.
- `response_format` is `wav` (the default), `pcm` (24 kHz mono 16-bit little-endian), `mp3` (`audio/mpeg`, 64 kbit/s), `opus` (Ogg Opus, `audio/opus`, 32 kbit/s), `flac` (`audio/flac`) or `aac` (ADTS, `audio/aac`, AAC-LC, mono, 64 kbit/s, 96 kbit/s on Windows' WebCodecs encoder, from the codec [AAC](#aac) describes; `400` without one). ADTS has no gapless data, so a decoder starts with the encoder's delay. mp3 is encoded in JavaScript as MPEG-1, 2 or 2.5 Layer III, mono, at the nearest mp3 sample rate, constant bitrate and long blocks only, with no psychoacoustic model and no gapless header, so a decoder adds about 44 ms of silence at the start.
- `input` takes up to 4096 characters. It is split into sentences, long ones at clause marks or spaces (Phonon cuts it itself, [as ptts does](#phonon)), and each piece's audio is sent as soon as it is ready. A piece is synthesized only once the one before it is written to the socket, or after 250 ms if the client is not reading, so on single-threaded WASM the first sentence still arrives while the rest is synthesized.

```sh
hf download onnx-community/Kokoro-82M-v1.0-ONNX --include config.json tokenizer.json onnx/model.onnx 'voices/*'
hf download hexgrad/misaki --repo-type dataset --include 'us_*.json' 'gb_*.json'
npm install phonemize
curl -s localhost:11435/v1/audio/speech -H 'content-type: application/json' \
  -d '{ "input": "Hello from the kernel.", "voice": "bf_emma" }' > hello.wav
```

Kokoro's voices are American (`af_*`, `am_*`) and British English (`bf_*`, `bm_*`), Spanish (`e`), French (`f`), Hindi (`h`), Italian (`i`) and Brazilian Portuguese (`p`); Japanese and Chinese are left out, since they have no phonemizer here. Variants are the repo's cached quantizations (`fp32`, `fp16`, `q8`, `q8f16`, `q4`, `q4f16`, `uint8`, `uint8f16`). `fp32` is the default when cached, else the first other one in that order, with `fp16` last: `fp32` is the fastest on CPU, and `fp16` comes out garbled on WebGPU.

#### Voices

`GET /v1/audio/voices` lists the voices the cached speech models can speak, as `{ "object": "list", "data": [{ "id", "model", "engine", "language", "gender" }] }`, from the cache alone: nothing is loaded. It takes the same API key, Host and CORS checks as the other routes.
- **Kokoro.** The cached `voices/*.bin` the speech route accepts, so no Japanese or Chinese. The prefix gives the language (`a` en-US, `b` en-GB, `e` es-ES, `f` fr-FR, `h` hi-IN, `i` it-IT, `p` pt-BR) and the second letter the gender (`f` female, `m` male).
- **Phonon.** The voices `config.json`'s `onnx` section lists that have a `voices/<name>.bin`. The language is the voice's locale (`en-US`, `en-GB`), or the export's first language (`en`) for the character voices, and the gender is the export's. A voice without a locale or gender takes them from [gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices)' `voices.jsonl` when that is cached, else `null`.
- **Models.** Without `model`, every cached speech model is listed once under its ID, plus any role alias that points at a speech model the list lacks (such as a pinned revision), under the alias. With `?model=`, that model is listed under the name asked for, and a model that is not cached, incomplete or not a speech model answers `404` or `400` as `POST /v1/audio/speech` does.

```sh
curl -s 'localhost:11435/v1/audio/voices?model=speech'
```

#### Phonemizers

Kokoro needs a phonemizer, and ortllama ships none. npm phonemizers are imported at runtime wherever ortllama finds [model libraries](#model-libraries), the misaki lexicon comes from the Hugging Face cache, and speech answers `501` with `code: "engine_unavailable"`, naming what to install, until one is there.

**The recommended setup is misaki plus `phonemize`:** no GPL code, and the best of the combinations in listening tests, though English only. Add `espeak-ng` for the Spanish, French, Hindi, Italian and Portuguese voices.

| Phonemizer                                                | Get it                                                               | Languages        | Licence                                                       |                                                                                                                                                                                                       |
| --------------------------------------------------------- | -------------------------------------------------------------------- | ---------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`misaki`](https://github.com/hexgrad/misaki)             | `hf download hexgrad/misaki --repo-type dataset` (6–7 MB per accent) | English          | Apache-2.0                                                    | the lexicons of the G2P Kokoro was trained with; unknown words and verbs read unlike their noun (`lives`, `record`, `tear`) go with their sentence to the next English phonemizer, and without one, numbers, ordinals and symbols are read out and unknown words spelled |
| [`phonemize`](https://github.com/hans00/phonemize)        | `npm install phonemize` (3 MB)                                       | English          | MIT                                                           | pure JavaScript rules and lexicon; British vowels are mapped onto American output, so words like `bath` keep the short vowel                                                                         |
| [`espeak-ng`](https://github.com/ianmarmour/espeak-ng.js) | `npm install espeak-ng` (18 MB)                                      | all of the above | GPL-3.0-or-later                                              | optional; the only one for Spanish, French, Hindi, Italian and Portuguese                                                                                                                             |
| [`phonemizer`](https://github.com/xenova/phonemizer.js)   | `npm install phonemizer` (2.6 MB)                                    | English          | labelled Apache-2.0, but bundles espeak-ng (GPL-3.0-or-later) | the same phonemes as `espeak-ng`                                                                                                                                                                      |

Phonemizers are tried in the table's order, and the first that knows a voice's language speaks it, so English stays with misaki and `phonemize` even when `espeak-ng` is installed. `ORTLLAMA_PHONEMIZERS` (such as `phonemize,espeak-ng`) changes the order or leaves some out. A phonemizer that fails while speaking is skipped for a minute. Other heteronyms, such as past-tense `read` or `bass`, take the lexicon's usual reading.

#### Phonon

[Phonon 31m English](https://huggingface.co/gradium/phonon-31m-en) (Gradium, Apache-2.0, built on Kyutai's Pocket TTS and the Mimi codec) speaks through the `phonon` engine without a phonemizer. A flow-matching transformer turns tokens into one Mimi latent every 80 ms, and the Mimi decoder turns those into 24 kHz audio. The engine reads an ONNX export laid out as:
- `config.json`, the checkpoint's own, with an `onnx` section that lists the voices and the decoder's state,
- `tokenizer.json`,
- `onnx/text_conditioner.onnx`, `onnx/flow_lm_main.onnx` (KV cache in and out), `onnx/flow_lm_flow.onnx` and `onnx/mimi_decoder.onnx` (streaming state in and out), with `_quantized`, `_q4` and `_fp16` variants,
- `voices/<name>.bin`, voice prompts already projected for the flow LM.

The [models](https://github.com/ai-ecoverse/models) recipe `phonon-31m-en` publishes it as [ai-ecoverse/phonon-31m-en-ONNX](https://huggingface.co/ai-ecoverse/phonon-31m-en-ONNX). Since revision `1305012`, its `flow_lm_flow` and `text_conditioner` take a `duration_delta` input (float32, shape `[1]`, default 0 in `config.json`'s `onnx.inputs`), which the engine feeds to both graphs whenever they declare it, 0 at speed 1.
- **Text.** ortllama normalizes English in JavaScript (`src/phonon/`) as Gradium's `ptts --lang en` does, with the same token IDs on its test inputs. Numbers stay digits unless they have scale words: `$45.99` reads "45 dollars and 99 cents", `1,234` "1 thousand 234", and `https://docs.example.org` is spelled out piece by piece.
- **Voices.** The 37 English voices of [gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices), in lowercase with dashes: `easton` (the default), `freya`, `zoey`, `elodie-rose`, `captain-silas-blackwater` and so on. Any capitalization works.
- **Sampling.** Temperature 0.3, as in ptts. The noise comes from a seeded generator, so a request always sounds the same, but it is not ptts's ChaCha12 stream, so a seed does not give ptts's audio.
- **Chunks.** Phonon cuts the whole input as ptts does, at sentence ends, into chunks of up to 50 tokens. Each chunk starts again from the voice prompt; one noise stream runs through the request.
- **Streaming.** The Mimi decoder turns the first latent into audio alone, then groups of 2, 4, 8 and 16. `wav` and `pcm` send each group as it is decoded; `mp3`, `opus`, `flac` and `aac` send whatever whole frames of their own it completes. The next frame is generated once the last group has been written.
- **Speed.** `speed` sets `duration_delta` to −2 ln(`speed`), held between −0.6 and 0.5 (negative is faster), as ptts's `--condition duration_delta`. The conditioner reaches only about 0.85× to 1.25× the normal rate, and past −0.6 it speaks slower again, hence the hold. An export without the input (revisions before `1305012`) answers `400` for any `speed` but 1; values outside 0.25 to 4 always do.
- **Variants.** `fp32` is the default. `q8` is 8-bit `MatMulNBits` on the flow LM only, as ptts quantizes it, with the Mimi decoder in fp32. `fp16` is the whole graph in half precision. `q4` sounds noticeably worse and is there for comparison.

Phonon loads on the CPU on the host and on WASM in the kernel: each 80 ms frame takes three small graph runs, so per-run overhead decides the speed, and WebGPU pays the most of it. Set `ORTLLAMA_EP` to use WebGPU anyway.

### pi-audio

`@ai-ecoverse/slicc-ortllama/pi-audio` builds [pi-audio](https://github.com/ai-ecoverse/pi-audio#models-and-adapters) voice models for ortllama on pi-audio's OpenAI APIs, without loading the server or pi-audio:

| Function                                      | Returns                                                  | For            |
| --------------------------------------------- | -------------------------------------------------------- | -------------- |
| `transcriptionModel({ baseUrl, id })`         | an `openai-transcriptions` model                         | `transcribe()` |
| `realtimeTranscriptionModel({ baseUrl, id })` | an `openai-realtime-transcription` model with server VAD | `listen()`     |
| `speechModel({ baseUrl, id, voices })`        | an `openai-speech` model                                 | `speak()`      |
| `voiceModels(baseUrl)`                        | all three                                                |                |

`baseUrl` defaults to `http://127.0.0.1:11435/v1`.

```js
import { speak } from '@ai-ecoverse/pi-audio';
import { registerOpenAI } from '@ai-ecoverse/pi-audio/openai';
import { speechModel } from '@ai-ecoverse/slicc-ortllama/pi-audio';

registerOpenAI();
const model = speechModel();
for await (const event of speak(
  model,
  { text: 'Hello.', voice: 'af_heart' },
  { apiKey: 'ortllama' }
))
  if (event.type === 'audio') play(event.chunk);
```

## Models

ortllama downloads nothing. It reads the Hugging Face cache that [`hf download`](https://huggingface.co/docs/huggingface_hub/guides/cli) fills (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), through its `refs/` and `snapshots/`. A model ID is a Hub ID, `org/repo[/subfolder][@revision][:variant]`, such as `ai-ecoverse/kev.js/kev-0.8b:q8f32`.
- **Not cached.** A model that isn't cached, or a variant with missing files, answers `404` with the `hf download` command that fetches it. Missing files include the external data that a decoder's, Whisper's, Parakeet's, Cohere Transcribe's or embedding model's `.onnx` graphs name, read from the graphs themselves (up to 16 MB each), so an interrupted download is caught before the model loads, and the command fetches them even when they are not named after their graph. A variant that isn't cached at all answers `404` with the variants that are.
- **Not runnable.** A cached repo with no ONNX model ortllama can run, such as an MLX or PyTorch checkpoint, answers `404` with no download command. When such a repo, subfolder or `ORTLLAMA_MODEL_PATH` folder has `.onnx` files at its top, in `onnx/`, or in a subfolder that is not itself a model ortllama runs (or that subfolder's `onnx/`), such as an unknown quantization suffix (`onnx/decoder_model_merged_int4.onnx`) or a lone `model.onnx`, the `404` names up to three of them and points at the layouts under [Engines](#engines). `ortllama ls` notes such repos and folders on stderr, but not the subfolders of one ortllama runs.
- **Shared blob store.** huggingface_hub 2.x (hf-xet) keeps large files in `<cache>/blobs/<2 hex>/<64 hex>` and links the repo's `blobs/<etag>` there. ortllama reads a snapshot's files only from the snapshot, its repo's `blobs/` and that store, following symlinks; a link anywhere else, or to a store file not named like that, counts as missing. Because onnxruntime-node refuses external data outside its graph's real folder, on a host ortllama hard links the checked files into a fresh folder under `TMPDIR`, graph and data side by side, opens the session there and removes the folder once the session exists, so weights are read from disk at the usual memory cost. kev.js and jev-omni.js models get paths into such a folder too. Hard links need the temp folder on the cache's volume; where linking fails, ortllama reads the data into memory and hands it to the session, at about three times the weights in extra memory.
- **Integrity.** Before a model loads, every cached file, including the external data its graphs name and a cached fallback vision encoder, is checked against the hub's ETag, which `hf download` names its blob after: the SHA-256 for LFS files and the git blob SHA-1 for the others, since a stalled download can leave a damaged blob under its final name. A mismatch is refused with `500`, code `model_corrupt`, the file's name, both hashes and the `hf download --force-download` command. Each blob is checked once per process while its size and modification time stay the same: streamed through `node:crypto` on a host, read once and hashed with WebCrypto in the kernel. `ORTLLAMA_MODEL_PATH` folders have no ETags and are not checked.

### Roles

Clients can ask for a role instead of a model. `ortllama alias decisions <model>` changes what a role means, so swapping a model changes no client.

| Role                                | Default                                                                                                                                                                                         |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chat`                              | [`mistralai/Ministral-3-3B-Instruct-2512-ONNX:q4f16`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX)                                                                       |
| `chat-reasoning`                    | [`ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX:q4f16`](https://huggingface.co/ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX), Mistral's Reasoning checkpoint in the Instruct export's layout |
| `decisions`                         | [`ai-ecoverse/kev.js/kev-0.8b:q8f32`](https://huggingface.co/ai-ecoverse/kev.js)                                                                                                                |
| `transcribe`, `realtime-transcribe` | [`onnx-community/whisper-tiny`](https://huggingface.co/onnx-community/whisper-tiny)                                                                                                             |
| `vad`                               | [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)                                                                                                                 |
| `speech`                            | [`onnx-community/Kokoro-82M-v1.0-ONNX`](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)                                                                                             |
| `embed`                             | [`onnx-community/embeddinggemma-2-ONNX`](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX), `q8` when it is cached                                                                   |
| `computer-use`                      | [`ai-ecoverse/Dexter-1-0.8B-ONNX:q8`](https://huggingface.co/ai-ecoverse/Dexter-1-0.8B-ONNX), for [Dexter steps](#dexter)                                                                       |

The defaults that the [quick start](#quick-start) and [speech](#speech) examples do not fetch:

```sh
hf download ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX --include '*.json' chat_template.jinja 'onnx/*_q4f16.onnx*' 'onnx/vision_encoder_fp16.onnx*'
hf download onnx-community/silero-vad --include onnx/model.onnx
hf download onnx-community/embeddinggemma-2-ONNX --include '*.json' 'onnx/model_quantized.onnx*'
hf download ai-ecoverse/Dexter-1-0.8B-ONNX --include dexter.json 'processor/*' 'onnx/vision_fp16.onnx*' 'onnx/step_q8.onnx*' onnx/embed_tokens_fp16.bin onnx/webgpu.json
```

### Engines

Engines are picked by the files a model has, not by its name. A model is listed only with the variants whose ONNX graphs are cached (both graphs for Whisper, Parakeet TDT and Cohere Transcribe 2), and a `variant` hint in `config.json` that names another one falls back to the engine's default, so MLX, PyTorch and safetensors checkpoints that share a config with an ONNX export, such as `mlx-community/whisper-large-v3-turbo`, stay out of `ortllama ls` and `/v1/models`. Each engine in `src/engines/` gets ONNX Runtime from the caller and provides `detect`, `missing`, `include`, `load`, `checkOverrides` and `check`.
- **Decoder.** Runs the transformers.js layout (`onnx/decoder_model_merged*.onnx` with `embed_tokens*.onnx`, or `onnx/model*.onnx`; variants are its quantizations, such as `q4f16`) and the onnxruntime-genai layout (`genai_config.json`, one variant per folder), with the model's own chat template and, when the export has one, its `vision_encoder*.onnx`. A small profile per family, chosen from the template, parses tool calls and reasoning; Mistral's `[TOOL_CALLS]name[ARGS]{…}` and `[THINK]…[/THINK]` are built in, and control-token names in client text are escaped so they cannot inject one. `position_ids` go only to graphs that ask for them, and the KV cache is sized from `config.json`. Ministral 3 models known to work, all with image input, at `q4f16` with the `fp16` vision encoder:

| Model                                                               | Download |
| ------------------------------------------------------------------- | -------- |
| `mistralai/Ministral-3-3B-Instruct-2512-ONNX` (`chat`)              | 3.3 GB   |
| `ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX` (`chat-reasoning`) | 3.3 GB   |
| `ai-ecoverse/Ministral-3-8B-Instruct-2512-ONNX`                     | 6.5 GB   |
| `ai-ecoverse/Ministral-3-8B-Reasoning-2512-ONNX`                    | 6.5 GB   |
| `ai-ecoverse/Ministral-3-14B-Instruct-2512-ONNX`                    | 9.5 GB   |
| `ai-ecoverse/Ministral-3-14B-Reasoning-2512-ONNX`                   | 9.5 GB   |

The 8B and 14B exports come from the [models](https://github.com/ai-ecoverse/models) recipes. Fetch one with `hf download ai-ecoverse/Ministral-3-8B-Instruct-2512-ONNX --include '*.json' chat_template.jinja 'onnx/decoder_model_merged_q4f16.onnx*' 'onnx/embed_tokens_fp16.onnx*' 'onnx/vision_encoder_fp16.onnx*'` and make it a role's model with `ortllama alias chat ai-ecoverse/Ministral-3-8B-Instruct-2512-ONNX`. All of them load in slicc-kernel. Mistral's 3B Instruct graphs never apply Ministral 3's query scaling from position 16,384, so past 16k tokens they drift from PyTorch; ai-ecoverse's 3B Reasoning export scales queries as transformers does since revision `c592447`, like the 8B and 14B.
- **Whisper.** Runs the transformers.js exports (`config.json` with `model_type: "whisper"`, `onnx/encoder_model*.onnx` and `onnx/decoder_model_merged*.onnx`, external `.onnx_data` included). Variants follow the file suffixes, `fp32`, `fp16`, `q8` (`_quantized`), `int8`, `uint8`, `q4`, `q4f16`, `bnb4`; the default is the first complete one in that order. Mel bins, special tokens, languages and the timestamp grid come from the model's configs and tokenizer, so large-v3 models (128 mel bins, the `yue` token) work too. Known to work: `onnx-community/whisper-tiny` (the default, 151 MB, the smallest and fastest on the host CPU), `onnx-community/whisper-base` (291 MB) and `onnx-community/whisper-large-v3-turbo:q4` (759 MB, almost no mistakes, in French and Spanish too, but best on WebGPU; fetch it with `hf download onnx-community/whisper-large-v3-turbo --include '*.json' onnx/encoder_model_q4.onnx onnx/decoder_model_merged_q4.onnx`).
- **Parakeet TDT.** Runs NVIDIA Parakeet TDT exports split into an encoder and one greedy decoding step (`config.json` with `model_type: "parakeet_tdt"`, and a variant wherever both `onnx/encoder_model{suffix}.onnx` and `onnx/decoder_joint_model{suffix}.onnx` exist, with Whisper's suffixes). The default is `q8` when complete, else the first complete one in Whisper's order. The log-mel features are computed in JavaScript as transformers' `ParakeetFeatureExtractor` does, with the leading silence `preprocessor_config.json` asks for. Decoding is transformers' greedy TDT loop: each step predicts a token and how many 80 ms encoder frames to skip, so a token's times come from the frames it was emitted on, and segments end at a `.`, `?` or `!` or a pause of 0.5 s. The language is always English: another answers `400`, and `prompt` is ignored. The decoding step runs on `cpu` (`wasm` in the browser) whatever the encoder's provider. Audio over 30 seconds is cut at its quietest 20 ms in the window's last 10 seconds.

[Underdog Bark 3.0](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0), Conway Research's English fine-tune of NVIDIA's [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) and Moondream's [parakeet-ultra](https://huggingface.co/moondream/parakeet-ultra), exported by the models recipe `underdog-bark-3.0` as `ai-ecoverse/Underdog-Bark-3.0-ONNX`, is the model known to work. It is licensed CC-BY-4.0, credited to Conway Research (Underdog Bark 3.0), NVIDIA (parakeet-tdt-0.6b-v3) and Moondream (parakeet-ultra), and its `NOTICE` comes with every variant: `hf download ai-ecoverse/Underdog-Bark-3.0-ONNX --include '*.json' NOTICE 'onnx/encoder_model_quantized.onnx*' 'onnx/decoder_joint_model_quantized.onnx'`. Variants are `q8` (the default, 912 MB, quantized to 7 bits per channel since revision `31f3aba` because full-range int8 broke on x86 CPUs without VNNI), `q4f16` (524 MB), `fp16` (1,291 MB) and `fp32` (2,509 MB, which does not load in the kernel). `q8` is fastest on the CPU, so it stays there on Node unless `ORTLLAMA_EP` says otherwise; on WebGPU its integer operators run in WebAssembly, so in the kernel pick `q4f16` with a hint such as `{ "hints": { "ai-ecoverse/Underdog-Bark-3.0-ONNX": { "variant": "q4f16" } } }`. `ortllama alias transcribe ai-ecoverse/Underdog-Bark-3.0-ONNX` makes it the transcription role's model.
- **Cohere Transcribe 2.** Runs onnx-community's exports of Cohere Labs' [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (`CohereAsrV2ForConditionalGeneration`, Apache-2.0): `config.json` with `model_type: "cohere_asr_v2"`, `processor_config.json`, the word timestamp head's `alignment_tokenizer/`, and a variant wherever both `onnx/encoder_model{suffix}.onnx` and `onnx/decoder_model_merged{suffix}.onnx` exist, with Whisper's suffixes. The default is `q4` when cached, else `q4f16`, else `fp32`.
  - **Features.** Parakeet's log-mel, over the unpadded clip after `preprocessor_config.json`'s dither (Gaussian noise of 1e-5 from a generator seeded by the clip's length, so a clip always transcribes the same); without it, long exact digital silence comes back as "uh, uh, uh…".
  - **Decoding.** The prompt comes from `processor_config.json`'s template, `▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|xx|>`: punctuated, verbatim (fillers and repetitions kept), in the request's language, or `<|unklang|>` to let the model find it. Decoding is greedy, up to `<|endoftext|>` or `generation_config.json`'s 512 tokens.
  - **Timestamps.** Words are timed as transformers' `align_word_timestamps` does: force-aligned on the encoder's 80 ms CTC head, then moved by the word boundary head to the best 10 ms frame within 48 frames. Segments end at a `.`, `?` or `!` or a pause of 0.5 s, and words without letters or digits join their neighbour's segment. Audio up to 35 seconds is one pass; longer audio is cut as [Transcription](#transcription) says, and each piece is transcribed on its own.
  - **Languages.** `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh` (also by name, as `German`); any other answers `400` with `param: "language"` and the list. Without a language, `language` is `null`, and Chinese and Japanese transcripts are joined without spaces when most of their letters are Chinese characters or kana. Cohere recommends naming the language for clips under 4 seconds. A `prompt` answers `400` with `param: "prompt"`. The `clean` mode, diarization and forced alignment of a given text are not exposed.
  - **Models.** `onnx-community/cohere-transcribe-2.0-nano-ONNX` (450M parameters; `q4` 547 MB, `q4f16` 376 MB, `fp32` 1,895 MB) is the model known to work. It loads on `cpu` on Node, where it is faster than on WebGPU, and transcribes about as well as `whisper-large-v3-turbo` at about the speed of `whisper-tiny`. `q4f16` runs on onnxruntime-node because ortllama hands it half-precision tensors as `Uint16Array` and keeps outputs on the CPU. Fetch it with `hf download onnx-community/cohere-transcribe-2.0-nano-ONNX --include '*.json' 'alignment_tokenizer/*.json' 'onnx/encoder_model_q4.onnx*' 'onnx/decoder_model_merged_q4.onnx*'` and make it the transcription role's model with `ortllama alias transcribe onnx-community/cohere-transcribe-2.0-nano-ONNX`. The 2B model, `onnx-community/cohere-transcribe-2.0-ONNX`, runs on the same engine; its 48-layer encoder loads on the host's default order rather than `cpu`, and it has no `check` fixtures.
- **Embedding.** Runs EmbeddingGemma 2 exports in the transformers.js layout (`config.json` with `model_type: "embedding_gemma2"` or `architectures: ["EmbeddingGemma2Model"]`, `tokenizer.json`, and `onnx/model{suffix}.onnx` with the external data `transformers.js_config.use_external_data_format` names) for [`/v1/embeddings`](#embeddings). Variants are `q8`, `q4`, `fp16`, `q4f16` and `fp32` (`_quantized`, `_q4`, `_fp16`, `_q4f16`, no suffix), those whose text graph is cached. The graph's `sentence_embedding` output, pooled, projected to 768 dimensions and normalized inside the export, is the vector; the image, video and audio inputs get empty tensors, so a text-only download runs. The decoder does not claim the export. A family is a small table in `src/engines/embedding.js` (detection, context window, dimensions, variants, prefixes, `check` thresholds), so another text embedding export is one more entry.
- **Dexter.** Runs the [models](https://github.com/ai-ecoverse/models) recipe `dexter-1-0.8b`'s export (`dexter.json` with `model: "dexter-1-0.8b"`, its `processor/` tokenizer, `onnx/vision_fp16.onnx`, `onnx/step_{variant}.onnx` and `onnx/embed_tokens_fp16.bin`) for [`/v1/dexter/step`](#dexter). Variants are `q8` (the default) and `fp16`, those whose step graph is cached. The host side, from the prompt and the m-RoPE positions to the gesture rows, is the export's JavaScript client, which builds the same sequence as the authors' PyTorch code.

### GGUF (experimental)

ortllama also runs GGUF models from the Hugging Face cache, through the released [`@wllama/wllama`](https://github.com/ngxson/wllama) 4.0.0, the WebAssembly build of llama.cpp `b12637-0b51bb2`. It is experimental: ONNX stays the default for every role, and a GGUF model answers only when a request, or an alias you set, names it by ID, such as `mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M`. Engine `gguf` serves chat; engine `gguf-decisions` serves GGUF decision models, those with a `<architecture>.decision.type` key.
- **Libraries.** Install `@wllama/wllama@4.0.0`, and on a host also `webgpu@0.6.2` (Dawn) for WebGPU; both are optional peers, found as [model libraries](#model-libraries) are. wllama needs WebAssembly JSPI: Node 25 or later, Node 24.22 or later, or an older Node 24 with `--experimental-wasm-jspi`; Chrome 137 or later in slicc-kernel. Without it, requests answer `501` with code `engine_unavailable`.
- **In one thread.** jsh allows no Worker, so ortllama runs wllama's worker code in the calling thread, with a `Worker` stand-in during the load. Loads therefore run one at a time. Model files are read in ranges from the cache as wllama asks for them, never copied whole, and wllama's own `wllama.wasm` fetch is answered from its package folder, so nothing comes from the network. Files of 4 GiB or more, which wllama cuts into virtual shards, are read the same way. Reads of 4 MiB and more go straight to the file; smaller ones that follow the last one, or that have already read half of their aligned 16 MiB chunk, read that whole chunk, and the last four chunks are kept until the load ends.
- **Devices.** The first provider in the [order](#execution-providers) picks the device: `webgpu` offloads every layer to WebGPU (Dawn on Node, the browser's in slicc-kernel), `cpu` or `wasm` keeps them on wllama's single-threaded CPU path. When WebGPU cannot start (no `webgpu` package, no adapter), the model loads on the CPU, with the reason logged once; other providers, such as `cuda`, are skipped the same way. On the CPU the weights, the projector and the context window share WebAssembly's 4 GB heap; a model that does not fit answers `507` with code `out_of_memory`.
- **Detection.** ortllama reads each `*.gguf` file's header. Files without a `general.architecture`, such as Phonon's bare tensor container, are not models; `clip` projectors (`mmproj`) with a vision encoder are paired with the models in the same folder (the first of `Q8_0`, `F16`, `BF16`, `F32`). Variants are the quantizations in the file names (`Q4_K_M`, `IQ4_XS`, `UD-Q4_K_XL`), else the header's `general.file_type`; the default is the first cached of `Q4_K_M`, `Q4_K_S`, `Q4_0`, `Q5_K_M`, `Q5_K_S`, `Q6_K`, `Q8_0`, then the rest. A split model (`-00001-of-00003.gguf`) is one variant, and a missing part answers `404` with the `hf download` command. A repo with ONNX graphs ortllama runs stays on its ONNX engine.
- **Chat.** llama.cpp's server code renders the chat template and parses tool calls and reasoning, so ortllama's family profiles do not apply; streaming, tools, `tool_choice`, `stop`, `seed` and the sampling fields pass through, and llama.cpp's slot cache is the prefix cache. Streaming is paced as on the decoder engine. A GGUF model serves one chat at a time; a second request waits. Omitted sampling fields take llama.cpp's defaults, and `generation_settings` reports only the fields the request set. The context window is the model's, at most 8192 tokens; a hint changes it: `{ "hints": { "mistralai/Ministral-3-3B-Instruct-2512-GGUF": { "contextLength": 16384 } } }`.
- **Images.** Decoded and checked as for the decoder engine (same limits, EXIF orientation, transparency dropped), sent to llama.cpp as PNG and resized by its projector; `detail` is not applied. A model whose projector is not cached lists only `text` and answers images with `400` and the `hf download` command for `*mmproj*.gguf`.
- **System One.** `gguf-decisions` models answer `/v1/systemone` through wllama's `createSystemOne`, rounded as Kev's answers are, and take no `image`. `ggml-org/Laya-GGUF` and LiquidAI's d1 models, such as `LiquidAI/d1-omni-600M-GGUF`, work; an architecture wllama cannot load answers `422` with code `model_unsupported`.
- **Unloading.** wllama's `exit()` frees nothing in one thread, so ortllama destroys the WebGPU device the model asked for, drops the error handler llama.cpp's WebGPU glue leaves on it, and keeps the glue's never-settling `Atomics.waitAsync` out, so the WebAssembly memory can be collected.
- **Limits.** jsh serves ranged reads at a fraction of whole-file speed, so loading in slicc-kernel is slower. A GGUF blob over 2 GiB − 4 MiB is checked against its ETag in 16 MiB ranges with `node:crypto`, because Chrome before 156 cannot hold it in one buffer. Decision models get no images yet, and the `check` contract is weaker than the decoder's. wllama 4's CPU kernels move Laya's decision probabilities on `cpu` and `wasm`, which `check` records as [known drift](#check).

GGUF decodes about as fast as ONNX on WebGPU and prefills at about a third of its speed, so long prompts and images wait longer.

### Model libraries

Model-specific libraries are never installed with ortllama. They are devDependencies here, and engines load them only when a model needs them: `@ai-ecoverse/kev.js` and `@ai-ecoverse/jev-omni.js` for System One, `espeak-ng`, `phonemize` or `phonemizer` for Kokoro, the [AAC](#aac) peers, `@wllama/wllama` (with `webgpu` for WebGPU on Node) for GGUF models, and `webgpu` for Dexter's standalone WebGPU runner on Node. ortllama looks for each library:
1. next to itself,
2. in `ORTLLAMA_MODULE_PATH` (project folders that contain a `node_modules`),
3. in pnpm's global installs (`$PNPM_HOME/global/…`, including slicc-kernel's `/usr/local/share/pnpm`).

A model whose library is missing is still listed, and requests for it answer `501` with code `engine_unavailable` and the package to install.

### Check

`ortllama check` tells whether a model computes on this device what it computes on the reference, a host CPU. Fixtures in `fixtures/` ship for every default model and the other models listed as known to work; `check` picks them by model ID, so `ortllama check chat` compares the Instruct model. A fixture file is `{ "fixtures": [...] }`; audio may be inline base64 (`audio`) or a WAV path relative to the file (`file`). Each engine compares what stays stable across execution providers:

| Engine                           | Fixtures                                                                                                                  | Passes when                                                                                                                                                                                    |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| decoder                          | 3 prompts, the reference's greedy tokens with their log-probabilities and the margin to the runner-up                     | the tokens, fed back one by one, keep a mean log-probability within 0.15 nats, and no step with a margin over 1 nat picks another token                                                        |
| systemone                        | 12 System One requests (plus an image for vision bundles) with their raw decision probabilities                           | mean change ≤ 0.02, at most 0.25, and no clear answer flips                                                                                                                                    |
| systemone, kev-ministral `:base` | 3 prompts and an image, with the reference's 24 greedy tokens each (`kev-ministral-3b.base.json`)                         | fed the reference's tokens wherever they differ, at most 10 % of the tokens change                                                                                                             |
| whisper                          | 4 clips: `fox.wav`, a 32-second English story, French and Spanish (Kokoro voices, 8 kHz 8-bit)                            | the language is detected and the word error rate stays within 0.1 of the reference's                                                                                                           |
| parakeet                         | the 2 English clips of Whisper's                                                                                          | the transcript stays within a word error rate of 0.05 of the reference's own                                                                                                                   |
| cohere-transcribe                | Whisper's 4 clips, with their languages                                                                                   | the transcript stays within a word error rate of 0.1 of the reference's own                                                                                                                    |
| kokoro                           | 3 sentences as token IDs, so the phonemizer does not matter, with a 40-band log-mel summary                               | the mel spectrogram stays within 2 dB and the length within 5 %; phonemes are compared and reported                                                                                            |
| phonon                           | 3 sentences as text and token IDs, synthesized without sampling noise, with a 40-band log-mel summary                     | the token IDs match, and the mel spectrogram stays within 2 dB and the length within 5 %                                                                                                       |
| silero                           | speech probabilities for every 32 ms frame of two clips                                                                   | mean change ≤ 0.01, at most 0.1, and no clear speech/silence flip                                                                                                                              |
| embedding                        | 12 texts (4 queries, 8 documents) with their prompts and sentence-transformers vectors in fp32 at 768, 256 and 128 dimensions, and the reference ranking for 2 queries | the prompts and token counts match, every vector keeps a cosine to the reference of at least the variant's threshold (`fp32` 0.9999, `fp16` and `q8` 0.999, `q4` and `q4f16` 0.97), and every ranking keeps its top document at every size |
| gguf                             | the decoder's 3 prompts, with the reference's greedy tokens (as text), their log-probabilities and the margin to the runner-up among the top 5 | generated greedily (wllama has no teacher forcing), every token up to and including the first step whose reference margin is 1 nat or less matches, with a mean log-probability within 0.15 nats |
| gguf-decisions                   | the 12 System One requests, with llama.cpp's decision probabilities                                                       | as for systemone                                                                                                                                                                               |
| dexter                           | the export's 8 synthetic screens (1280 × 800 and 1366 × 768) as PNG paths relative to the file (`frames`), with the instruction, the 60 cursor states, and the target, gesture and status of the authors' PyTorch code in fp32 | the pointer stays within 3 pixels of the reference's on each axis, and every gesture and status is the reference's                                                                            |

The tolerances leave room over how far WebGPU differs from the CPU, on host Node and in slicc-kernel alike. Fixtures hold the default variant; other variants can fall outside them (Kokoro's `q8`, and its `fp16` on WebGPU, which sounds garbled), and `check` says so.

**Known drift: Laya on wllama 4.** `ggml-org/Laya-GGUF:Q8_0` is the one exception. wllama 4's new CPU kernels, upstream, flip 1 of its 18 fixture answers on the host CPU and in slicc-kernel's wasm (`…transfer-authorization-0004/b`), and move the questions by 0.023 on average (max 0.273). WebGPU results are identical to before. On `cpu` and `wasm`, for this model and its shipped fixture only, `check` passes with known drift and prints the numbers: `passed with known drift on cpu (wllama 4's new CPU kernels): 1 of 18 answers changed (…), mean |dp| 0.0231 (allowed 0.025), max 0.2729 (allowed 0.28)`, and `--json` reports them as `knownDrift`. Any other flipped answer, a mean over 0.025, a max over 0.28, any other question past the usual limits, WebGPU, or another model still fails.

Making fixtures:
- `node scripts/fixtures.mjs <model>…` writes them on the host CPU; `node scripts/fixtures.mjs audio` makes the clips with Kokoro.
- Embedding fixtures come from PyTorch: `uv run --python 3.12 --with torch --with torchvision --with pillow --with 'sentence-transformers>=6.1.0' scripts/embedding-fixtures.py` writes them with `google/embeddinggemma-2` in fp32 on the CPU, and `npx biome format --write fixtures/onnx-community/embeddinggemma-2-ONNX.json` formats them.
- Dexter fixtures redraw the recipe's screens with its `synth.py` (in the export's `export/` folder) and take the reference from the conversion run's `reference.json`: `uv run --python 3.13 --with pillow==12.1.1 --with numpy==2.2.6 scripts/dexter-fixtures.py --synth <synth.py> --reference <reference.json> --out fixtures/ai-ecoverse/Dexter-1-0.8B-ONNX.json --revision <sha>`.

## Execution providers

A model loads on one execution provider at a time, with `cpu` (`wasm` in the browser) for the operators that provider lacks. When a session cannot be created, such as CUDA without its libraries, the model loads on the next provider in the order, down to `cpu` alone, and each reason is logged once. Providers this ONNX Runtime does not have are skipped with a warning. The order is the first of:
1. `ORTLLAMA_EP`, such as `cuda,cpu`. It beats every hint, as the operator's switch for one process: `ORTLLAMA_EP=cpu` keeps every model off the GPU, whatever `config.json` says.
2. The model's hint in `config.json`, such as `{ "hints": { "onnx-community/whisper-tiny": { "executionProviders": ["webgpu", "cpu"] } } }`. A model loaded with a hint is a separate loaded model.
3. The engine's preference. On Node, `cpu` for Whisper models with up to 6 encoder layers (`tiny`, `base`), Silero VAD, Parakeet TDT's integer variants (`q8`, `int8`, `uint8`) and Cohere Transcribe 2 models with up to 24 encoder layers (Nano), which leaves the GPU to chat and System One; Silero uses `wasm` in the browser, and Parakeet's decoding step always runs on `cpu` (`wasm` in the browser). Larger Whisper models, such as `large-v3-turbo`, take the host's default.
4. The host's default, from what `onnxruntime-node` 1.30 ships there:

| Host                            | onnxruntime-node 1.30 has                                                                | Default                                               |
| ------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| macOS arm64                     | `cpu`, `webgpu`, `coreml`                                                                | `webgpu,cpu`; CoreML runs only 147 of Kev's 675 nodes |
| Linux x64                       | `cpu`, `webgpu`, `cuda` and `tensorrt` (CUDA 12 libraries fetched by its install script) | `cuda,webgpu,cpu`                                     |
| Linux arm64                     | `cpu`                                                                                    | `cpu`                                                 |
| Windows x64, arm64              | `cpu`, `webgpu`, `dml`                                                                   | `webgpu,dml,cpu`                                      |
| macOS x64                       | no binary                                                                                |                                                       |
| browser (`onnxruntime-web`)     | `webgpu`, `wasm`                                                                         | `webgpu,wasm`, or `wasm` without WebGPU               |
| Node without `onnxruntime-node` | `wasm`                                                                                   | `wasm`                                                |

`ortllama ps` and `GET /ortllama/ps` report, per model, the `backend` (`onnxruntime-node` or `onnxruntime-web`), the `executionProviders` it loaded on, where the order came from (`providerSource`: `env`, `hint`, `engine` or `default`) and `modelBytes`, the size on disk of the variant's files; and, as `memory`, the process's `rss`, `heapUsed`, `external` and `arrayBuffers` on Node (`null` in slicc-kernel, where `process.memoryUsage()` answers zeros). ONNX Runtime reports no memory of its own, so ortllama shows none.

## Configuration

| Variable                 | Default                                                   |                                                                                                                                                                                                                                            |
| ------------------------ | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ORTLLAMA_HOME`          | `~/.ortllama`                                             | `config.json` (aliases, per-model hints) and `run/`                                                                                                                                                                                        |
| `ORTLLAMA_PORT`          | `11435`                                                   |                                                                                                                                                                                                                                            |
| `ORTLLAMA_API_KEY`       | none                                                      | require `Authorization: Bearer <key>`                                                                                                                                                                                                      |
| `ORTLLAMA_ORIGINS`       | none                                                      | more CORS origins; loopback and `*.localhost` are always allowed                                                                                                                                                                           |
| `ORTLLAMA_HOSTS`         | none                                                      | more `Host` names to accept; loopback names, `*.localhost` and `host.slicc.internal` are always accepted, and any host is when the server listens on `0.0.0.0` or `::` without this list. Other hosts get `403`, which stops DNS rebinding |
| `ORTLLAMA_KEEP_ALIVE`    | `5m`                                                      | unload an idle model after this long (`-1` keeps it)                                                                                                                                                                                       |
| `ORTLLAMA_MAX_LOADED`    | `1`                                                       | models kept loaded at once                                                                                                                                                                                                                 |
| `ORTLLAMA_MAX_TOKENS`    | `8192`                                                    | completion tokens for a chat request that sets no limit                                                                                                                                                                                    |
| `ORTLLAMA_EP`            | per host, see [Execution providers](#execution-providers) | execution providers, in order, for every model                                                                                                                                                                                             |
| `ORTLLAMA_MODEL_PATH`    | none                                                      | extra plain folders, listed as `local/<name>`                                                                                                                                                                                              |
| `ORTLLAMA_MODULE_PATH`   | none                                                      | project folders searched for model libraries such as `@ai-ecoverse/kev.js` and `espeak-ng`                                                                                                                                                 |
| `ORTLLAMA_ORT_LOG_LEVEL` | `error`                                                   | ONNX Runtime's log level                                                                                                                                                                                                                   |
| `ORT_DISABLE_TELEMETRY`  | `1`                                                       | onnxruntime-node on macOS and Linux uploads usage telemetry to Microsoft unless this is set, and its uploader can abort the process at exit, so ortllama sets it; `0` turns the telemetry back on                                          |
| `ORTLLAMA_PHONEMIZERS`   | `misaki,phonemize,espeak-ng,phonemizer`                   | Kokoro's phonemizers, in order                                                                                                                                                                                                             |

## Develop

Node ≥ 24.

| Command             |                                                                                        |
| ------------------- | -------------------------------------------------------------------------------------- |
| `npm run lint`      | `slicc-lint`, from [slicc-shared-web](https://github.com/ai-ecoverse/slicc-shared-web) |
| `npm test`          | integration tests in `test/integration/`                                               |
| `npm run test:unit` | unit tests, which stay local in `test/unit/`                                           |

Each integration test runs when its models are in the Hugging Face cache; `ORTLLAMA_REQUIRE_MODEL=1` makes a missing model a failure. Other models can stand in: `ORTLLAMA_TEST_WHISPER` for the Whisper and realtime tests (such as `onnx-community/whisper-base`), `ORTLLAMA_TEST_PARAKEET` for Parakeet TDT, `ORTLLAMA_TEST_COHERE` for Cohere Transcribe 2, `ORTLLAMA_CHAT_MODEL` for the chat and image tests and `ORTLLAMA_REASONING_MODEL` for the reasoning tests (such as `ai-ecoverse/Ministral-3-8B-Instruct-2512-ONNX:q4f16` and `ai-ecoverse/Ministral-3-8B-Reasoning-2512-ONNX:q4f16`).

| Tests                           | Models                                                                                                                                                                                     |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Kev                             | `ai-ecoverse/kev.js/kev-0.8b`                                                                                                                                                              |
| kev-ministral, its base weights | `ai-ecoverse/kev-ministral/kev-ministral-3b`                                                                                                                                               |
| Whisper                         | `onnx-community/whisper-tiny`                                                                                                                                                              |
| Realtime                        | `onnx-community/whisper-tiny`, `onnx-community/silero-vad`                                                                                                                                 |
| Parakeet TDT                    | `ai-ecoverse/Underdog-Bark-3.0-ONNX` (`fp32`, `fp16`, `q8`, `q4f16`; the mel, encoder and parity clip tests read the export's `fixture/` and `export/clips/`), `onnx-community/silero-vad` |
| Cohere Transcribe 2             | `onnx-community/cohere-transcribe-2.0-nano-ONNX` (its default variant), `onnx-community/silero-vad`                                                                                        |
| Chat                            | `mistralai/Ministral-3-3B-Instruct-2512-ONNX:q4f16`                                                                                                                                        |
| Reasoning                       | `ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX:q4f16`                                                                                                                                     |
| Images                          | `mistralai/Ministral-3-3B-Instruct-2512-ONNX:q4f16` with its vision encoder, `ai-ecoverse/kev.js/kev-0.8b-vision`                                                                          |
| Kokoro                          | `onnx-community/Kokoro-82M-v1.0-ONNX`                                                                                                                                                      |
| Phonon                          | `ai-ecoverse/phonon-31m-en-ONNX`                                                                                                                                                           |
| Embeddings                      | `onnx-community/embeddinggemma-2-ONNX` (its default variant, and `fp32` for the WASM test when it is cached)                                                                               |
| GGUF chat                       | `bartowski/SmolLM2-135M-Instruct-GGUF` at revision `09816ac` (`Q4_0`, 92 MB; CI downloads it into a temporary cache)                                                                       |
| GGUF images, GGUF System One    | `mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M` with its `BF16-mmproj`, `ggml-org/Laya-GGUF:Q8_0`                                                                                     |

CI is [slicc-shared-web's pipeline](https://github.com/ai-ecoverse/slicc-shared-web#pipeline), called from `.github/workflows/ci.yml`: lint, the integration tests in two shards, and a Claude and a Codex review on every pull request. CI has no Hugging Face cache, so only the tests that need no model run there (codecs, the server, streaming, the cache, and the engines on a fake ORT or wllama), plus the GGUF chat test, which downloads its 92 MB model. On `main` it releases to npm with [semantic-release](https://semantic-release.gitbook.io) and provenance, through npm trusted publishing, so commit messages follow [Conventional Commits](https://www.conventionalcommits.org).
