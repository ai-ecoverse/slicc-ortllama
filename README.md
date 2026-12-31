# slicc-ortllama

![A smug felt llama lounges in an armchair by the fire](https://raw.githubusercontent.com/ai-ecoverse/slicc-ortllama/main/docs/hero.webp)

[![npm](https://img.shields.io/npm/v/@ai-ecoverse/slicc-ortllama)](https://www.npmjs.com/package/@ai-ecoverse/slicc-ortllama)
[![CI](https://github.com/ai-ecoverse/slicc-ortllama/actions/workflows/ci.yml/badge.svg)](https://github.com/ai-ecoverse/slicc-ortllama/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/ai-ecoverse/slicc-ortllama)](LICENSE)

A local model server. ortllama runs ONNX models on [ONNX Runtime](https://onnxruntime.ai) and serves them over OpenAI-style HTTP APIs, so any OpenAI client can chat (with tools, reasoning and images), make System One decisions, embed text, drive a cursor, transcribe and speak without a cloud model. The same code runs in two places:
- **In the browser**, as a [slicc-kernel](https://github.com/ai-ecoverse/slicc-kernel) program on [slicc-jsh](https://github.com/ai-ecoverse/slicc-jsh)'s `node`, on `onnxruntime-web` (WebGPU, single-threaded WASM as the fallback). It listens on the kernel's loopback, which the page and the [slicc-agent](https://github.com/ai-ecoverse/slicc-agent) worker reach as `http://<port>.kernel.localhost` ([how the kernel names its loopback](https://github.com/ai-ecoverse/slicc-kernel#network)).
- **On a host**, on Node 24+ with `onnxruntime-node`.

Models come only from the Hugging Face cache: ortllama downloads nothing, and fetches nothing while it serves.

Clients ask for a role such as `chat`, `decisions` or `speech`, and `ortllama alias` decides which model fills it, so swapping a model changes no client. [APIs](#apis) lists the routes and [Roles](#roles) the default models. ortllama's name, port and `ls`/`ps` commands take after [Ollama](https://github.com/ollama/ollama), but it serves only OpenAI-style APIs.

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

A model that is not cached answers `404` with the `hf download` command that fetches it; [Roles](#roles) lists the downloads for every default, and [Model libraries](#model-libraries) the phonemizer Kokoro needs.

### Without onnxruntime-node

Without `onnxruntime-node` (not installed, or no binary for the host), ortllama on Node falls back to `onnxruntime-web`'s single-threaded WASM, CPU only, and says so once on stderr. Large models then take more memory and run slower, and a few quantized variants don't load; the error names the ones that do.

### As a library

`createRuntime({ backend })` takes a function that loads ONNX Runtime, and `startServer({ runtime })` serves it. `@ai-ecoverse/slicc-ortllama/ort/node` (onnxruntime-node, with the WASM fallback) and `/ort/web` (onnxruntime-web, WebGPU when there is a GPU) export the two loaders as `loadBackend({ env })`.

```js
import { createRuntime } from '@ai-ecoverse/slicc-ortllama';
import { loadBackend } from '@ai-ecoverse/slicc-ortllama/ort/web';

const runtime = createRuntime({ backend: () => loadBackend() });
```

### In slicc-kernel

`onnxruntime-node` is not needed: the `slicc` export condition picks `onnxruntime-web`. ortllama needs slicc-jsh 0.31.0 or later, which keeps a program alive while WebGPU work is pending and has the `tls` module that `ws`, which serves `/v1/realtime`, loads. Install it with pnpm in the kernel, as [slicc-jsh describes](https://github.com/ai-ecoverse/slicc-jsh#install).

## What you can rely on

- `ortllama serve` listens on `127.0.0.1` by default. Requests must name a loopback, `*.localhost` or `host.slicc.internal` host, which stops DNS rebinding, and only loopback and `*.localhost` origins pass CORS. `ORTLLAMA_API_KEY` requires a bearer key on every route but the `GET /` liveness answer. See [Configuration](#configuration).
- ortllama reaches no network: images and audio come in the request, and `http(s)` image URLs are refused.
- Every cached file is checked against the hub's ETag before a model loads, so a damaged download is refused rather than run ([Models](#models)).
- [Dexter](#apis) clicks what it sees. Point it only at screens you are willing to have clicked, such as a sandboxed page, a virtual desktop or a VM.
- Prompts and inputs that exceed a context window are refused, never truncated.
- ortllama sets `ORT_DISABLE_TELEMETRY=1`, so onnxruntime-node sends Microsoft no usage telemetry.

## CLI

| Command                                             |                                                                                                      |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `ortllama serve [--port N] [--host H] [--detach]`   | start the server (default `127.0.0.1:11435`); `--detach` runs it in the background                   |
| `ortllama ls [--json]`                              | the cached models ortllama can run; repos with ONNX files in a layout it does not know go to stderr |
| `ortllama ps [--json]`                              | the models the running server has loaded, with their execution providers and size                   |
| `ortllama alias [role [model]] [--unset role]`      | show or set [role aliases](#roles)                                                                   |
| `ortllama check <model> [--fixtures file] [--json]` | load a model on this device, time a request, and compare it with the reference fixtures in `fixtures/` |

`ortllama check` tells whether a model computes on this device what it computes on a host CPU. Fixtures ship for the default models and the others known to work.

## APIs

| Route                                   | What it does                                                                                                  |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `GET /v1/models`                        | models and role aliases                                                                                       |
| `POST /v1/chat/completions`             | OpenAI chat completions: streaming, tools, reasoning, images as `data:` URLs, and a prefix cache for agents   |
| `POST /v1/systemone`                    | TypeSafe's System One decisions on Kev, kev-ministral and Jev-Omni, with an optional `image`                   |
| `POST /v1/embeddings`                   | OpenAI embeddings on EmbeddingGemma 2, at 768, 512, 256 or 128 dimensions                                    |
| `POST /v1/dexter/step`                  | one Dexter-1 computer-use step: where the cursor goes next, and what gesture it plays                         |
| `POST /v1/audio/transcriptions`         | OpenAI transcription on Whisper, Parakeet TDT, Cohere Transcribe 2 and [TinyASR](#tinyasr)                                         |
| `GET /v1/realtime?intent=transcription` | OpenAI realtime transcription over WebSocket, with Silero VAD turn detection                                  |
| `GET /v1/realtime?intent=duplex`        | [Full-duplex calls](#full-duplex-calls) with streaming audio, text, interruptions and client tools             |
| `POST /v1/audio/speech`                 | OpenAI text to speech on Kokoro-82M and Phonon 31m English                                                    |
| `GET /v1/audio/voices[?model=<id>]`     | the voices of the cached speech models, with language and gender                                              |
| `GET /ortllama/ps`                      | loaded models, their execution providers and size, and the process's memory                                   |

Errors use OpenAI's envelope, `{ "error": { "message", "type", "param", "code" } }`. A model sent to the wrong route gets `400` naming the route that answers it.

Good to know:
- **Chat** streams token by token, and a closed connection stops it. An agent that resends its history pays only for the new turn. A request without a token limit stops after `ORTLLAMA_MAX_TOKENS`. `reasoning_effort: "none"` turns thinking off.
- **Images** are OpenAI `image_url` parts with inline `data:` URLs (PNG, JPEG, WebP; at most 8 per request, 10 MiB each).
- **Embeddings** take `task` (such as `search result`) and `input_type` (`query` or `document`), and ortllama adds EmbeddingGemma 2's prompt prefix. Embed queries and documents at the same size and variant.
- **Transcription** reads WAV, mp3, FLAC, Ogg, WebM and PCM, up to 30 minutes. AAC (M4A, phone memos) needs Chrome's WebCodecs or an [optional package](#model-libraries).
- **Speech** returns `wav`, `pcm`, `mp3`, `opus`, `flac` or `aac`, and the first sentence arrives while the rest is synthesized. Kokoro needs a [phonemizer](#model-libraries); Phonon takes `speed` from export revision `1305012` on. Phonon runs on the CPU or WASM by default, because WebGPU is slower and its `fp16` output drifts.
- **Dexter** keeps no state: the client sends two frames and the last 60 cursor states, and plays the answer.

`@ai-ecoverse/slicc-ortllama/pi-audio` builds [pi-audio](https://github.com/ai-ecoverse/pi-audio#models-and-adapters) models for these routes: `transcriptionModel`, `realtimeTranscriptionModel` and `speechModel`, or all three with `voiceModels(baseUrl)` (default `http://127.0.0.1:11435/v1`).

### Full-duplex calls

[AmphionLive](https://huggingface.co/mohsenvand/AmphionLive-1.0-WebGPU) keeps listening while it speaks or waits for a tool. To try it from a checkout, run `npm ci`, cache the speech encoder, a Thinker and Dots Talker, then start the browser demo.

```sh
hf download mohsenvand/AmphionLive-1.0-WebGPU --include 'shared/*' '1.7B/*' 'talker/*'
node demo/amphion/server.mjs
```

Open [the demo](http://localhost:4397) in a WebGPU browser. **Start call** uses the microphone. Speak over a reply to interrupt it, or use **Try a tool** without a microphone. Inference runs in the browser. Add `'0.6B/*'`, `'4B/*'` or `'9B/*'` to the download to try other Thinkers. Set `AMPHION_MODEL=mohsenvand/AmphionLive-1.0-WebGPU:9B` to start with 9B. Remote microphone access needs HTTPS.

The demo uses cached Whisper Base for captions by default. To compare it with Cohere Transcribe 2 Nano, restart the demo with both models and choose one beside **Transcript** before a call.

```sh
hf download onnx-community/whisper-base --include '*.json' 'onnx/encoder_model_quantized.onnx' 'onnx/decoder_model_merged_quantized.onnx'
hf download onnx-community/cohere-transcribe-2.0-nano-ONNX --include '*.json' 'alignment_tokenizer/*.json' 'onnx/encoder_model_q4f16.onnx*' 'onnx/decoder_model_merged_q4f16.onnx*'
AMPHION_CAPTIONS=onnx-community/whisper-base:q8,onnx-community/cohere-transcribe-2.0-nano-ONNX:q4f16 node demo/amphion/server.mjs
```

The Thinker hears audio directly, so it can interpret speech differently from the captions. The demo checks spoken dice requests against the final English caption. Without captions, use **Roll the dice**. Set `AMPHION_CAPTIONS` to an empty string to disable captions.

For a server-side call, start `node src/bin.js serve` and run the [WebSocket example](demo/amphion/session.mjs) in another terminal. It prints the reply and saves the speech.

```sh
node demo/amphion/session.mjs > clock.wav
node demo/amphion/session.mjs question.wav > reply.wav
```

Connect one socket per call with the `realtime` subprotocol. After `session.created`, send `session.update` with `type: "duplex"` inside `session` and wait for `session.updated`. Keep sending mono PCM16, including silence, to advance the call. Return tool results asynchronously with `function_call_output`. Discard queued audio for cancelled responses. The [duplex tests](test/integration/duplex.test.mjs) cover the wire protocol and the [AmphionLive tests](test/integration/amphion.test.mjs) show how to use the engine directly.

## Models

ortllama reads the Hugging Face cache that [`hf download`](https://huggingface.co/docs/huggingface_hub/guides/cli) fills (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), including huggingface_hub 2.x's shared blob store. Plain folders in `ORTLLAMA_MODEL_PATH` work too, as `local/<name>`. A model ID is a Hub ID, `org/repo[/subfolder][@revision][:variant]`, such as `ai-ecoverse/kev.js/kev-0.8b:q8f32`.

When a model, or a file it needs, is not cached, the `404` gives the `hf download` command that fetches it. Before a model loads, its files are checked against the hub's ETags. A damaged file is refused with `500` and `model_corrupt`, and the error gives the `hf download --force-download` command that fetches it again.

### Roles

| Role                                | Default model                                                                                                                                                                                   |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chat`                              | [`mistralai/Ministral-3-3B-Instruct-2512-ONNX:q4f16`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX)                                                                       |
| `chat-reasoning`                    | [`ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX:q4f16`](https://huggingface.co/ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX)                                                                 |
| `decisions`                         | [`ai-ecoverse/kev.js/kev-0.8b:q8f32`](https://huggingface.co/ai-ecoverse/kev.js)                                                                                                                |
| `transcribe`, `realtime-transcribe` | [`onnx-community/whisper-tiny`](https://huggingface.co/onnx-community/whisper-tiny)                                                                                                             |
| `vad`                               | [`onnx-community/silero-vad`](https://huggingface.co/onnx-community/silero-vad)                                                                                                                 |
| `speech`                            | [`onnx-community/Kokoro-82M-v1.0-ONNX`](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)                                                                                             |
| `embed`                             | [`onnx-community/embeddinggemma-2-ONNX`](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX), `q8` when it is cached                                                                   |
| `computer-use`                      | [`ai-ecoverse/Dexter-1-0.8B-ONNX:q8`](https://huggingface.co/ai-ecoverse/Dexter-1-0.8B-ONNX)                                                                                                     |

The defaults that the quick start does not fetch:

```sh
hf download ai-ecoverse/Ministral-3-3B-Reasoning-2512-ONNX --include '*.json' chat_template.jinja 'onnx/*_q4f16.onnx*' 'onnx/vision_encoder_fp16.onnx*'
hf download onnx-community/silero-vad --include onnx/model.onnx
hf download onnx-community/Kokoro-82M-v1.0-ONNX --include config.json tokenizer.json onnx/model.onnx 'voices/*'
hf download hexgrad/misaki --repo-type dataset --include 'us_*.json' 'gb_*.json'
hf download onnx-community/embeddinggemma-2-ONNX --include '*.json' 'onnx/model_quantized.onnx*'
hf download ai-ecoverse/Dexter-1-0.8B-ONNX --include dexter.json 'processor/*' 'onnx/vision_fp16.onnx*' 'onnx/step_q8.onnx*' onnx/embed_tokens_fp16.bin onnx/webgpu.json
```

Kokoro also needs `npm install phonemize` (see [Model libraries](#model-libraries)).

### Engines

ortllama picks an engine by the files a model has, not by its name, so any export in one of these layouts runs. MLX, PyTorch and safetensors checkpoints don't. A cached repo with ONNX files in a layout it does not know answers `404`, names a few of the files and points here.

| Engine             | Layout                                                                                                                                    | Known to work                                                                                                                                 |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| decoder            | transformers.js (`onnx/decoder_model_merged*.onnx` and `embed_tokens*.onnx`, or `onnx/model*.onnx`), or onnxruntime-genai (`genai_config.json`) | Ministral 3 3B, 8B and 14B, Instruct and Reasoning |
| systemone          | kev.js bundles, kev-ministral's `manifest.json`, Jev-Omni                                                                                 | `ai-ecoverse/kev.js/kev-{0.8b,4b,9b}` and `-vision`, `ai-ecoverse/kev-ministral/kev-ministral-3b`, `ai-ecoverse/jev-omni.js/jev-omni`        |
| embedding          | `config.json` with `model_type: "embedding_gemma2"`, `onnx/model{suffix}.onnx`                                                           | `onnx-community/embeddinggemma-2-ONNX`                                                                                                        |
| dexter             | `dexter.json`, `processor/`, `onnx/vision_fp16.onnx`, `onnx/step_{variant}.onnx`                                                          | `ai-ecoverse/Dexter-1-0.8B-ONNX`                                                                                                              |
| whisper            | `model_type: "whisper"`, `onnx/encoder_model*.onnx` and `onnx/decoder_model_merged*.onnx`                                                 | `onnx-community/whisper-{tiny,base}`, `onnx-community/whisper-large-v3-turbo:q4`                                                              |
| parakeet           | `model_type: "parakeet_tdt"`, `onnx/encoder_model*.onnx` and `onnx/decoder_joint_model*.onnx`                                             | `ai-ecoverse/Underdog-Bark-3.0-ONNX` (English; `q8` from revision `31f3aba`)                                                                  |
| cohere-transcribe  | `model_type: "cohere_asr_v2"`, `onnx/encoder_model*.onnx` and `onnx/decoder_model_merged*.onnx`                                           | `onnx-community/cohere-transcribe-2.0-nano-ONNX` (14 languages), `onnx-community/cohere-transcribe-2.0-ONNX`                                   |
| tinyasr            | Language packs (`*.tzf.gz`) and `silero_vad.onnx.gz` in `models/` or the model directory | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) |
| amphionlive        | `shared/`, a Thinker directory with `bundle.json` and weights, optional `talker/`                                                            | `mohsenvand/AmphionLive-1.0-WebGPU` (0.6B, 1.7B, 4B, 9B)                                                                                    |
| kokoro             | `onnx/model*.onnx` with `voices/*.bin`                                                                                                    | `onnx-community/Kokoro-82M-v1.0-ONNX` (English, Spanish, French, Hindi, Italian, Brazilian Portuguese)                                       |
| phonon             | `onnx/text_conditioner.onnx`, `flow_lm_main`, `flow_lm_flow`, `mimi_decoder`, `voices/<name>.bin`                                         | `ai-ecoverse/phonon-31m-en-ONNX` (37 English voices)                                                                                           |
| silero             | Silero VAD's `onnx/model.onnx`                                                                                                            | `onnx-community/silero-vad`                                                                                                                   |
| gguf, gguf-decisions | `*.gguf`, with `mmproj` projectors for images                                                                                           | [experimental](#gguf-experimental)                                                                                                            |

Variants are usually quantizations such as `q4f16` or `q8`. TinyASR uses language packs as variants. Each engine picks a default, and a hint in `config.json` changes it: `{ "hints": { "ai-ecoverse/Underdog-Bark-3.0-ONNX": { "variant": "q4f16" } } }`. Put another model behind a role with `ortllama alias chat ai-ecoverse/Ministral-3-8B-Instruct-2512-ONNX`.

Licences to know: Underdog Bark 3.0 is CC-BY-4.0 (Conway Research, from NVIDIA's parakeet-tdt-0.6b-v3 and Moondream's parakeet-ultra), and its `NOTICE` comes with every variant. Cohere Transcribe 2 and Phonon 31m English are Apache-2.0.

### TinyASR

Install [tinyasr-webgpu](https://github.com/Besdroxk/tinyasr-webgpu) and cache a single [language pack](https://huggingface.co/TelegramMessenger/TinyASR/tree/main/models) with its support files. This example covers English, Russian and Ukrainian.

```sh
npm install tinyasr-webgpu@0.1.1
hf download TelegramMessenger/TinyASR --include models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz models/tinylid.bin.gz models/tinypar.tpar.gz
ortllama check TelegramMessenger/TinyASR:en-ru-uk
```

With `ortllama serve` running, request `verbose_json` for punctuated text, segments and a `words` array. Each entry contains the recognized `word` and its `start` and `end` times in seconds.

```sh
curl -s localhost:11435/v1/audio/transcriptions -F file=@clip.wav \
  -F model=TelegramMessenger/TinyASR -F language=en -F response_format=verbose_json
```

- **Choose a pack.** Add French and German with `hf download TelegramMessenger/TinyASR models/fr-de.tzf.gz`. With `model=TelegramMessenger/TinyASR`, the server selects a cached pack that supports `language`. Use `TelegramMessenger/TinyASR:fr-de` to pin it. `GET /v1/models` lists language codes by pack in `ortllama.languages`. The default is `en-ru-uk` when cached, otherwise the first pack alphabetically.
- **Detect the language.** Omit `language` or pass `auto` to detect the language within the selected pack. Without `tinylid.bin.gz`, omitting the language selects the first language and explicit `auto` requires a single-language pack. The compressed Silero file is required. `tinypar.tpar.gz` adds paragraph breaks. Use `prompt` for names or terms that should guide recognition.
- **Run offline.** The encoder uses WebGPU with WASM fallback. On Node, install `webgpu@0.6.2` alongside the native ONNX runtime for GPU access. Set `ORTLLAMA_EP=cpu` to force WASM. The runtime reads the installed WASM files and verified Hub cache locally.
- **Transcribe live.** Use the same model and language in `session.audio.input.transcription` on `/v1/realtime?intent=transcription`. For automatic turn detection, also cache the server's [Silero VAD](#roles). For manual commits set `session.audio.input.turn_detection` to `null`.

### GGUF (experimental)

ortllama also runs GGUF models through [`@wllama/wllama`](https://github.com/ngxson/wllama) 4.0.0, llama.cpp in WebAssembly. ONNX stays the default for every role: a GGUF model answers only when a request or an alias names it, such as `mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M`. `gguf` models answer chat; `gguf-decisions` models, such as `ggml-org/Laya-GGUF` and LiquidAI's d1, answer System One.
- Install `@wllama/wllama@4.0.0`, and on a host also `webgpu@0.6.2` for WebGPU. wllama needs WebAssembly JSPI: Node 24.22 or later (or an older 24 with `--experimental-wasm-jspi`), or Chrome 137 or later.
- GGUF models load one at a time, and each serves one request at a time. On the CPU, a model must fit WebAssembly's 4 GB heap next to its context window; one that doesn't answers `507`. Unloading a GGUF model on a host's WebGPU can leave about 1 GB in memory until the process exits.
- **Known drift.** On the CPU and in the kernel's wasm, wllama 4's new CPU kernels (an upstream change) flip 1 of Laya's 18 `check` answers. WebGPU is unaffected. `ortllama check` reports it as known drift instead of failing, for that model only.

### Model libraries

Model-specific libraries are never installed with ortllama; install the ones your models need. ortllama finds them next to itself, in `ORTLLAMA_MODULE_PATH` or in pnpm's global installs (`pnpm add -g` in slicc-kernel). Without one, requests answer `501` naming the package.

| Package                                                    | For                                                      | Licence                                                                              |
| ---------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `@ai-ecoverse/kev.js` 1.2+, `@ai-ecoverse/jev-omni.js` 0.2+ | System One                                               | Apache-2.0                                                                           |
| [`phonemize`](https://github.com/hans00/phonemize) with the misaki lexicon (`hf download hexgrad/misaki`) | Kokoro in English: the recommended setup | MIT, Apache-2.0                                                                      |
| [`espeak-ng`](https://github.com/ianmarmour/espeak-ng.js)  | Kokoro in Spanish, French, Hindi, Italian and Portuguese | GPL-3.0-or-later                                                                     |
| [`phonemizer`](https://github.com/xenova/phonemizer.js)    | Kokoro in English, as espeak-ng                          | labelled Apache-2.0, but bundles espeak-ng (GPL-3.0-or-later)                        |
| [`@audio/decode-aac`](https://github.com/audiojs/decode/tree/master/packages/decode-aac) | AAC input without WebCodecs | GPL-2.0 (FAAD2)                                                                      |
| [`@audio/encode-aac`](https://github.com/audiojs/encode/tree/main/packages/encode-aac)   | `aac` output without WebCodecs | MIT, and the Fraunhofer FDK AAC licence, which grants no patent licence              |
| [`mediabunny`](https://github.com/Vanilagy/mediabunny) with `@mediabunny/aac-encoder` | `aac` output on host Node    | MPL-2.0; the encoder is FFmpeg's                                                     |
| [`tinyasr-webgpu`](https://github.com/Besdroxk/tinyasr-webgpu) 0.1.1 | TinyASR | Apache-2.0 |
| `@wllama/wllama`, `webgpu`                                 | GGUF models and Node WebGPU for Dexter and TinyASR              | MIT                                                                                  |

AAC uses Chrome's WebCodecs first where it can (decoding everywhere, encoding on macOS, Windows and Android).

## Execution providers

Each model loads on one execution provider, with `cpu` (`wasm` in the browser) for the rest. If a provider fails, such as CUDA without its libraries, the model falls back down the order and logs why. The order is the first that is set of `ORTLLAMA_EP` (`cpu` keeps every model off the GPU), a model's `executionProviders` hint in `config.json`, the engine's preference (small speech models stay on `cpu` on Node), and the host's default:

| Host                            | Default                                 |
| ------------------------------- | --------------------------------------- |
| macOS arm64                     | `webgpu,cpu`                            |
| Linux x64                       | `cuda,webgpu,cpu`                       |
| Linux arm64                     | `cpu`                                   |
| Windows x64, arm64              | `webgpu,dml,cpu`                        |
| macOS x64                       | no `onnxruntime-node` binary            |
| browser (`onnxruntime-web`)     | `webgpu,wasm`, or `wasm` without WebGPU |
| Node without `onnxruntime-node` | `wasm`                                  |

Of the `onnxruntime-node` hosts, only macOS arm64 has been run on real hardware. On Linux x64, CI runs Silero VAD without a GPU or Vulkan driver, where CUDA and WebGPU fail and the model loads on `cpu`. CUDA on Linux, Linux arm64, and WebGPU and DirectML on Windows are what `onnxruntime-node` ships, untested.

## Configuration

| Variable                 | Default                                 |                                                                                                                  |
| ------------------------ | --------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `ORTLLAMA_HOME`          | `~/.ortllama`                           | holds `config.json` (aliases, per-model hints) and `run/`                                                        |
| `ORTLLAMA_PORT`          | `11435`                                 |                                                                                                                  |
| `ORTLLAMA_API_KEY`       | none                                    | require `Authorization: Bearer <key>`                                                                            |
| `ORTLLAMA_ORIGINS`       | none                                    | more CORS origins; loopback and `*.localhost` are always allowed                                                 |
| `ORTLLAMA_HOSTS`         | none                                    | more `Host` names to accept. Other hosts get `403`, unless the server listens on `0.0.0.0` or `::` without this list |
| `ORTLLAMA_KEEP_ALIVE`    | `5m`                                    | unload an idle model after this long (`-1` keeps it)                                                             |
| `ORTLLAMA_MAX_LOADED`    | `1`                                     | models kept loaded at once                                                                                       |
| `ORTLLAMA_MAX_TOKENS`    | `8192`                                  | completion tokens for a chat request that sets no limit                                                          |
| `ORTLLAMA_EP`            | per host                                | [execution providers](#execution-providers), in order, for every model                                           |
| `ORTLLAMA_MODEL_PATH`    | none                                    | extra plain model folders, listed as `local/<name>`                                                              |
| `ORTLLAMA_MODULE_PATH`   | none                                    | project folders searched for [model libraries](#model-libraries)                                                 |
| `ORTLLAMA_ORT_LOG_LEVEL` | `error`                                 | ONNX Runtime's log level                                                                                         |
| `ORT_DISABLE_TELEMETRY`  | `1`                                     | ortllama sets it, so onnxruntime-node uploads no telemetry to Microsoft; `0` turns it back on                   |
| `ORTLLAMA_PHONEMIZERS`   | `misaki,phonemize,espeak-ng,phonemizer` | Kokoro's phonemizers, in order                                                                                   |

## Develop

Node ≥ 24.

| Command             |                                                                                        |
| ------------------- | -------------------------------------------------------------------------------------- |
| `npm run lint`      | `slicc-lint`, from [slicc-shared-web](https://github.com/ai-ecoverse/slicc-shared-web) |
| `npm test`          | the integration tests in `test/integration/`, which specify ortllama's behaviour        |
| `npm run test:unit` | unit tests, which stay local in `test/unit/`                                           |

An integration test runs when its models are in the Hugging Face cache, and skips otherwise; `ORTLLAMA_REQUIRE_MODEL=1` makes a missing model a failure. `node scripts/fixtures.mjs <model>…` writes `check` fixtures on the host CPU.

CI is [slicc-shared-web's pipeline](https://github.com/ai-ecoverse/slicc-shared-web#pipeline): lint, the integration tests in two shards, and a Claude and a Codex review on every pull request. CI has no Hugging Face cache, so it runs the tests that need no model, plus a GGUF chat test and an execution provider test that download `bartowski/SmolLM2-135M-Instruct-GGUF` and Silero VAD. On `main`, [semantic-release](https://semantic-release.gitbook.io) publishes to npm with provenance, so commit messages follow [Conventional Commits](https://www.conventionalcommits.org).

## Related projects

- [slicc-kernel](https://github.com/ai-ecoverse/slicc-kernel) and [slicc-jsh](https://github.com/ai-ecoverse/slicc-jsh): the browser kernel ortllama runs in, and its `node`.
- [slicc-agent](https://github.com/ai-ecoverse/slicc-agent): the agent core that talks to ortllama from its worker.
- [pi-audio](https://github.com/ai-ecoverse/pi-audio): voice for pi agents, on ortllama's audio routes.
- [kev.js](https://github.com/ai-ecoverse/kev.js) and [jev-omni.js](https://github.com/ai-ecoverse/jev-omni.js): the decision models behind `/v1/systemone`.
- [models](https://github.com/ai-ecoverse/models): the recipes behind the ONNX exports ai-ecoverse publishes on [Hugging Face](https://huggingface.co/ai-ecoverse).
- [slicc-shared-web](https://github.com/ai-ecoverse/slicc-shared-web): shared lint, Renovate and CI.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime), [transformers.js](https://github.com/huggingface/transformers.js), [llama.cpp](https://github.com/ggml-org/llama.cpp) and [pi](https://github.com/earendil-works/pi): the runtimes, export layouts and reference client ortllama builds on.
- The models: [Ministral 3](https://huggingface.co/collections/mistralai/ministral-3), [Kev](https://github.com/jaredpalmer/kev), [Whisper](https://github.com/openai/whisper), [Silero VAD](https://github.com/snakers4/silero-vad), [Kokoro](https://github.com/hexgrad/kokoro), [Phonon](https://github.com/gradium-ai/xn-ptts), [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), [Underdog Bark 3.0](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0) and [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

## License

[Apache-2.0](LICENSE)
