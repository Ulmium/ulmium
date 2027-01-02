# Changelog

## Unreleased

- LoRAs for FLUX.2 klein, Z-Image-Turbo and LTX-2.3: `--lora FILE[:STRENGTH]` for `ulmium image` and
  `ulmium video`, and `loras` in `ImageModel` and `VideoModel`. A LoRA made to follow a reference
  video, such as an IC-LoRA of LTX-2.3, gives a warning, as Ulmium cannot take that video yet.
- Changing images: `--image` for `ulmium image`, and `images` in `ImageModel.generate`. FLUX.2 klein
  looks at one or more images, and Z-Image-Turbo starts from one, with a `--strength`.
- Videos that start from an image: `--image` for `ulmium video`, and `image` in
  `VideoModel.generate`
- `ulmium serve` for image and video models: `/v1/images/generations`, `/v1/images/edits` and jobs
  at `/v1/videos`, in the shape of OpenAI's API
- FLUX.2 klein lets go of the memory for an image when it makes the next one.
- GGUF files of Llama, Mistral 7B and Small 3, Qwen2 to Qwen4, Gemma 3, Gemma 4 and gpt-oss, with
  weights of 2 to 8 bits. `ulmium serve unsloth/Qwen3-14B-GGUF:Q4_0` picks a file from a repository, and a path to a
  file works too.
- Gemma 4 12B runs.
- Gemma 3, Gemma 4, Mistral Small 3.1 and 3.2, and Qwen3.5 to Qwen4 answer questions about images,
  and Gemma 4 E2B, E4B and 12B also about sound, in `/v1/chat/completions` and with the new
  `LLM.chat`. With Mistral Small, whole answers about images were tested only with
  small random models.
- Images and sound work with GGUF files of these models too. What they need for that is in a file
  whose name starts with mmproj: next to the model, or named with `--mmproj`.
- `--image-tokens` sets how large images can be with Qwen and Mistral. With 0, no model takes images or sound,
  and the memory for that goes to text.
- Gemma 4 E2B and E4B. The layers without a KV cache of their own leave out all prompt
  tokens but the last.
- Messages with images, videos or sound that a model cannot use are now an error. Before, some chat
  templates left them out without a word.
- Pillow and python-multipart are new dependencies. They read images and uploads.
- Embeddings with BERT, RoBERTa and XLM-RoBERTa models, such as all-MiniLM, BGE and multilingual E5,
  and with EmbeddingGemma
- Reranking with Qwen3-Reranker, and with BERT and RoBERTa models such as bge-reranker-v2-m3, through
  `/v1/rerank` or `LLM.rerank`
- Chat and completion requests to a model that only makes embeddings get a clearer error.
- `completion_tokens` in the server's `usage` now includes the stop token that ends an answer, as
  with vLLM and mlx-lm.

## 0.2.0

More models, answers that follow a JSON schema, tool calls, and single answers of large Qwen models
that are 2 to 3 times as fast with a second model that guesses.

All speeds are from a Mac with an Apple M6 and 32 GB of memory.

**New models**

- gpt-oss-20b, with its experts in MXFP4
- Qwen4-35B-A3B, text only. Its lookup tables of 11.5 GB stay on the SSD.
- Qwen2 and Qwen2.5
- Mistral 7B. Mistral Small 3 should work too, but was tested only with small random models.

**Structured output and tool calls**

- `response_format` in the server and `schema` in `LLM.generate` make answers follow a JSON schema.
  With thinking models, this applies to the answer after the thinking.
- The server returns tool calls in the OpenAI format, for Qwen, Gemma 4, gpt-oss, Mistral and
  Llama 3. `tool_choice`, `strict` and `parallel_tool_calls` are enforced. In Llama 3, the last
  two need a `tool_choice` that asks for a call. The Mistral format was tested without a real model.
- `tools` with a model whose chat template does not know them is now an error.
- llguidance is a new dependency.

**Faster single answers**

- `--draft` takes a small model that guesses the next tokens while the large one checks them. With
  Qwen3-0.6B as the draft model, Qwen3-14B went from 18.5 to 40.0 tokens per second and Qwen3-32B
  from 8.2 to 18.1.
- `--draft` also takes a guesser that was trained for one model (DFlash 2). With
  `incoai/Qwen3.8-27B-DFlash2`, Qwen3.8-27B went from 9.7 to 28.5 tokens per second.
- In our tests, all 13 answers of each of these models were the same as without guesses.
- `--guesses` sets how many tokens to guess at a time. With a small draft model, 6 or 7 can be
  faster, but can change answers.
- Guessing works for one request at a time, and pauses while several run.

**Also new**

- Plain answers of Qwen3.8-27B can differ from those of 0.1.0 where two words are nearly tied,
  because small steps now round in another way.
- The thinking of Qwen4, gpt-oss and Gemma 4 (with `enable_thinking` on) stands between `<think>`
  and `</think>` in the text, as with earlier Qwen models.
- docs/benchmarks.md has speeds of gpt-oss, Mistral, Qwen2.5, Llama and Qwen4, and of answers with
  guesses.

## 0.1.0

The first release on PyPI.
