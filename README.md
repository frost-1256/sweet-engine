# sweet-engine

A lightweight, dependency-free CPU inference engine and **drop-in `llama-server` replacement** for Zenz (GPT-2 / Llama) Japanese kana-kanji conversion models, extracted from [Sweet IME](https://github.com/frost-1256/sweet-ime).

## Why?

Running small Japanese IME models (`zenz-v3`, `sweet-zenz`, `daifuku`, etc.) through full `llama.cpp` pulls in a large C++ build and GPU backend stack even when CPU inference already runs in ~15–50 ms. `sweet-engine` ships as a single small executable (`llama-server.exe` on Windows, `llama-server` ELF on Linux, Mach-O on macOS) with hand-tuned AVX-512 VNNI, AVX-VNNI, AVX2, and ARM NEON dotprod kernels.

## Supported Models & Formats

- **Architectures**: GPT-2 (including pruned FFN widths and trimmed `n_ctx`) and Llama (GQA + RoPE)
- **Model files**:
  - `.gguf` (GGUF v2/v3, native compressed `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `IQ4_XS` execution; also loads `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`)
  - Packed `.swz` (`SWZENZ01` / `SWZENZ02`)
  - Hugging Face model directories (`config.json` + `model.safetensors` + `vocab.json` + `merges.txt`)

## Quick Start

```sh
# Build release binary
cargo build --release

# Launch drop-in llama-server
./target/release/llama-server -m path/to/zenz-v3.1-small.gguf --host 127.0.0.1 --port 8080
```

Query with `/completion` (or OpenAI-compatible `/v1/completions`):

```sh
curl http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"\uee00コンニチハ\uee01","n_predict":32,"temperature":0.0,"cache_prompt":true}'
```

## Implemented `llama-server` Endpoints

| Endpoint | Notes |
|---|---|
| `GET /health` | `{"status":"ok"}` (unauthenticated) |
| `GET /v1/models`, `GET /models` | Model alias and metadata (`n_vocab`, `n_ctx_train`, `n_embd`, `n_layer`) |
| `GET /props` | Effective `n_ctx`, default generation parameters, `total_slots: 1` |
| `POST /tokenize` | Supports `add_special`, `parse_special`, `with_pieces` |
| `POST /detokenize` | Decodes token IDs to UTF-8 text |
| `POST /completion`, `POST /completions` | Supports string/token prompts, `n_predict`, `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `logit_bias` (array or map), `stop`, `seed`, `n_probs`, `cache_prompt`, and `stream: true` (SSE) |
| `POST /v1/completions` | OpenAI-compatible completions (non-streaming, `logprobs`, `logit_bias`, and SSE `[DONE]`) |
| `POST /v1/chat/completions`, `POST /chat/completions` | OpenAI-compatible chat completions (non-streaming and SSE `[DONE]`; passes single-user Zenz prompts verbatim, formats multi-turn chats as ChatML) |

HTTP/1.1 keep-alive is enabled by default for low per-request overhead.

## CLI Flags

Common `llama-server` flags are supported (`-m/--model`, `-a/--alias`, `--host`, `--port`, `-c/--ctx-size`, `-t/--threads`, `--cache-prompt`, `--no-cache-prompt`, `--api-key`, `--timeout`, `-v/--verbose`, `-q/--quiet/--log-disable`, plus `LLAMA_ARG_*` env vars). GPU/batching flags such as `-ngl`, `-np`, `-b`, `-fa`, `--no-webui`, and `--jinja` are accepted as compatibility no-ops so existing launcher scripts work unchanged.

## Limitations

- **Zenz / GPT-2 / Llama only**: unsupported GGUF architectures are rejected at startup.
- **CPU only**: GPU offloading is not implemented.
- **Single KV cache slot**: requests share one prefix-cached KV slot (ideal for low-latency incremental IME conversion).

## Workspace Layout

- `crates/core` (`sweet-engine-core`): reusable inference engine library (kernels, GGUF/SWZ/HF loader, BPE tokenizer, KV cache, sampler).
- `crates/llama-server`: `llama-server` CLI and HTTP/SSE server binary.

## License

MIT — see [LICENSE](LICENSE).
