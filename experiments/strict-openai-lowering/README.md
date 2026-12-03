# Strict HTTP lowering on a real SGLang CPU engine

This experiment records which worker endpoint handles an HTTP request when `sgl-router` runs with and without `--strict-openai-lowering`. The worker generated text with Qwen3 0.6B on two ARM64 CPU cores of a DGX Spark. All three runs used the same live worker. A loopback HTTP observer forwarded each request to that process and recorded the path and field names.

| HTTP request | Upstream | Candidate default | Candidate strict |
| --- | --- | --- | --- |
| `/v1/completions` | 200, `/generate` | 200, `/generate` | 200, `/generate` |
| `/v1/completions` with `return_cached_tokens_details` | 200, `/v1/completions` | 200, `/v1/completions` | 400, zero worker requests |
| `/v1/chat/completions` | 200, `/v1/chat/completions` | 200, `/v1/chat/completions` | 400, zero worker requests |
| `/v1/messages` | 200, `/v1/chat/completions` | 200, `/v1/chat/completions` | 400, zero worker requests |
| `/v1/responses` | 200, `/v1/chat/completions` | 200, `/v1/chat/completions` | 400, zero worker requests |
| Streaming `/v1/completions` | 200, `/generate` | 200, `/generate` | 200, `/generate` |

All three buffered completions generated the same text with greedy sampling. This checkpoint's chat renderer did not qualify for router-side lowering. Each strict rejection carried `openai_lowering_failed`. The router returns its own Messages or Responses representation after translating the request to Chat. The observer buffers worker responses, so the recording covers SSE content and routing only.

## Reproduce

1. Build the upstream and candidate `sgl-router` binaries with Rust 1.92.0 and `cargo build --locked --bin sgl-router` from `sgl-router/`. The upstream revision was `40357f9cf34511cd9a8e2f5cf4def4c0e650c960`. Put the binaries in `/lab/upstream-router` and `/lab/candidate-router` inside the CPU engine's container.
2. Use `lmsysorg/sglang:v1.0.0-arm64-cpu` at digest `sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8`. Mount the Qwen3 0.6B checkpoint at `/model` and make `/results` writable. Its `model.safetensors` SHA256 is `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`. [Checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
3. Set `SGLANG_USE_CPU_ENGINE=1` and bind the engine to two CPU cores. Run `/opt/.venv/bin/python -m sglang.launch_server --model-path /model --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 18710 --device cpu --dtype bfloat16 --disable-overlap-schedule --context-length 2048 --max-total-tokens 4096 --chunked-prefill-size 512 --max-running-requests 4`.
4. Run the Python program in the same network namespace as the engine. It starts a fresh router for each mode, compares worker traffic and checks the text from the buffered completions. [Runner](native-route-check.py) · [Recorded responses](routes.json)
