# SGLang single-worker HTTP to native gRPC

A real Qwen3-0.6B worker ran on two ARM64 CPU cores on a DGX Spark. A buffered HTTP completion produced its first gRPC frame in 0.482 s and its complete JSON reply in 3.698 s. The experimental frontend uses the single-engine build of sgl-router. It always requests a native stream for locally lowered HTTP input and rebuilds the HTTP response from those frames. [Prototype diff](https://github.com/bojiang-li/sglang/compare/5d68978a6e6621ddbd81e6aa740543ef6c075645...1bc8aca72a8a6657bfec48c1e0ff44cdce542458)

## Gateway and worker

| Path and input | Observation |
| --- | --- |
| Direct native Generate, 24 tokens | Buffered mode returned one frame at 12.165 s. Streaming returned 24 frames from 0.494 to 11.263 s. Greedy output text and token IDs matched. |
| Maintainer single-engine build, native gRPC client | Five generated tokens traversed the native RPC. |
| Same build, HTTP completion | The worker received HTTP POST /generate. The HTTP client received 404 when the experiment relay disabled that route. |
| Experimental build, buffered HTTP with worker HTTP generation disabled | The relay recorded a native Generate carrying token IDs and stream=true. It saw eight frames. The complete text, token count and stop reason matched the normal HTTP path. |
| Experimental build, HTTP SSE | First payload at 0.479 s. The final text matched buffered output. |
| Disconnect a streaming or buffered HTTP client after first frame | The original 96-token stream ended after one frame in both cases. The only scheduler slot served a new two-token request in 1.895 s and 1.930 s respectively. |
| Inject a gRPC UNAVAILABLE before a worker frame | The HTTP client received 502 and upstream_grpc_status. |
| Inject UNAVAILABLE or clean EOF after two real worker frames | Buffered HTTP returned 502. Started HTTP SSE ended without a successful completion marker. |

The relay ran in the same private network namespace as the two services. It forwarded real model traffic, recorded timestamps and generated the explicitly marked fault cases. The timings characterize individual runs on this CPU allocation. [Direct measurements](results/native-direct.json) · [Original router](results/fixed-router.json) · [Experimental router](results/candidate-router.json)

## Response assembly

I compared the maintained frontend's HTTP worker responses to the same model's gRPC output with cumulative and incremental worker settings. The cases covered prompt token arrays, string batches, returned token IDs, prompt echo, logprobs, SSE usage, batch SSE, stop sequences and two rejected inputs. Comparisons omit generated response IDs, creation time and cache history, and compare logprobs to three decimal places.

The first incremental adapter lost prompt logprobs after the first frame. The HTTP reference returned 17 prompt entries and 4 completion entries. The first draft returned only the 4 completion entries. Preserving prefill-only fields restored all 21. The Rust worker rejected parallel sampling with n=2 on both paths, and the zero-token echo request followed the existing HTTP fallback. The generated model output in this experiment covers the Completions API. Other HTTP routes use their existing lowering eligibility. The prototype forwards request and tracing headers. Its internal engine request ID remains independently generated.

The complete single-engine Rust library suite passed 510 tests. Formatting and Clippy passed with warnings treated as errors. [Cumulative cases](results/matrix-cumulative.json) · [Initial incremental cases](results/matrix-incremental.json) · [Corrected incremental case](results/incremental-echo-retest.json)

## Actual llm-d Coordinator

An unmodified Coordinator at def8a735 ran its decode-only pipeline with kv-sglang. Its upstream was the SGLang Rust worker. A small HTTP metadata adapter exposed the worker's model and server information for frontend startup and advertised the Coordinator port. Native generation traveled directly through Go and tonic.

| Client request | Coordinator TTFT metric | Client completion |
| --- | ---: | ---: |
| Native gRPC with stream=false, seven tokens | No sample | 3.214 s |
| Native gRPC with stream=true, seven tokens | 0.441 s | 3.034 s |
| Buffered HTTP through the experimental frontend, ten tokens | 0.438 s | 4.284 s |
| HTTP SSE through the same frontend, ten tokens | 0.442 s | 4.219 s |

In a separate run, a grpcio 1.86.0 service on the worker side forwarded native requests to the same model. The original Coordinator received UNAVAILABLE before the grpcio handler saw a call. Adding the required TE trailers request header let five real generated tokens pass through grpcio. The same binary also returned five tokens on the direct tonic path. In the full HTTP frontend, Coordinator, grpcio and real-worker path, disconnecting after the first frame ended the observed worker stream in 7.82 ms and the next request succeeded. [Coordinator measurements](results/real-llmd.json) · [Header control](results/llmd-te-ab.json) · [Upstream header requirement](https://github.com/grpc/grpc/blob/master/doc/PROTOCOL-HTTP2.md#requests)

## Render fingerprint rollout

I also ran the exact worker implementation from SGLang PR 52594 on the real Qwen checkpoint. With the same image, weights, CPU cores and original configuration, I changed only the maximum context length from 2048 to 1536. Each startup used native gRPC, metrics and on-fingerprint-mismatch=reject.

| Worker context | Supplied deployment digest | Result |
| --- | --- | --- |
| 2048 | Current 2048 digest | Four generated tokens |
| 1536 | Current 1536 digest | Four generated tokens |
| 1536 | Previous 2048 digest | FAILED_PRECONDITION in 3.89 ms, zero frames, zero change in generation token and request counters |
| 1536 | Current 1536 digest after the rejection | Four generated tokens |

The standard status details decoded to google.rpc.ErrorInfo with reason RENDER_FINGERPRINT_MISMATCH and domain sglang.api.v1. The separate frontend adapter inherited HTTP 400 from its base when the relay supplied its previous deployment digest. [Worker source](https://github.com/sgl-project/sglang/pull/52594) · [2048 context](results/fingerprint-2048.json) · [1536 context](results/fingerprint-1536.json) · [HTTP mapping](results/fingerprint-http.json)

## Reproduction

The checkpoint is Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca. The model.safetensors SHA-256 is f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b. The scripts build the ARM64 native extension from the same release source as the CPU image because the image lacks the bundled extension. Builds require a Linux ARM64 Docker host with room for the compiler and Go caches. Set MODEL to the local snapshot and LAB to a new experiment directory on that host. [Checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```sh
bash prepare.sh "$LAB"
bash launch.sh "$LAB" "$MODEL" cumulative
docker exec sgl-loopback-cumulative /opt/.venv/bin/python /lab/native.py
docker exec sgl-loopback-cumulative /opt/.venv/bin/python /lab/gateway.py fixed-router
docker exec sgl-loopback-cumulative /opt/.venv/bin/python /lab/gateway.py candidate-router
docker exec sgl-loopback-cumulative /opt/.venv/bin/python /lab/matrix.py cumulative
docker stop sgl-loopback-cumulative
bash launch.sh "$LAB" "$MODEL" incremental
docker exec sgl-loopback-incremental /opt/.venv/bin/python /lab/matrix.py incremental
docker exec sgl-loopback-incremental /opt/.venv/bin/python /lab/incremental-check.py
docker exec sgl-loopback-incremental /opt/.venv/bin/python /lab/coordinator.py
docker exec sgl-loopback-incremental /opt/.venv/bin/python /lab/llmd-client-te.py
docker stop sgl-loopback-incremental
```

The second fingerprint run reads the first deployment's digest from the results directory.

```sh
bash launch.sh "$LAB" "$MODEL" fingerprint2048
docker exec sgl-loopback-fingerprint2048 /opt/.venv/bin/python /lab/fingerprint-audit.py 2048
docker stop sgl-loopback-fingerprint2048
bash launch.sh "$LAB" "$MODEL" fingerprint1536
docker exec sgl-loopback-fingerprint1536 /opt/.venv/bin/python /lab/fingerprint-audit.py 1536
docker exec sgl-loopback-fingerprint1536 /opt/.venv/bin/python /lab/fingerprint-edge.py
docker stop sgl-loopback-fingerprint1536
```
