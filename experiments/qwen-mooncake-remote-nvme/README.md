# Qwen reads its KV cache from a fresh SGLang container

A new Qwen3 serving container reused 128 of 129 input tokens in both a single-host test and a two-host test. Both readers had empty device and host caches. The second test put the Mooncake master, the only registered memory segment and its NVMe on a different physical DGX Spark. Both tests used actual model weights and the native Mooncake 0.3.14 store.

| Observation | Single Spark | Two Sparks |
| --- | ---: | ---: |
| Native SSD prefetch at the reader | Disabled | Enabled |
| Admission policy | wait_complete | timeout (2 seconds plus 0.25 seconds per 1,024 tokens) |
| Generated KV pages still present after writer exited | 8/8 | 8/8 |
| Pages present only on NVMe before the first reader request | 3/8 | 7/8 |
| Fresh reader's cached tokens (device / host / storage) | 0 / 0 / 128 | 0 / 0 / 128 |
| Layer-wise linker load tokens | 128 | 128 |
| Generated token IDs identical to the corresponding cold writer | 8/8 | 8/8 |

On the two-host run, the holder's completed-promotion count increased from 0 to 7 and its promoted bytes from 0 to 12,845,056. After the request, all eight stored model pages had a complete memory replica. The holder interface transmitted another 14,756,768 bytes during that interval, including protocol traffic. Filler traffic stayed on the holder. Its receive and transmit byte counters were both unchanged between the after-writer and after-pressure samples. The native DFS capacity was zero.

This tests a combination of proposed changes. The source tree starts with [the optional-prefetch guard](https://github.com/bojiang-li/sglang/commit/4b706f8fa5331c877f01b5597614558cef511ad7) on [the queued-promotion PR](https://github.com/sgl-project/sglang/pull/49696). To exercise Qwen's plain MHA pool, the experiment adds the dispatcher and the pool builder from [Chang-Yang-YC's PR](https://github.com/sgl-project/sglang/pull/49713) at `35d15eea5f773283b76c1bc91218917c96c41116`. The [58-line patch](model-layout-tested.diff) records the exact two-file delta applied to the fresh source tree.

## Measurements

The two requests in each test used [the same 129 token IDs](prompt.json), a page size of 16, greedy decoding and eight output tokens. The native holder tracked all eight named page keys. The writer container exited before local pressure evicted some pages from its 48 MiB DRAM segment. The reader container started with its own IPC namespace. On the two-host reader, the local segment size was zero and the worker used TCP over an isolated private fabric. The master had automatic promotion on ordinary hits disabled.

The checkpoint was [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), revision `c1899de289a04d12100db370d81485cdf75e47ca`. The verified safetensors SHA256 was `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`. Both CPU runs returned the same eight IDs, `576, 2038, 5326, 389, 279, 6303, 6006, 374`. This short completion checks equivalence. Each configuration ran once and used a different admission policy and placement, so the timings do not establish a performance comparison. This evidence covers CPU inference, BF16 MHA and TCP.

The [single-host record](records/single-host.json) includes the full before/after replica descriptions and linker metrics. The [two-host record](records/two-host.json) contains the engine responses and counters. The holder samples show the state [after writer exit](records/after-writer.json), [after local pressure](records/after-local-pressure.json), [before the reader request](records/pre-reader.json) and [after the reader request](records/post-reader.json). The client PID and container ID are represented by inequality checks in the public records. The recorded directory size includes filler objects.

## Reproduce

Both hosts ran Linux aarch64 with Docker. The engine used `lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8`. The test used the Python 3.12 native 0.3.14 package from the pinned NVIDIA SGLang runtime in `provision-model-runtime.sh`. The CPU image requires Ninja and OpenSSL headers to build its native page hash. The launchers use the NVIDIA container runtime for shared libraries with GPU visibility disabled. Hardware testing used physical NVMe for the experiment directory. Launchers assume CPUs 0 to 3 exist and assign only CPUs 1 and 2 to inference.

1. On the serving host, check out this evidence directory in a writable location on physical NVMe. Create `model-stack` beside the scripts as a worktree of `bojiang-li/sglang` at `4b706f8fa5331c877f01b5597614558cef511ad7`. From inside `model-stack`, run `git apply ../model-layout-tested.diff`.
2. Set `QWEN_MODEL_PATH` to the local directory containing the pinned checkpoint. From this directory run `bash provision-model-runtime.sh` and `bash prepare-hash-tools.sh`. The latter collects Ninja and OpenSSL from an isolated image. Keep the parent directory and all experiment outputs writable by the container user.
3. For the single-host run, execute `bash model-isolated.sh`. It launches a private loopback keeper, starts a writer, stops it, checks persistence, establishes partially disk-only state and starts an independent reader. It writes `isolated-model-results.json`.
4. For the two-host run, put this same evidence directory on the holder's local NVMe. On each host set `LAB_NETWORK` to an existing isolated Docker network that can reach its peer. Set `HOLDER_IP` and `ENGINE_IP` to unused addresses on that network. The tested fabric used IPvlan L2 and had no published ports. The engine's HTTP API binds only to loopback.
5. On the holder run `bash start-holder.sh`. On the engine host run `bash remote-engine.sh setup`, followed by `bash remote-engine.sh start writer`, `bash remote-engine.sh query writer` and `bash remote-engine.sh stop writer`.
6. On the holder set `run=$(cat run.path)`. Run `python3 send-command.py "$run" sample after-writer`, then `python3 send-command.py "$run" age after-local-pressure`. Confirm all eight pages are present and at least one complete page is present only on disk.
7. On the engine host run `bash remote-engine.sh start reader`. On the holder run `python3 send-command.py "$run" sample pre-reader`. On the engine host run `bash remote-engine.sh query reader`. On the holder run `python3 send-command.py "$run" sample post-reader`. The reader checks cache attribution and token equality.
8. Run `bash remote-engine.sh stop reader` on the engine host and `python3 send-command.py "$run" stop final` on the holder. Each host stores its experiment files in a fresh directory identified by `cross.path` or `run.path`.
