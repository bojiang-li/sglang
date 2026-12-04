# Serving oversized HiCache filesystem prefixes on a DGX Spark

Two SGLang proposals handle a prefix longer than the host staging pool. A real Qwen3 0.6B BF16 writer generated two independent prompts through the native streaming `/generate` endpoint. It returned the reference numbers 3187 and 4926 and deposited 160 input pages (293,601,280 bytes) in HiCacheFile on local NVMe. Each reader started in its own container with a fresh device radix tree, a 4,096 token GPU pool, a 1,040 token host pool and the same original input files. All 160 file checksums matched before and after the reader runs. The engine used Python UnifiedTreeCore, Triton attention and PyTorch sampling.

| Source | Disk tokens on 513 token input | Disk tokens on 2,049 token input | Reader cgroup bytes read during long request | Client TTFT on long request |
| --- | ---: | ---: | ---: | ---: |
| #47621 parent `9fe1dbb8` | 512 | 0 | 0 | 0.226 s |
| #47621 `d288626c` | 512 | 928 | 106,430,464 | 0.462 s |
| #54882 parent `019002c4` | 512 | 0 | 0 | 0.230 s |
| #54882 `87fb245b` | 512 | 2,048 | 234,881,024 | 0.492 s |

Each long request was issued once, after the distinct short request had initialized the serving path. The first output event contained one generated token. All eight greedy tokens of both responses matched the cold writer across every reader. The source counters attributed zero input tokens to host and device caches. The long request had 2,048 complete cacheable tokens. The 928 token partial result exactly equals the page aligned read budget for this setup. Each cached token accounted for 114,688 bytes in the reader cgroup's read counters.

The responses show the smaller model recomputed the prefix faster than it could restore cold filesystem pages on this setup. The timings are individual observations on this model, prompt, drive and page geometry. The short requests were the first requests after deliberately skipping server warmup and include first use initialization.

## Canceling and admitting a queued restore on #54882

Two additional fresh `87fb245b` readers used a 64 MiB/s cgroup read limit on their NVMe device to observe progress in a live server. Each first completed the short prompt. Before submitting the long request, `mincore` confirmed zero of 71,680 experiment file pages resident. The long prompt had a different first token from both the short prompt and the independent decoding request below.

* With `wait_complete`, the client sent `/abort_request` after 147,587,072 bytes had been read, 2.161 seconds after submitting the long request. At that time the HTTP stream had delivered zero generated frames. The request finished with `Abort in waiting queue` and zero generated tokens. A cache flush succeeded. A new request for the same long prompt recovered all 2,048 storage tokens and returned the original eight token IDs. The JSON record is `abort-flow.json`.
* With `best_effort`, an unrelated request held the only running slot while the long request started reading from NVMe. The client released the slot after 147,587,072 bytes and 63 generated blocker tokens. Both requests were still live. The long request returned its first token after 2.427 seconds and matched all eight reference tokens. The response attributed 1,216 cached tokens to `device`, zero to `storage` and zero to `host`. The container had read 167,641,088 bytes by completion. A cache flush succeeded and the next short request also matched its eight reference tokens. See `best-flow.json`.

These public HTTP controls exercise request completion, cancellation and subsequent recovery. The byte threshold measures actual I/O progress. An internal CUDA event trace would be needed to determine exactly when individual transfers completed relative to admission.

## Data and versions

* The offline model was `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. The same token IDs were sent to every service with temperature zero, eight generated tokens and a cache page size of 16.
* The storage mode was `buffer_only` with `file`, `wait_complete`, `write_through`, `page_first_direct` layout and the direct I/O backend. Host to device ratio was 2 for the writer and 0.25 for the readers. Each container had its own IPC namespace and a 16 GiB memory limit.
* Each reader's directory held hard links to the writer's isolated input files. After the server became ready, `fsync` and `POSIX_FADV_DONTNEED` were applied only to those files. Linux `mincore` found zero of 71,680 four KiB file pages resident before issuing requests in all four readers. The two prompts shared no input page. No global page cache control was used.
* The November #47621 pair and December #54882 pair each used their own source parent. The older pair used the release image's kernel 0.4.10. The newer pair used its required official ARM64 kernel 0.4.11. The earlier sources used the configured served name `Qwen3-0.6B-dtype_bfloat16`. The newer sources used `Qwen3-0.6B` and added the BF16 dtype to the namespace themselves. Calling actual key construction on each source confirmed the same `_Qwen3-0.6B-dtype_bfloat16_0_1` suffix. The experiment did not rename or convert stored objects.
* The selected image and kernel checksum, compact client results and exact source commits are in `measurements.json`. `page-checksums.json` lists the expected input pages.

## Reproduction

On an ARM64 NVIDIA host with Docker, Git, Python 3.11 or later and a local model snapshot, run the following in the experiment directory. The launch script pins the release image by digest. It creates its own data and compiler cache under the experiment directory. Four CPU cores numbered 0 through 3 are used by the reader containers.

```bash
export QWEN_MODEL_PATH=/path/to/pinned/Qwen3-0.6B
bash prepare-source.sh
bash prepare-stream.sh
python3 prepare-kernel.py
export SGLANG_KERNEL_DIR="$PWD/kernel-0.4.11"
bash engine.sh prepare
bash matrix.sh
bash optional-stage.sh streamref
bash optional-stage.sh stream
export SGLANG_TEST_BLOCK_DEVICE=/dev/nvme0n1   # device backing the experiment directory
bash check-abort.sh
bash check-best.sh
```
