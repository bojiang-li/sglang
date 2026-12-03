# Queued Mooncake KV promotion and fallback on local NVMe

These four runs use SGLang's scheduler enqueue hook, real requests, UnifiedRadixCache, the production direct linker, registered CPU DSA KV and indexer pools, and Mooncake 0.3.14 on a single DGX Spark. An isolated master and native client run over loopback TCP with a 32 MiB DRAM segment, one local NVMe directory, and no DFS. Normal writes drive eviction. Raw native replica descriptors distinguish complete local disk and memory objects for each selected request. The payload is a deterministic byte pattern across eight layers. The Qwen3 configuration only initializes runtime metadata.

| Source | Native SSD prefetch | Admission with six local disk objects | Eight-layer read after admission |
| --- | --- | --- | --- |
| PR #49696 at `11081309` | Enabled | Admitted after the six objects reached DRAM | 1,972,224 bytes verified with a typed KV/indexer read |
| Same PR | Disabled | Still pending after 247 scheduler checks over 1.50 s | Request released at the end of the observation |
| Proposed fix at `4b706f8f` | Disabled | Admitted in the enqueue tick, six objects still on local disk | 1,972,224 exact bytes, two native offload RPC reads |
| Same fix | Enabled | Admitted after the six objects reached DRAM | 1,972,224 exact bytes, zero native offload RPC reads in the layer loader |

The mixed request started with five disk-only objects and one memory object in each run. With prefetch disabled on the original PR it stayed queued for 245 checks. With the fix it used the same working layer-wise fallback. The enabled controls also exercise a request canceled while pending, its replacement attempt, and a subsequent warm request. At all admission polls, all 512 CPU device-pool slots stayed available, the protected token count and prefetch slot count stayed at zero, and the engine had no host pool. Both pending-request maps were empty at the end. These are functional controls on one host. Poll iterations and elapsed times include Python scheduling and a deliberate five-millisecond interval.

The focused regression fails at the original PR head with PENDING instead of READY. The direct-linker, SSD path, unified linker and external factory suites on the fix produced 80 passed, 24 skipped and 81 subtests passed.

[Original PR](https://github.com/sgl-project/sglang/pull/49696) · [Proposed fix](https://github.com/bojiang-li/sglang/compare/11081309e181089e1928371f3b193bf6741a8752...4b706f8fa5331c877f01b5597614558cef511ad7)

## Reproduce

Copy this directory onto the filesystem that should hold the unique per-run NVMe directories. Set QWEN_MODEL_PATH to a local Qwen3 model configuration directory. The launcher uses two CPU cores, CPU-resident pools, a 3 GiB container limit, and an isolated loopback network.

```bash
git init src
git -C src fetch --depth=1 https://github.com/sgl-project/sglang.git refs/pull/49696/head
git -C src checkout --detach 11081309e181089e1928371f3b193bf6741a8752
git -C src fetch --depth=1 https://github.com/bojiang-li/sglang.git 4b706f8fa5331c877f01b5597614558cef511ad7
git -C src worktree add --detach ../fixed 4b706f8fa5331c877f01b5597614558cef511ad7
bash launch.sh nvme
bash launch.sh disabled
bash launch.sh fixed
bash launch.sh ready
```

Each raw JSON file includes native per-object states, admission checks, allocation counts, master counter changes, local file sizes, cancellation and readback results.
