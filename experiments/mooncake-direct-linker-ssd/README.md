# Mooncake direct linker SSD directories across attention DP ranks

Four independently spawned SGLang processes registered CPU-resident DSA pools with a native Mooncake 0.3.14 master over TCP on one DGX Spark. Each process obtained its attention topology from SGLang scheduler runtime context and real PyTorch Gloo groups. The official ARM64 SGLang runtime digest is pinned in the launcher. Qwen3 configuration supplies model metadata. The test fills each pool with a deterministic byte pattern.

| Physical TP | Attention DP | Attention TP | Upstream storage coordinates (DP, TP) | Created directories with the fix |
| --- | --- | --- | --- | --- |
| 4 | 1 | 4 | (0,0), (0,1), (0,2), (0,3) | rank_0_0_0_0, rank_0_1_0_0, rank_0_2_0_0, rank_0_3_0_0 |
| 4 | 4 | 1 | (0,0) on all four workers | rank_0_0_0_0, rank_1_0_0_0, rank_2_0_0_0, rank_3_0_0_0 |
| 4 | 2 | 2 | (0,0), (0,1), (0,0), (0,1) | rank_0_0_0_0, rank_0_1_0_0, rank_1_0_0_0, rank_1_1_0_0 |

The fixed configurations initialize Mooncake's native file backend on an isolated 256 MiB tmpfs. The upstream DP arms collect storage coordinates with local offload disabled. The upstream TP-only control initializes four actual directories. These measurements establish directory identity. They do not measure SSD latency or backing-store throughput.

The mixed topology also writes a logical page through SGLang's native batch_set_v2 on each rank, zeros the two pool regions, and checks all 82,176 bytes per rank after batch_get_v2. Upstream and candidate produce the same physical keys for common-page, namely -model_common-page_cp0_pp0_k and -model_common-page_cp0_pp0_indexer. The TP-only candidate passes the same round trip. All four processes read an ordinary shared Mooncake object on every arm.

## Reproduce

Copy the four scripts from this directory into a new experiment directory. From that directory create source trees at the following two revisions. Set QWEN_MODEL_PATH to the local directory containing a Qwen3 model configuration. The container uses host CPU cores 0 and 3, loopback networking and up to 5 GiB of RAM.

```bash
git init latest
git -C latest remote add origin https://github.com/sgl-project/sglang.git
git -C latest fetch --depth=1 origin 21b83e264aa2064ad4110b571a31c4bb376dc569
git -C latest checkout --detach FETCH_HEAD
git -C latest fetch --depth=1 https://github.com/bojiang-li/sglang.git cb3f6feeaad9e31e4b6c740d080ca45789230b71
git -C latest worktree add --detach ../ssd cb3f6feeaad9e31e4b6c740d080ca45789230b71
bash run-arm.sh latest directtp4
bash run-arm.sh latest directdp4
bash run-arm.sh ssd directdp4
bash run-arm.sh ssd directdp2
CHECK_OBJECT_KEYS=1 bash run-arm.sh latest directdp2
CHECK_OBJECT_KEYS=1 bash run-arm.sh ssd directdp2
CHECK_OBJECT_KEYS=1 bash run-arm.sh ssd directtp4
```

Each JSON file records the rank coordinates, shared-object result and actual directory names where offload was enabled. The files with the keys prefix include the typed component names and byte counts.
