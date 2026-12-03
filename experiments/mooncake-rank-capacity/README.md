# Mooncake capacity across four SGLang storage workers

A 64 MiB segment budget on the proposed change in [SGLang #46913](https://github.com/sgl-project/sglang/pull/46913) produced 64 MiB on the ordinary HiCache controller with TP4 and attention DP4. Two other supported layouts exceeded the requested total.

| Code | SGLang storage entry | Topology | Master total | Physical segments |
| --- | --- | --- | ---: | --- |
| Baseline | HiCache controller | TP4, DP4 | 256 MiB | 4 × 64 MiB |
| PR | HiCache controller | TP4 | 64 MiB | 4 × 16 MiB |
| PR | HiCache controller | TP4, DP4 | 64 MiB | 4 × 16 MiB |
| PR | HiCache controller | TP4, DP2, CP2 | 128 MiB | 4 × 32 MiB |
| PR | Mooncake direct linker | TP4, DP4 | 256 MiB | 4 × 64 MiB |
| Prototype | HiCache controller | TP4, DP2, CP2 | 64 MiB | 4 × 16 MiB |
| Prototype | Mooncake direct linker | TP4, DP4 | 64 MiB | 4 × 16 MiB |
| Prototype | HiCache controller | TP4, CP2 | 64 MiB | 4 × 16 MiB |
| Prototype | HiCache controller | TP2, DP2, PP2 | 64 MiB | 4 × 16 MiB |

DP in this table denotes attention DP inside the model TP group. Each run started a new Mooncake 0.3.14 TCP master and four independent Python processes. Each process published the real SGLang scheduler configuration through `ServerArgs`, `SpawnRanks` and `initialize_dp_attention_flags`. PyTorch Gloo provided the process groups. Once all four real `MooncakeStore` clients finished registering memory, rank zero wrote a small object and all four ranks read it back. The table uses the master's own Prometheus `master_total_capacity_bytes`. Each row also records four successful mount requests and the individual segment sizes. [Raw measurements](results/)

The HiCache controller ran its production storage configuration builder with a small pool layout descriptor. The direct linker constructed real SGLang DSA KV and indexer tensors on CPU, a paged allocator, request pool and its normal storage and I/O workers. Model forward and GPU kernels were outside this experiment. The four-rank world ran on one DGX Spark ARM64 host with an isolated loopback network, two CPU cores and a 5 GiB container cap.

The proposed controller denominator uses attention TP × attention DP × PP. In the mixed topology SGLang resolves attention TP to 1, so the denominator is 2 although four workers mount segments. The direct linker independently constructs its storage configuration and leaves its new `dp_size` at the default 1. The [prototype delta](physical.patch) passes physical model TP width for capacity accounting and preserves the existing attention rank and width used by the storage key format.

## Reproduction

Copy the scripts and patch into an empty directory. Set `QWEN_MODEL_PATH` to a local Qwen3-0.6B snapshot. Only its model configuration is used in this experiment. [Model revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```sh
git init -q src
git -C src fetch --no-tags --depth=2 --filter=blob:none https://github.com/yu-depend/sglang.git 16fc1ec44baf774e8e7eda3945d15749e5de68b5
git -C src sparse-checkout set python/sglang
git -C src checkout --detach 16fc1ec44baf774e8e7eda3945d15749e5de68b5
git -C src worktree add --detach ../base dfaca5681ddc20e31d50f2dfe5dfada269f12bbd
git -C src worktree add --detach ../physical 16fc1ec44baf774e8e7eda3945d15749e5de68b5
git -C physical apply ../physical.patch
bash run-arm.sh base dp4
bash run-arm.sh candidate tp4
bash run-arm.sh candidate dp4
bash run-arm.sh candidate dp2cp2
bash run-arm.sh candidate directdp4
bash run-arm.sh physical dp2cp2
bash run-arm.sh physical directdp4
bash run-arm.sh physical cp2
bash run-arm.sh physical dp2pp2
```

The NVIDIA ARM64 image digest is pinned in the runner. Its driver library is visible to the packaged Mooncake wheels and CUDA devices are hidden. The runner requires no model downloads once the model configuration and image are present.
