# Complete Qwen KV round trips through SGLang and two Mooncake releases

These checks cover normal stored objects and ordinary missing keys in [SGLang #50582](https://github.com/sgl-project/sglang/pull/50582). The baseline was `bc9968e1bd53f7b8538bd3185770a3cb32af7a33` and the proposed receipt checks were `cba90cf33ed63e51f080bd0d0a9578fafe5c6ce8`. Both versions passed. This experiment used complete objects exclusively. It does not evaluate interrupted writes or transfer performance.

## What ran

A Qwen3-0.6B BF16 CPU forward produced the key and value tensors for 23 prompt tokens across all 28 layers. An isolated Mooncake master, storage segment owner, writer and readers ran as distinct processes. The writer exited before each reader started. TCP traffic used the private loopback interface and standard CPU buffers. All model weights were local. [Qwen3-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

| Storage and interface | Objects | Per-object byte receipt | Verified bytes |
| --- | ---: | ---: | ---: |
| Mooncake 0.3.11.post1 and 0.3.14, ordinary K and V | 56 | 47,104 | 2,637,824 |
| Both versions, one K/V pair in two buffers per object | 28 | 94,208 | 2,637,824 |

Both SGLang revisions returned the expected results through the backend's real single-key and raw batch methods. Each fresh reader received the full reference digest. With an absent key inserted into an otherwise present list, the legacy batch API counted the contiguous prefix up to the missing pair. The packed objects exercise the driver's scatter/gather receipt convention.

Mooncake 0.3.14 also ran the native `MHATokenToKVPoolHost` with `page_first_direct`, a 16 MiB rank allocation budget and 8 tokens per page. The v1 anchor and v2 draft MHA storage interfaces separately carried the same real Qwen values. Both returned three hits on complete pages and `[true, false, true]` when the middle key was absent. The test exercises storage for a draft pool and uses no speculative scheduler.

A new Qwen CPU process consumed the restored 0.3.11 single-buffer cache. A separate new process consumed the 0.3.14 packed cache. Each predicted token 576 and its full logits vector had a maximum absolute difference of zero against the full reference forward. The concatenated cache SHA256 was `c725518f818628af6884698d58c90e34a04347466233a4ccf629c8c7ac94b204`. See [machine-readable results](results/).

## Reproduction

The experiment ran on a DGX Spark ARM64 host with Docker and the NVIDIA container runtime. CUDA devices were hidden. The runtime supplies the driver library required by the installed Mooncake wheels. Each service used two CPU cores and a 4 GiB memory cap. Each Qwen forward used two cores and a 5 GiB cap. The image digests are pinned in the runner.

Copy the scripts in this directory to an empty working directory and run the following from there. Set `QWEN_MODEL_PATH` to the local pinned model snapshot.

```sh
git init -q sglang
git -C sglang fetch --no-tags --depth=2 --filter=blob:none https://github.com/YaoleWu/sglang.git cba90cf33ed63e51f080bd0d0a9578fafe5c6ce8
git -C sglang sparse-checkout set python/sglang
git -C sglang checkout -q --detach cba90cf33ed63e51f080bd0d0a9578fafe5c6ce8
git -C sglang show HEAD^:python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py > upstream_store.py
bash run.sh
```
