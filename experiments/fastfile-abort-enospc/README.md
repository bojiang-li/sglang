# FastFile after an atomic write fails

A 16 MiB private Linux tmpfs held the actual files. The configured FastFile cap was 8 MiB. In the first two cases a separate file allocated with `posix_fallocate` left exactly 5 MiB available. A 6 MiB FastFile write then encountered real `ENOSPC`. The last case injected an exception in the metadata cache after the normal successful rename. Each case used ordinary FastFile tensors, read and write calls, and a fresh namespace. The payloads at the published path were checked before issuing another write. These reads used ordinary file I/O so the cache could not repair its accounting through a successful FastFile read.

| Failure point | Published immediately after failure | Reported on main | Reported with fix | Actual after next 8 MiB write on main | Actual after next write with fix |
| --- | --- | --- | --- | --- | --- |
| Replacement of a 2 MiB page hits ENOSPC | 2 MiB old data | 0 | 2 MiB | 10 MiB | 8 MiB |
| First write of a new key hits ENOSPC | Absent | 0 | 0 | 8 MiB | 8 MiB |
| Metadata callback raises after replacing the 2 MiB page | 6 MiB new data | 0 | 6 MiB | 14 MiB | 8 MiB |

The tested upstream source is `6f21b20d0b9ca1bb2d30764f55954d5852b3014a`. The candidate is `5e219be23c3552de2c5705f03c20e1dd63ca8d13`. The FastFile store and LRU evictor were taken from these source trees. Surrounding runtime imports used the same sparse checkout at `514e49ec6decb345781e21d0b7d46e60b746b60b` for both runs. The final registered FastFile unit file passed 33 tests.

## Reproduce

Provide an SGLang checkout of the comparison revision and set `VARIANT` to `baseline` or `fixed`. The Docker container only needs a CPU. Docker's writable bind mount is limited to this experiment directory for saving the result. The data resides on the ephemeral tmpfs. The test uses Linux little-endian arm64.

```bash
export SGLANG_SRC=/path/to/sglang
export VARIANT=baseline
docker run --rm --network none --cpus 1 --memory 768m --memory-swap 768m \
  --tmpfs /case:rw,size=16m,mode=1777 -u "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONPATH=/src/python -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -v "$SGLANG_SRC:/src:ro" -v "$PWD:/lab" --entrypoint /opt/sglang/bin/python \
  nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26 \
  /lab/native.py "$VARIANT"
```
