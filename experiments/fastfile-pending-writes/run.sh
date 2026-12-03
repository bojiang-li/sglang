#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_dir=${SGLANG_SRC:?Set SGLANG_SRC to the SGLang checkout described in README.md}
test "$(git -C "$source_dir" rev-parse HEAD)" = 514e49ec6decb345781e21d0b7d46e60b746b60b
docker run --rm --network none --cpus=.7 --memory=768m --memory-swap=768m \
    --tmpfs /case:rw,size=16m,mode=1777 -u "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONPATH=/src/python -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -v "$PWD:/lab" -v "$source_dir:/src:ro" --entrypoint /opt/sglang/bin/python \
    nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26 /lab/study.py
