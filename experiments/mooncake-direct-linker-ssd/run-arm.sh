#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
revision=$1
shape=$2
case "$revision" in base) tree=base;; candidate) tree=src;; physical) tree=physical;; latest) tree=latest;; ssd) tree=ssd;; *) exit 2;; esac
case "$shape" in tp4|dp4|cp2|dp2cp2|dp2pp2|directtp4|directdp4|directdp2|directdp2cp2) ;; *) exit 2;; esac
img=nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26
model="${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH to a local Qwen3 configuration directory}"
prefix=""
extra=()
if [[ -n "${CHECK_OBJECT_KEYS:-}" ]]; then prefix="keys-"; extra+=(-e CHECK_OBJECT_KEYS=1); fi
docker run --rm --name "sgl-rank-mooncake-$revision-$shape-dec03" --network none --cpuset-cpus=0,3 --memory=5g \
    --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e NVIDIA_DRIVER_CAPABILITIES=compute -e CUDA_VISIBLE_DEVICES= \
    -e SGLANG_USE_CPU_ENGINE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
    -e MC_FORCE_TCP=1 -e MC_TCP_BIND_ADDRESS=127.0.0.1 -e GLOO_SOCKET_IFNAME=lo \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HOME=/tmp -u "$(id -u):$(id -g)" \
    --shm-size=128m --tmpfs /tmp/sgl-private-rank-ssd:rw,size=256m,mode=1777 -v "$root:/lab" -v "$model:/model:ro" -e "PYTHONPATH=/lab/$tree/python:/lab" \
    "${extra[@]}" --entrypoint bash "$img" /lab/cluster.sh "$revision" "$shape" > "$root/$prefix$revision-$shape.log" 2>&1
