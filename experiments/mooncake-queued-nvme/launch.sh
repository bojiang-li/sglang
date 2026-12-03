#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
arm=${1:?arm}
root=$(pwd)
case "$arm" in provision|enabled|nvme|disabled|timeout|dual|ready|fixed) ;; *) exit 2;; esac
tree=src
if [[ "$arm" == fixed || "$arm" == ready ]]; then tree=fixed; fi
disk=$(mktemp -d "$root/nvme-$arm.XXXXXX")
model="${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH to a local Qwen3 configuration directory}"
image=nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26
docker run --rm --name "sgl-queued-nvme-$arm-dec03" --network none --cpuset-cpus=0,3 --memory=3g \
  --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e NVIDIA_DRIVER_CAPABILITIES=compute -e CUDA_VISIBLE_DEVICES= \
  -e SGLANG_USE_CPU_ENGINE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_NUM_THREADS=1 \
  -e MC_FORCE_TCP=1 -e MC_TCP_BIND_ADDRESS=127.0.0.1 -e GLOO_SOCKET_IFNAME=lo \
  -e MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=2 -e MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT=10 \
  -e MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES=10485760 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e HOME=/tmp -u "$(id -u):$(id -g)" --shm-size=128m \
  -v "$root/$tree:/src:ro" -v "$root/scripts:/lab:ro" -v "$disk:/nvme" -v "$model:/model:ro" \
  -e PYTHONPATH=/src/python:/lab --entrypoint bash "$image" /lab/start.sh "$arm" > "$root/$arm.log" 2>&1
test ! -f "$disk/result.json" || cp "$disk/result.json" "$root/$arm.json"
