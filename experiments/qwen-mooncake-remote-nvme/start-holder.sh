#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd)
disk=$(mktemp -d "$root/cross.XXXXXX")
printf '%s\n' "$disk" > "$root/run.path"
name=sgl-remote-nvme-holder-${disk##*.}
img=vllm/vllm-openai@sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16
: "${HOLDER_IP:?Private fabric address required}"
docker run --rm -d --init --cpuset-cpus=3 --cpus=1 --memory=768m --shm-size=96m \
  --name "$name" --network "${LAB_NETWORK:?Set a private Docker network on this host}" --ip "$HOLDER_IP" -e HOLDER_IP -e CUDA_VISIBLE_DEVICES= \
  -e MC_FORCE_TCP=1 -e "MC_TCP_BIND_ADDRESS=$HOLDER_IP" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=2 -e MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT=4 \
  -e MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES=12582912 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v /lib/aarch64-linux-gnu/libcuda.so.1:/usr/lib/aarch64-linux-gnu/libcuda.so.1:ro \
  -v "$root:/lab:ro" -v "$disk:/data" --entrypoint python3 "$img" /lab/holder.py >"$disk/holder.id"
for i in {1..100}; do
    if [[ -f "$disk/holder.ready" ]]; then cat "$disk/holder.ready"; exit 0; fi
    if [[ $(docker inspect "$name" --format '{{.State.Running}}') != true ]]; then exit 3; fi
    sleep .2
done
exit 2
