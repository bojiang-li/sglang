#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd)
: "${HOLDER_IP:?}" "${ENGINE_IP:?}"
case "$1" in
setup)
  disk=$(mktemp -d "$root/cross-model.XXXXXX")
  printf '%s\n' "$disk" >"$root/cross.path"
  cp "$root/prompt.json" "$disk/"
  exit 0;;
esac
disk=$(cat "$root/cross.path")
action=$1
role=$2
case "$role" in writer|reader) ;; *) exit 2;; esac
name="sgl-cross-nvme-$role-${disk##*.}"
img=lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8
model="${QWEN_MODEL_PATH:?Set the directory containing the local Qwen checkpoint}"
case "$action" in
start)
  cid=$(docker run -d --rm --cpuset-cpus=1,2 --memory=5376m --shm-size=768m --init --name "$name" --network "${LAB_NETWORK:?Set a private Docker network on this host}" --ip "$ENGINE_IP" \
    --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e NVIDIA_DRIVER_CAPABILITIES=compute -e CUDA_VISIBLE_DEVICES= \
    -e ENGINE_IP -e HOLDER_IP -e MC_FORCE_TCP=1 -e "MC_TCP_BIND_ADDRESS=$ENGINE_IP" -e SGLANG_USE_CPU_ENGINE=1 \
    -e PYTHONPATH=/src/python:/packages -e LD_LIBRARY_PATH=/packages/system -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
    -e SGLANG_CPU_OMP_THREADS_BIND=1,2 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e GLOO_SOCKET_IFNAME=lo \
    -e TOKENIZERS_PARALLELISM=false -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v "$root/torch-cache:/torch-cache" -v "$root/runtime-packages/bin/ninja:/usr/local/bin/ninja:ro" \
    -e TORCH_EXTENSIONS_DIR=/torch-cache -e MAX_JOBS=2 -e CPATH=/packages/dev/include -e LIBRARY_PATH=/packages/dev/lib \
    -v "$root/model-stack:/src:ro" -v "$root/runtime-packages:/packages:ro" -v "$root/scripts:/lab:ro" \
    -v "$model:/model:ro" -v "$disk:/data" --entrypoint /opt/.venv/bin/python "$img" /lab/model-remote.py engine "$role")
  printf '%s\n' "$cid" >"$disk/$role.id"
  docker logs -f "$cid" >"$disk/$role-live.log" 2>&1 &
  logs_pid=$!
  docker exec "$cid" /opt/.venv/bin/python /lab/model-remote.py health "$role"
  kill "$logs_pid" 2>/dev/null || true;;
query)
  cid=$(cat "$disk/$role.id")
  pid=$(docker inspect "$cid" --format '{{.State.Pid}}')
  docker exec "$cid" /opt/.venv/bin/python /lab/model-remote.py query "$role" "$pid" "$cid";;
stop)
  cid=$(cat "$disk/$role.id")
  if docker inspect "$cid" >/dev/null 2>&1; then
    docker logs "$cid" > "$disk/$role-server.log" 2>&1
    docker stop -t 18 "$cid" >"$disk/$role-stopped.txt"
  fi;;
*) exit 2;;
esac
