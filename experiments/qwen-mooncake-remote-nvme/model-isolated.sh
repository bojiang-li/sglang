#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd)
disk=$(mktemp -d "$root/isolated-model.XXXXXX")
tag=${disk##*.}
keeper="sgl-kv-holder-$tag"
engine1="sgl-kv-writer-$tag"
engine2="sgl-kv-reader-$tag"
img=lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8
model="${QWEN_MODEL_PATH:?Set the directory containing the local Qwen checkpoint}"
common=(--cpuset-cpus=1,2 --init --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e NVIDIA_DRIVER_CAPABILITIES=compute -e CUDA_VISIBLE_DEVICES=
  -e PYTHONPATH=/src/python:/packages -e LD_LIBRARY_PATH=/packages/system -e MC_FORCE_TCP=1 -e MC_TCP_BIND_ADDRESS=127.0.0.1
  -e SGLANG_USE_CPU_ENGINE=1 -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python -e SGLANG_CPU_OMP_THREADS_BIND=1,2
  -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e GLOO_SOCKET_IFNAME=lo -e TOKENIZERS_PARALLELISM=false
  -e MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=2 -e MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT=4
  -e MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES=12582912 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -v "$root/torch-cache:/torch-cache" -v "$root/runtime-packages/bin/ninja:/usr/local/bin/ninja:ro"
  -e TORCH_EXTENSIONS_DIR=/torch-cache -e MAX_JOBS=2 -e CPATH=/packages/dev/include -e LIBRARY_PATH=/packages/dev/lib
  -v "$root/model-stack:/src:ro" -v "$root/runtime-packages:/packages:ro" -v "$root/scripts:/lab:ro"
  -v "$model:/model:ro" -v "$disk:/data" --entrypoint /opt/.venv/bin/python)
cleanup(){
  for n in "$engine2" "$engine1" "$keeper"; do
    if docker inspect "$n" >/dev/null 2>&1; then
      docker logs "$n" > "$disk/$n.log" 2>&1 || true
      docker stop -t 12 "$n" >/dev/null 2>&1 || true
    fi
  done
}
trap cleanup EXIT
docker run --rm "${common[@]}" --network none --memory=2g "$img" /lab/model-prompt.py
docker run -d --rm "${common[@]}" --name "$keeper" --network none --memory=768m --shm-size=96m "$img" /lab/model-stage.py keeper > "$disk/keeper.id"
for i in {1..100}; do
    if [[ -e "$disk/provider.ready" ]]; then break; fi
    if [[ $(docker inspect "$keeper" --format '{{.State.Running}}') != true ]]; then exit 3; fi
    sleep .2
done
test -e "$disk/provider.ready"
for role in first second; do
    if [[ "$role" == first ]]; then name=$engine1; else name=$engine2; fi
    cid=$(docker run -d --rm "${common[@]}" --name "$name" --network "container:$keeper" --memory=5376m --shm-size=768m "$img" /lab/model-stage.py engine)
    host_pid=$(docker inspect "$name" --format '{{.State.Pid}}')
    docker exec "$keeper" /opt/.venv/bin/python /lab/model-stage.py "$role" "$host_pid" "$cid"
    docker logs "$name" > "$disk/$role-server.log" 2>&1
    docker stop -t 20 "$name" > "$disk/$role-stopped.txt"
    if [[ "$role" == first ]]; then
        docker exec "$keeper" /opt/.venv/bin/python /lab/model-stage.py age
    fi
done
cp "$disk/results.json" "$root/isolated-model-results.json"
