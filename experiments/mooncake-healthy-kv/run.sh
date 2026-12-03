#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
qwen_img=vllm/vllm-openai-cpu@sha256:55e3a9470a5f3cc35505bba441bff8984ac605949a11b96790140160186ba455
model=${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH to the local Qwen3-0.6B snapshot}
qwen=(--rm --cpuset-cpus=1,2 --memory=5g --network none --shm-size=256m
    -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e OMP_NUM_THREADS=2
    -v "$root:/job" -v "$model:/model:ro" --entrypoint python3 "$qwen_img" /job/qwen.py)
docker run "${qwen[@]}" create > generate.log 2>&1
old_img=nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:540b87e820fd65240d420e0111c895927c4f92b509f12af76ceaa50f1a9bc8d6
new_img=vllm/vllm-openai@sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16
for release in 0.3.11.post1 0.3.14 native-pool; do
    image="$old_img"
    extra=()
    [[ "$release" == 0.3.11.post1 ]] || image="$new_img"
    [[ "$release" != native-pool ]] || extra+=(-e NATIVE_POOL=1)
    docker run --rm --name "sgl-complete-kv-${release//./}-dec03" --network none --cpuset-cpus=0,3 --memory=4g --shm-size=128m \
        --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e NVIDIA_DRIVER_CAPABILITIES=compute -e CUDA_VISIBLE_DEVICES= \
        -e SGLANG_USE_CPU_ENGINE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MC_FORCE_TCP=1 -e MC_TCP_BIND_ADDRESS=127.0.0.1 \
        -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/job/sglang/python:/job -v "$root:/job" -w /job "${extra[@]}" \
        --entrypoint bash "$image" /job/cluster.sh > "$release.log" 2>&1
done
# One cold model process per storage release, with independent native/batched layouts.
docker run "${qwen[@]}" 0.3.11.post1-candidate-flat.bin > logits-old.log 2>&1
docker run "${qwen[@]}" 0.3.14-candidate-packed.bin > logits-new.log 2>&1
touch complete
