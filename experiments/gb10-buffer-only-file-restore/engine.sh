#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd)
action=$1
stage=${2:-}
img=nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26
model=${QWEN_MODEL_PATH:?Set QWEN_MODEL_PATH to the local pinned model snapshot}
case "$action" in
prepare)
    test -f "$root/base/python/sglang/srt/mem_cache/buffer_mode/pipeline.py"
    test -f "$model/tokenizer.json"
    mkdir -p "$root/jit-cache"
    docker run --rm --memory=384m --cpus=.5 --cpuset-cpus=3 --network none \
        -u "$(id -u):$(id -g)" -v "$model:/model:ro" -v "$root:/lab" \
        --entrypoint /opt/sglang/bin/python "$img" /lab/prompts.py /lab/prompts.json
    exit 0;;
begin)
    d=$(mktemp -d "$root/run.XXXXXX")
    printf '%s\n' "$d" >"$root/current.path"
    mkdir -p "$d/writer" "$d/base" "$d/candidate" "$d/stream" "$d/streamref" "$d/abort"
    exit 0;;
esac
d=$(cat current.path)
tag=${d##*.}
case "$stage" in writer|base|candidate|stream|streamref|abort|best) ;; *) exit 2;; esac
name="sgl-buffer-$tag-$stage"
case "$action" in
start)
    ratio=.25
    if [[ "$stage" == writer ]]; then ratio=2; fi
    policy=wait_complete
    io_limits=()
    runtime_pythonpath=/src/python
    graph_flags=(--disable-cuda-graph)
    source_tree="$root/base"
    served_name="Qwen3-0.6B-dtype_bfloat16"
    overlays=()
    if [[ "$stage" == candidate ]]; then
        while IFS= read -r path; do overlays+=(-v "$root/changed/$path:/src/$path:ro"); done < changed-files.txt
    fi
    if [[ "$stage" == stream || "$stage" == streamref || "$stage" == abort || "$stage" == best ]]; then
        kernel_dir=${SGLANG_KERNEL_DIR:?Set SGLANG_KERNEL_DIR to the unpacked pinned newer kernel wheel}
        test -d "$kernel_dir/sglang_kernel-0.4.11.dist-info"
        overlays+=(-v "$kernel_dir:/kernel:ro")
        runtime_pythonpath=/src/python:/kernel
        graph_flags=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)
        source_tree="$root/stream-src"
        served_name="Qwen3-0.6B"
        test -f "$source_tree/python/sglang/srt/mem_cache/buffer_mode/pipeline.py"
        if [[ "$stage" == streamref ]]; then
            while IFS= read -r path; do overlays+=(-v "$root/stream-reference/$path:/src/$path:ro"); done < stream-files.txt
        fi
    fi
    if [[ "$stage" == abort || "$stage" == best ]]; then
        mkdir -p "$d/$stage"
        io_limits=(--device-read-bps "${SGLANG_TEST_BLOCK_DEVICE:-/dev/nvme0n1}:64mb")
        if [[ "$stage" == best ]]; then policy=best_effort; fi
    fi
    if [[ "$stage" != writer ]]; then
        test -f "$d/writer-disk.json"
        docker run --rm --network none --cpuset-cpus=3 --cpus=.35 --memory=96m \
            -v "$d:/data" --entrypoint cp "$img" -anl /data/writer/. "/data/$stage/"
    fi
    date -u +%FT%TZ > "$d/$stage-start.txt"
    cid=$(docker run --rm -d --init --name "$name" --gpus device=0 --network none \
        "${io_limits[@]}" --cpuset-cpus=0-3 --cpus=3 --memory=16g --shm-size=1536m --ulimit memlock=-1 \
        -e PYTHONPATH="$runtime_pythonpath" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e XDG_CACHE_HOME=/cache -e TRITON_CACHE_DIR=/cache/triton -e TORCH_EXTENSIONS_DIR=/cache/torch \
        -e CUDA_CACHE_PATH=/cache/cuda -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e MAX_JOBS=2 \
        -e SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/kv -e TOKENIZERS_PARALLELISM=false \
        -v "$source_tree:/src:ro" "${overlays[@]}" -v "$model:/model:ro" -v "$root:/lab:ro" -v "$d:/run-data" \
        -v "$d/$stage:/kv" -v "$root/jit-cache:/cache" --entrypoint /opt/sglang/bin/python "$img" \
        -m sglang.launch_server --model-path /model --served-model-name "$served_name" --host 127.0.0.1 --port 19636 \
        --dtype bfloat16 --attention-backend triton --sampling-backend pytorch "${graph_flags[@]}" \
        --context-length 3072 --max-total-tokens 4096 --max-running-requests 1 --chunked-prefill-size 512 --page-size 16 \
        --mem-fraction-static 0.30 --skip-server-warmup --enable-metrics --enable-cache-report \
        --enable-hierarchical-cache --hicache-host-memory-mode buffer_only --hicache-ratio "$ratio" \
        --hicache-storage-backend file --hicache-write-policy write_through --hicache-storage-prefetch-policy "$policy" \
        --hicache-io-backend direct --hicache-mem-layout page_first_direct)
    printf '%s\n' "$cid" >"$d/$stage.id"
    docker logs -f "$cid" > "$d/$stage.log" 2>&1 &
    tail_pid=$!
    if ! docker exec "$cid" /opt/sglang/bin/python /lab/health.py; then
        tail -36 "$d/$stage.log" >&2
        kill "$tail_pid" 2>/dev/null || true
        exit 1
    fi
    date -u +%FT%TZ > "$d/$stage-ready.txt"
    kill "$tail_pid" 2>/dev/null || true;;
query)
    if [[ "$stage" != writer ]]; then python3 cold-pages.py "$d" "$stage"; fi
    cid=$(cat "$d/$stage.id")
    docker exec "$cid" /opt/sglang/bin/python /lab/sample-endpoint.py "$stage";;
disk)
    python3 check-store.py "$d" "$stage";;
stop)
    cid=$(cat "$d/$stage.id")
    if docker inspect "$cid" >/dev/null 2>&1; then
        if docker logs "$cid" > "$d/$stage.final.log" 2>&1; then mv "$d/$stage.final.log" "$d/$stage.log"; fi
        docker stop -t 12 "$cid" > "$d/$stage-stopped.txt"
    fi;;
*) exit 2;;
esac
