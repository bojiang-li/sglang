#!/usr/bin/env bash
set -euo pipefail
lab=${1:?First argument is the prepared experiment directory}
model=${2:?Second argument is the local Qwen3-0.6B snapshot directory}
mode=${3:?Choose cumulative, incremental, fingerprint2048 or fingerprint1536}
lab=$(cd "$lab" && pwd)
model=$(cd "$model" && pwd)
image=lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8
ext=_server.cpython-312-aarch64-linux-gnu.so
module=/opt/.venv/lib/python3.12/site-packages/sglang
native="$lab/native"
extra=()
length=2048
case "$mode" in
  cumulative) ;;
  incremental) extra=(--incremental-streaming-output) ;;
  fingerprint2048|fingerprint1536)
     length=${mode#fingerprint}; native="$lab/fingerprint/native"; extra=(--on-fingerprint-mismatch reject --enable-metrics) ;;
  *) exit 2 ;;
esac
test -s "$model/config.json" && test -s "$native/$ext"
docker run -d --init --network none --name "sgl-loopback-$mode" --cpuset-cpus="${SGL_CPUS:-1,2}" --memory=6g --shm-size=512m \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e SGLANG_RUST_SERVER=1 -e SGLANG_USE_CPU_ENGINE=1 \
  -e SGLANG_CPU_OMP_THREADS_BIND="${SGL_CPUS:-1,2}" -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
  -v "$model:/model:ro" -v "$lab:/lab:ro" -v "$lab/results:/results" -v "$native/$ext:$module/srt/rust_extensions/$ext:ro" \
  --entrypoint /bin/bash "$image" -eu -c '
    mode=$1; shift
    if [[ $mode == fingerprint* ]]; then cp -a /lab/fingerprint/src/python/sglang/. /opt/.venv/lib/python3.12/site-packages/sglang/; fi
    exec /opt/.venv/bin/python -m sglang.launch_server "$@"
  ' launch "$mode" --model-path /model --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 18730 --grpc-port 18731 \
    --device cpu --dtype bfloat16 --disable-overlap-schedule --context-length "$length" --max-total-tokens 4096 \
    --chunked-prefill-size 512 --max-running-requests 1 "${extra[@]}"
docker exec "sgl-loopback-$mode" /opt/.venv/bin/python -c '
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
limit = monotonic() + 160
while monotonic() < limit:
    try:
        with urlopen("http://127.0.0.1:18730/health", timeout=2) as response:
            if response.status == 200:
                break
    except (OSError, URLError):
        sleep(1)
else:
    raise TimeoutError("SGLang worker did not become ready")
'
