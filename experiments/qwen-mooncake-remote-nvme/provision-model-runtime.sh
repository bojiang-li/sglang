#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runtime-packages/system
cu=nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26
cpu=lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8
docker run --rm --network none --cpuset-cpus=0,3 --memory=256m -u "$(id -u):$(id -g)" \
  -v "$PWD/runtime-packages:/packages" --entrypoint bash "$cu" -c '
  set -eu
  cd /opt/sglang/lib/python3.12/site-packages
  if [[ ! -e /packages/mooncake ]]; then cp -r mooncake mooncake_transfer_engine_cuda13.libs mooncake_transfer_engine_cuda13-0.3.14.dist-info /packages/; fi
  for lib in libibverbs.so.1 libmlx5.so.1 libcudart.so.13 libnl-3.so.200 libnl-route-3.so.200; do
      f=$(ldconfig -p | awk -v soname="$lib" '\''$1==soname {print $NF; exit}'\'')
      test -f "$f"
      cp -L "$f" "/packages/system/$lib"
  done'
docker run --rm --network none --cpuset-cpus=0,3 --memory=384m -v "$PWD/runtime-packages:/packages:ro" \
  --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e NVIDIA_DRIVER_CAPABILITIES=compute \
  -e LD_LIBRARY_PATH=/packages/system -e PYTHONPATH=/packages --entrypoint bash "$cpu" \
  -c 'ldd /packages/mooncake/_store*.so | grep -i "not found" || true; /opt/.venv/bin/python -c "import mooncake.store;print(mooncake.store.MooncakeDistributedStore)"'
