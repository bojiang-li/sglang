#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8
mkdir -p runtime-packages/bin runtime-packages/dev/include runtime-packages/dev/lib torch-cache
docker build -t local/sgl-qwen-mooncake-hash-tools - <<EOF
FROM $base
RUN apt-get update && apt-get install --no-install-recommends -y ninja-build libssl-dev
EOF
docker run --rm --network none -u "$(id -u):$(id -g)" \
    -v "$PWD/runtime-packages:/out" --entrypoint bash local/sgl-qwen-mooncake-hash-tools -c '
    set -eu
    cp /usr/bin/ninja /out/bin/
    cp -rL /usr/include/openssl /out/dev/include/
    cp -L /usr/include/aarch64-linux-gnu/openssl/*.h /out/dev/include/openssl/
    cp -L /usr/lib/aarch64-linux-gnu/libcrypto.so /out/dev/lib/libcrypto.so
    '
