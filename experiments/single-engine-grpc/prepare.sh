#!/usr/bin/env bash
# Build the pinned binaries in an experiment directory on a Linux ARM64 host.
set -euo pipefail
lab=${1:?Pass a new experiment directory}
mkdir -p "$lab"
lab=$(cd "$lab" && pwd)
src=$(cd "$(dirname "$0")" && pwd)
cp "$src"/*.py "$lab/"
cd "$lab"
mkdir -p native results python312 engine-src fingerprint/native cargo-registry
engine=lmsysorg/sglang@sha256:4d0478e729788fd9b8299d53e26b81dcf526e0bea08c2ee2fa2c55034da032a8
rust=rust@sha256:e90e846de4124376164ddfbaab4b0774c7bdeef5e738866295e5a90a34a307a2
golang=golang@sha256:6c84d962396dfb090cedb41e7ec9e9f979888641bb159a317a2bcb11c4f99bd5
checkout() {
  local dir=$1 remote=$2 rev=$3
  if [[ ! -d "$dir/.git" ]]; then
    git init -q "$dir"
    git -C "$dir" fetch -q --depth=1 "$remote" "$rev"
    git -C "$dir" checkout -q --detach FETCH_HEAD
  fi
  test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
}
checkout upstream https://github.com/sagearc/sglang.git 5d68978a6e6621ddbd81e6aa740543ef6c075645
checkout candidate https://github.com/bojiang-li/sglang.git 1bc8aca72a8a6657bfec48c1e0ff44cdce542458
checkout fingerprint/src https://github.com/1eonyg/sglang.git 71c3b6466c4a0dbc74ed2d70948fe31576aca049
checkout llmd-src https://github.com/llm-d/llm-d-router.git def8a735d79b23c9321e3ba2350b1f114a17a57d
docker run --rm --entrypoint git "$engine" -C /sgl-workspace/sglang archive 168f85b3a1d85935da845cef2dd7fdd777329db1 rust proto python/sglang/srt/utils/auth_levels.json | tar -xf - -C engine-src
docker run --rm --entrypoint tar "$engine" -C /root/.local/share/uv/python/cpython-3.12.16-linux-aarch64-gnu -cf - . | tar -xf - -C python312
docker run --rm -v "$lab:/job" -v "$lab/cargo-registry:/usr/local/cargo/registry" \
  -e RUSTUP_TOOLCHAIN=1.92.0 -e CARGO_TARGET_DIR=/job/target -e CARGO_BUILD_JOBS=2 -e CARGO_PROFILE_DEV_DEBUG=0 \
  -e PYO3_PYTHON=/job/python312/bin/python "$rust" bash -eu -c '
    apt-get update -qq
    apt-get install -yq --no-install-recommends protobuf-compiler cmake clang libclang-dev pkg-config > /dev/null
    for project in engine-src fingerprint/src; do
      cargo build --locked --manifest-path "/job/$project/rust/Cargo.toml" -p sglang-server --lib
      out=/job/native
      if test "$project" = fingerprint/src; then out=/job/fingerprint/native; fi
      cp /job/target/debug/libsglang_server.so "$out/_server.cpython-312-aarch64-linux-gnu.so"
    done
    for project in upstream candidate; do
      cargo build --locked --manifest-path "/job/$project/sgl-router/Cargo.toml" --no-default-features --bin sgl-router
      name=$project; if test "$name" = upstream; then name=fixed; fi
      cp /job/target/debug/sgl-router "/job/native/$name-router"
    done
    tool=$(find /usr/local/cargo/registry/src -name protoc-bin-vendored-linux-aarch_64-3.2.0 -print -quit)
    rpc=$(find /usr/local/cargo/registry/src -name tonic-types-0.14.6 -print -quit)
    "$tool/bin/protoc" --include_imports --descriptor_set_out=/job/native/service.desc -I/job/engine-src/proto -I"$tool/include" /job/engine-src/proto/sglang/api/v1/service.proto
    "$tool/bin/protoc" --include_imports --descriptor_set_out=/job/fingerprint/native/errors.desc -I"$tool/include" -I"$rpc/proto" "$rpc/proto/status.proto" "$rpc/proto/error_details.proto"
  '
git -C llmd-src fetch -q --depth=2 https://github.com/bojiang-li/llm-d-router.git a20a7e2a48e39254b3a6f7df9d3dcbacb2d4e8ad
checkout llmd-candidate https://github.com/llm-d/llm-d-router.git def8a735d79b23c9321e3ba2350b1f114a17a57d
git -C llmd-src show --format= a20a7e2a48e39254b3a6f7df9d3dcbacb2d4e8ad | git -C llmd-candidate apply
docker run --rm -v "$lab:/job" -e GOMAXPROCS=2 -e CGO_ENABLED=0 -e GOCACHE=/job/go-cache -e GOMODCACHE=/job/mod-cache "$golang" bash -eu -c '
  cd /job/llmd-src
  go build -buildvcs=false -p 2 -o /job/native/llmd-coordinator ./cmd/coordinator
  cd /job/llmd-candidate
  go build -buildvcs=false -p 2 -o /job/native/llmd-coordinator-with-te ./cmd/coordinator
'
