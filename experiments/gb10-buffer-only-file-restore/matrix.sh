#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash engine.sh begin
current=
cleanup() {
    if [[ -n "$current" ]]; then
        bash engine.sh stop "$current" || true
    fi
}
trap cleanup EXIT
for stage in writer base candidate; do
    current=$stage
    bash engine.sh start "$stage"
    bash engine.sh query "$stage"
    bash engine.sh disk "$stage"
    bash engine.sh stop "$stage"
    current=
done
python3 summarize.py "$(cat current.path)"
