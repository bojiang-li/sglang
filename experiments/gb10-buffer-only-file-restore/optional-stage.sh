#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in stream|streamref) stage=$1;; *) exit 2;; esac
run_dir=$(cat current.path)
test -f "$run_dir/writer-disk.json"
trap 'bash engine.sh stop "$stage" || true' EXIT
bash engine.sh start "$stage"
bash engine.sh query "$stage"
bash engine.sh disk "$stage"
python3 - "$run_dir" "$stage" <<'PY'
import json
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=sys.argv[2]
rows=json.loads((p/(s+"-requests.json")).read_text())
prior=json.loads((p/"writer-requests.json").read_text())
for r, reference in zip(rows,prior,strict=True):
    assert r["label"]==reference["label"]
    cache=r["cached_tokens_details"] or {}
    print(s,r["label"],r["cached_tokens"],cache,r["first_token_seconds"],r["first_generated_event_tokens"],r["tokens"]==reference["tokens"],flush=True)
    assert r["tokens"]==reference["tokens"] and cache.get("device",0)==cache.get("host",0)==0
    if r["label"]=="fits": assert cache["storage"]==512
PY
