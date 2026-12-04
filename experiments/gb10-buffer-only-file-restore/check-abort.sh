#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=$(cat current.path)
trap 'bash engine.sh stop abort || true' EXIT
bash engine.sh start abort
cid=$(cat "$d/abort.id")
docker exec "$cid" /opt/sglang/bin/python /lab/abort-flow.py warm
python3 cold-pages.py "$d" abort
docker exec "$cid" /opt/sglang/bin/python /lab/abort-flow.py interrupt
python3 check-store.py "$d" abort
