#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
d=$(cat current.path)
trap 'bash engine.sh stop best || true' EXIT
bash engine.sh start best
cid=$(cat "$d/best.id")
docker exec "$cid" /opt/sglang/bin/python /lab/best-flow.py warm
python3 cold-pages.py "$d" best
docker exec "$cid" /opt/sglang/bin/python /lab/best-flow.py compare
python3 check-store.py "$d" best
