#!/usr/bin/env bash
set -euo pipefail
mkdir /nvme/master /nvme/worker
master_bin=$(command -v mooncake_master || python3 -c 'import mooncake; print(mooncake.__path__[0]+"/mooncake_master")')
extra=()
if [[ "$1" == enabled ]]; then extra+=(--root_fs_dir=/nvme/master); fi
"$master_bin" --rpc_address=127.0.0.1 --rpc_port=35189 --metrics_port=35190 --enable_metric_reporting=true \
 --enable_offload=true --default_kv_lease_ttl=500 --offload_on_evict=true --promotion_on_hit=false \
 "${extra[@]}" --eviction_high_watermark_ratio=0.80 --eviction_ratio=0.25 > /nvme/master.log 2>&1 &
master=$!
cleanup(){ kill "$master" 2>/dev/null || true; wait "$master" 2>/dev/null || true; }
trap cleanup EXIT
for i in {1..60}; do
    kill -0 "$master"
    if curl -sf "http://127.0.0.1:35190/metrics" -o /tmp/before.prom; then break; fi
    sleep .2
done
python3 -u /lab/trial.py "$1"
