#!/usr/bin/env bash
set -euo pipefail
master_bin=$(command -v mooncake_master || python3 -c 'import mooncake; print(mooncake.__path__[0]+"/mooncake_master")')
extra=()
if [[ "$1" == ssd || "$1" == latest ]]; then extra+=(--enable_offload=true); fi
"$master_bin" --rpc_address=127.0.0.1 --rpc_port=35189 --metrics_port=35190 --enable_metric_reporting=true "${extra[@]}" > /tmp/ranks-master.log 2>&1 &
master=$!
cleanup(){
    kill "$master" 2>/dev/null || true
    wait "$master" 2>/dev/null || true
    tail -4 /tmp/ranks-master.log
}
trap cleanup EXIT
for i in {1..60}; do
    kill -0 "$master"
    if curl -sf "http://127.0.0.1:35190/metrics" -o /tmp/before.prom; then break; fi
    sleep .2
done
python3 -u /lab/ranks.py "$@"
