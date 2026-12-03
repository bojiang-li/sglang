#!/usr/bin/env bash
set -euo pipefail
master=$(command -v mooncake_master || python3 -c 'import mooncake; print(mooncake.__path__[0]+"/mooncake_master")')
"$master" --rpc_address=127.0.0.1 --rpc_port=35189 --enable_metric_reporting=false > /tmp/master.log 2>&1 &
mpid=$!
owner=""
cleanup(){
    if [[ -n "$owner" ]]; then kill "$owner" 2>/dev/null || true; wait "$owner" 2>/dev/null || true; fi
    kill "$mpid" 2>/dev/null || true
    wait "$mpid" 2>/dev/null || true
    tail -4 /tmp/master.log
    test ! -e /tmp/owner.log || tail -3 /tmp/owner.log
}
trap cleanup EXIT
for i in {1..80}; do
    if ! kill -0 "$mpid" 2>/dev/null; then cat /tmp/master.log; exit 1; fi
    if python3 -c 'import socket; socket.create_connection(("127.0.0.1",35189),.1).close()' 2>/dev/null; then break; fi
    sleep .2
done
python3 /job/storage.py owner > /tmp/owner.log 2>&1 &
owner=$!
for i in {1..100}; do
    if ! kill -0 "$owner" 2>/dev/null; then cat /tmp/owner.log; exit 1; fi
    test ! -e /tmp/owner.ready || break
    sleep .2
done
test -e /tmp/owner.ready
if [[ -n "${NATIVE_POOL:-}" ]]; then
    for role in v1 v2; do
        python3 /job/native_pool.py writer upstream "$role"
        for revision in upstream candidate; do
            python3 /job/native_pool.py reader "$revision" "$role"
        done
    done
    exit 0
fi
for layout in flat packed; do
    python3 /job/storage.py writer upstream "$layout"
    for revision in upstream candidate; do
        python3 /job/storage.py reader "$revision" "$layout"
    done
done
