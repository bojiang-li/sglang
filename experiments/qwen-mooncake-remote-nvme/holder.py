import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

import mooncake
from mooncake.store import MooncakeDistributedStore

ROOT = Path("/data")
HOLDER = os.environ["HOLDER_IP"]
KEYS = json.loads(Path("/lab/sample-hashes.json").read_text())
assert len(KEYS) == 8
master_bin = Path(mooncake.__path__[0]) / "mooncake_master"
with (ROOT / "master.log").open("w") as out:
    master = subprocess.Popen(
        [
            str(master_bin),
            "--rpc_address=" + HOLDER,
            "--rpc_port=35189",
            "--metrics_host=127.0.0.1",
            "--metrics_port=35190",
            "--enable_metric_reporting=true",
            "--enable_offload=true",
            "--offload_on_evict=true",
            "--promotion_on_hit=false",
            "--default_kv_lease_ttl=500",
            "--eviction_high_watermark_ratio=0.7",
            "--eviction_ratio=0.22",
        ],
        stdout=out,
        stderr=subprocess.STDOUT,
    )


def metrics():
    with urlopen("http://127.0.0.1:35190/metrics", timeout=2) as resp:
        lines = resp.read().decode().splitlines()
    m = {}
    for l in lines:
        if (
            l.startswith("master_")
            and "{" not in l
            and any(
                x in l
                for x in ("promotion_", "capacity_bytes", "mount_segment", "evicted_")
            )
        ):
            parts = l.split()
            if len(parts) == 2:
                m[parts[0]] = float(parts[1])
    return m


def net():
    text = Path("/proc/net/dev").read_text()
    result = {}
    for l in text.splitlines():
        if ":" not in l:
            continue
        name, numbers = l.split(":", 1)
        if name.strip() == "lo":
            continue
        cols = numbers.split()
        result[name.strip()] = [int(cols[0]), int(cols[8])]
    return result


store = MooncakeDistributedStore()
try:
    for _ in range(60):
        try:
            if metrics():
                break
        except OSError:
            pass
        assert master.poll() is None
        time.sleep(0.25)
    (ROOT / "nvme").mkdir()
    result = store.setup(
        {
            "local_hostname": HOLDER,
            "metadata_server": "P2PHANDSHAKE",
            "global_segment_size": str(48 * 2**20),
            "local_buffer_size": str(32 * 2**20),
            "protocol": "tcp",
            "rdma_devices": "",
            "master_server_addr": HOLDER + ":35189",
            "enable_ssd_offload": "true",
            "ssd_offload_path": "/data/nvme",
            "enable_ssd_prefetch": "true",
        }
    )
    assert result == 0, result

    def snapshot():
        desc = store.batch_get_replica_desc(KEYS)
        return {
            "objects": {
                k: [
                    (
                        "MEMORY"
                        if v.is_memory_replica()
                        else "LOCAL_DISK"
                        if v.is_local_disk_replica()
                        else "OTHER",
                        v.status.name,
                    )
                    for v in desc.get(k, [])
                ]
                for k in KEYS
            },
            "metrics": metrics(),
            "network_bytes_rx_tx": net(),
            "file_bytes": sum(
                p.stat().st_size for p in (ROOT / "nvme").rglob("*") if p.is_file()
            ),
            "native_offload_rpc_reads": store.get_offload_rpc_read_count(),
        }

    ready = {
        "native": importlib.metadata.version("mooncake-transfer-engine-cuda13"),
        "start": metrics(),
        "nic": net(),
    }
    (ROOT / "holder.ready").write_text(json.dumps(ready))
    seq = 0
    while True:
        cmd = ROOT / f"command-{seq}.json"
        if not cmd.exists():
            time.sleep(0.06)
            continue
        op = json.loads(cmd.read_text())["op"]
        if op == "sample":
            val = snapshot()
        elif op == "age":
            accepted = []
            for step in range(6):
                payload = bytes([7 + step]) * (1024 * 1024)
                ok = sum(
                    store.put(f"owned-pressure-{step}-{j}", payload) == 0
                    for j in range(14)
                )
                accepted.append(ok)
                time.sleep(2.7)
                val = snapshot()
                only = sum(
                    v == [("LOCAL_DISK", "COMPLETE")] for v in val["objects"].values()
                )
                if only >= 4:
                    break
            val["pressure_mib_put_locally"] = accepted
        elif op == "stop":
            val = snapshot()
        else:
            raise ValueError(op)
        dst = ROOT / f"reply-{seq}.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(val, indent=2))
        tmp.replace(dst)
        seq += 1
        if op == "stop":
            break
finally:
    store.close()
    master.terminate()
    try:
        master.wait(timeout=6)
    except subprocess.TimeoutExpired:
        master.kill()
        master.wait(timeout=3)
