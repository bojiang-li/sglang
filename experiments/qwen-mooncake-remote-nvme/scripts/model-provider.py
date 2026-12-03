import json
import time
from pathlib import Path

from mooncake.store import MooncakeDistributedStore

root = Path("/data")
(root / "provider-storage").mkdir()
store = MooncakeDistributedStore()
code = store.setup(
    {
        "local_hostname": "127.0.0.1",
        "metadata_server": "P2PHANDSHAKE",
        "global_segment_size": str(48 * 2**20),
        "local_buffer_size": str(32 * 2**20),
        "protocol": "tcp",
        "rdma_devices": "",
        "master_server_addr": "127.0.0.1:35189",
        "enable_ssd_offload": "true",
        "ssd_offload_path": "/data/provider-storage",
        "enable_ssd_prefetch": "true",
    }
)
assert code == 0, code
(root / "provider.ready").touch()


def state(keys):
    raw = store.batch_get_replica_desc(keys)
    return {
        k: [
            (
                "MEMORY"
                if desc.is_memory_replica()
                else "LOCAL_DISK"
                if desc.is_local_disk_replica()
                else "OTHER",
                desc.status.name,
            )
            for desc in raw.get(k, [])
        ]
        for k in keys
    }


seq = 0
while True:
    f = root / f"command-{seq}.json"
    if not f.exists():
        time.sleep(0.08)
        continue
    cmd = json.loads(f.read_text())
    op = cmd["op"]
    if op == "state":
        result = state(cmd["keys"])
    elif op == "pressure":
        n = cmd["n"]
        assert 0 < n <= 18
        payload = bytes([seq % 250 + 1]) * (1024 * 1024)
        good = 0
        for j in range(n):
            good += store.put(f"owned-fill-{seq}-{j}", payload) == 0
        result = {"accepted": good, "attempted": n}
    elif op == "stop":
        result = {}
    else:
        raise ValueError(op)
    dst = root / f"reply-{seq}.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(dst)
    if op == "stop":
        break
    seq += 1
store.close()
