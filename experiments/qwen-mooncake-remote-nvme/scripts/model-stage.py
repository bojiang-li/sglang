import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import model_common as m

R = Path("/data")
action = sys.argv[1]
if action == "engine":
    argv = m.engine_argv()
    os.execv(argv[0], argv)
if action == "keeper":
    master = m.start(
        "keeper-master",
        [
            "/packages/mooncake/mooncake_master",
            "--rpc_address=127.0.0.1",
            "--rpc_port=35189",
            "--metrics_port=35190",
            "--enable_metric_reporting=true",
            "--enable_offload=true",
            "--offload_on_evict=true",
            "--promotion_on_hit=false",
            "--default_kv_lease_ttl=500",
            "--eviction_high_watermark_ratio=0.7",
            "--eviction_ratio=0.22",
        ],
    )
    provider = None
    try:
        m.wait_ready(
            master,
            lambda: bool(urlopen("http://127.0.0.1:35190/metrics", timeout=2).read()),
            20,
            "master",
        )
        provider = m.start("provider", [m.PY, "/lab/model-provider.py"])
        m.wait_ready(provider, lambda: (R / "provider.ready").exists(), 50, "provider")
        print("provider ready", flush=True)
        while master.poll() is None and provider.poll() is None:
            signal.pause()
    finally:
        m.end(provider)
        m.end(master)
    sys.exit(0)


class Keeper:
    def poll(self):
        return None


m.provider = Keeper()
m.sequence = 1 + max(
    (int(f.stem.split("-")[-1]) for f in R.glob("reply-*.json")), default=-1
)
if (R / "results.json").exists():
    m.report = json.loads((R / "results.json").read_text())
else:
    m.report["isolation"] = (
        "independent serving containers with private IPC and a shared loopback network with a separate persistent provider"
    )
prompt = json.loads((R / "prompt.json").read_text())
ids = prompt["ids"]
try:
    if action in ("first", "second"):
        m.worker = SimpleNamespace(pid=int(sys.argv[2]))
        m.report[action + "_engine_container"] = sys.argv[3]

        def live():
            try:
                return bool(json.loads(m.req("/get_model_info", timeout=2)))
            except (OSError, ValueError, RuntimeError):
                return False

        m.report[action + "_start_s"] = m.wait_ready(m.provider, live, 155, action)
    if action == "first":
        m.generate("before_restart", ids)
        names = ["-model_" + h + "_tp0_cp0_pp0_k" for h in prompt["hashes"]]
        deadline = time.monotonic() + 18
        while True:
            first = m.command("state", keys=names)
            if all(first.values()) or time.monotonic() > deadline:
                break
            time.sleep(0.3)
        assert all(first.values()), first
        m.report["stored_keys"] = first
    elif action == "age":
        names = list(m.report["stored_keys"])
        m.report["keys_after_first_container_exit"] = m.command("state", keys=names)
        assert all(m.report["keys_after_first_container_exit"].values())
        pressure = []
        for i in range(6):
            pressure.append(m.command("pressure", n=16))
            time.sleep(2.7)
            state = m.command("state", keys=names)
            count = sum(rows == [["LOCAL_DISK", "COMPLETE"]] for rows in state.values())
            if count >= 3:
                break
        m.report.update(pressure=pressure, after_pressure=state)
        assert count > 0, state
    elif action == "second":
        names = list(m.report["stored_keys"])
        m.report["before_second_request"] = m.command("state", keys=names)
        state = m.report["before_second_request"]
        count = sum(rows == [["LOCAL_DISK", "COMPLETE"]] for rows in state.values())
        assert count > 0, state
        second = m.generate("after_restart", ids)
        first = m.report["runs"][0]
        m.report["same_tokens"] = first["tokens"] == second["tokens"]
        m.report["cold_pages_at_admission"] = count
        m.report["after_second_request"] = m.command("state", keys=names)
        m.report["nvme_files_bytes"] = sum(
            p.stat().st_size for p in (R / "provider-storage").rglob("*") if p.is_file()
        )
        m.save()
        assert first["pid"] != second["pid"] and m.report["same_tokens"]
        assert second["cached_tokens"] >= len(names) * prompt["page_size"], second
        loads = [
            line
            for line in second["metrics"]
            if line.startswith("sglang:linker_load_tokens_total")
            and 'mode="layer_wise"' in line
        ]
        assert (
            len(loads) == 1
            and float(loads[0].split()[-1]) >= len(names) * prompt["page_size"]
        ), loads
    else:
        raise ValueError(action)
    m.save()
except BaseException as e:
    m.report["error"] = repr(e)
    m.save()
    raise
