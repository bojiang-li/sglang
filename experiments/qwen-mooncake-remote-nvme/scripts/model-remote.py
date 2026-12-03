import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import model_common as m

action, role = sys.argv[1:3]
R = Path("/data")
if action == "engine":
    argv = m.engine_argv()
    pos = argv.index("--unified-cache-external-linker-config") + 1
    cfg = json.loads(argv[pos])
    cfg.update(
        local_hostname=os.environ["ENGINE_IP"],
        master_server_address=os.environ["HOLDER_IP"] + ":35189",
        enable_ssd_prefetch=role == "reader",
        prefetch_policy="timeout",
        prefetch_timeout_base=2.0,
        prefetch_timeout_per_ki_token=0.25,
    )
    argv[pos] = json.dumps(cfg)
    os.execv(argv[0], argv)
if action == "health":

    class Running:
        def poll(self):
            return None

    def check():
        try:
            return bool(json.loads(m.req("/get_model_info", timeout=2)))
        except (OSError, ValueError, RuntimeError):
            return False

    print(
        json.dumps(
            {
                "role": role,
                "health_s": m.wait_ready(Running(), check, 130, "private server"),
            }
        ),
        flush=True,
    )
elif action == "query":
    if (R / "results.json").exists():
        m.report = json.loads((R / "results.json").read_text())
    m.report["prefetch"] = (
        "enabled on the remote reader, disabled on the initial writer"
    )
    m.report["isolation"] = (
        "separate physical DGX Spark hosts; transfer over the private interconnect with Mooncake TCP; distinct engine containers"
    )
    m.worker = SimpleNamespace(pid=int(sys.argv[3]))
    m.report[role + "_engine_container"] = sys.argv[4]
    ids = json.loads((R / "prompt.json").read_text())["ids"]
    result = m.generate(role, ids)
    if role == "reader":
        writer = m.report["runs"][0]
        m.report["same_tokens"] = writer["tokens"] == result["tokens"]
        m.save()
        assert m.report["same_tokens"], m.report
        assert result["cached_tokens_details"] == {
            "device": 0,
            "host": 0,
            "storage": 128,
        }, result
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("metrics", "text")}),
        flush=True,
    )
else:
    raise ValueError(action)
