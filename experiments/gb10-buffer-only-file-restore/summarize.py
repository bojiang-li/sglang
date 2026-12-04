import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
stages = ["writer", "base", "candidate"]
records = {
    s: {r["label"]: r for r in json.loads((run / (s + "-requests.json")).read_text())}
    for s in stages
}
disk = {s: json.loads((run / (s + "-disk.json")).read_text()) for s in stages}
cap = {}
for stage in ["base", "candidate"]:
    log = (run / (stage + ".log")).read_text(errors="replace")
    match = re.search(
        r"host pool \((\d+) tokens\) is smaller than the device pool \((\d+) tokens\)",
        log,
    )
    if match:
        host, dev = map(int, match.groups())
        cap[stage] = {
            "host_tokens": host,
            "device_tokens": dev,
            "load_budget_page_aligned": (int(0.9 * host) // 16) * 16,
        }
metrics = {}
for stage in stages:
    metrics[stage] = {}
    for case, row in records[stage].items():
        details = row["cached_tokens_details"] or {}
        metrics[stage][case] = {
            "cached_tokens": row["cached_tokens"],
            "device": details.get("device", 0),
            "host": details.get("host", 0),
            "storage": details.get("storage", 0),
            "tokens": row["tokens"],
            "wall_seconds": row["request_seconds"],
            "first_token_seconds": row["first_token_seconds"],
            "first_generated_event_tokens": row["first_generated_event_tokens"],
        }
ids = [(run / (s + ".id")).read_text().strip() for s in stages]
result = {
    "base": "9fe1dbb805877d50f1b405b5e220dad374346826",
    "candidate": "d288626c391d6679cacf4eb3153599f50b5b7333",
    "fresh_serving_containers": len(set(ids)) == 3,
    "stage_capacities": cap,
    "requests": metrics,
    "file_backend_pages": disk["writer"]["expected_pages"],
    "file_backend_bytes": disk["writer"]["total_bytes"],
    "pristine_files_equal": all(
        disk[s]["files"] == disk["writer"]["files"] for s in stages
    ),
    "same_tokens": {
        case: len({tuple(records[s][case]["tokens"]) for s in stages}) == 1
        for case in records["writer"]
    },
}
(run / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
assert result["fresh_serving_containers"] and result["pristine_files_equal"]
for stage in ["base", "candidate"]:
    assert metrics[stage]["fits"]["storage"] == 512
    for case in ["fits", "oversized"]:
        assert metrics[stage][case]["device"] == 0 and metrics[stage][case]["host"] == 0
assert metrics["base"]["oversized"]["storage"] == 0
assert 0 < metrics["candidate"]["oversized"]["storage"] < 2048
assert metrics["candidate"]["oversized"]["storage"] % 16 == 0
if "candidate" in cap:
    assert (
        metrics["candidate"]["oversized"]["storage"]
        <= cap["candidate"]["load_budget_page_aligned"]
    )
assert all(result["same_tokens"].values())
