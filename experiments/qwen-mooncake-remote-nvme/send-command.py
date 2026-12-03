import json
import sys
import time
from pathlib import Path

r = Path(sys.argv[1])
op = sys.argv[2]
seq = 1 + max((int(p.stem.split("-")[1]) for p in r.glob("reply-*.json")), default=-1)
name = r / f"command-{seq}.json"
assert not name.exists(), name
tmp = name.with_suffix(".tmp")
tmp.write_text(json.dumps({"op": op}))
tmp.replace(name)
dst = r / f"reply-{seq}.json"
for n in range(400):
    if dst.exists():
        data = json.loads(dst.read_text())
        if len(sys.argv) > 3:
            (r / (sys.argv[3] + ".json")).write_text(json.dumps(data, indent=2))
        print(
            json.dumps(
                {
                    "op": op,
                    "present": sum(bool(v) for v in data["objects"].values()),
                    "disk_only": sum(
                        v == [["LOCAL_DISK", "COMPLETE"]]
                        for v in data["objects"].values()
                    ),
                    "promotions": data["metrics"].get(
                        "master_promotion_completed_total"
                    ),
                    "file_bytes": data["file_bytes"],
                }
            )
        )
        break
    time.sleep(0.12)
else:
    raise TimeoutError(op)
