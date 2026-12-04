import hashlib
import json
import sys
import time
from pathlib import Path

lab = Path(__file__).resolve().parent
run = Path(sys.argv[1])
stage = sys.argv[2]
where = run / stage
prompts = json.loads((lab / "prompts.json").read_text())
want = {h for p in prompts for h in p["page_hashes"]}
assert len(want) == 160
deadline = time.monotonic() + 45
while True:
    files = list(where.rglob("*.bin"))
    keys = {p.name[:64] for p in files}
    if want.issubset(keys) or time.monotonic() > deadline:
        break
    time.sleep(0.4)
if want.difference(keys):
    raise RuntimeError(
        f"{stage} wrote {len(want.intersection(keys))}/{len(want)} expected pages; directory has {len(files)} .bin files: {[p.name for p in files[:2]]}"
    )
storage = {}
for p in files:
    if p.name[:64] not in want:
        continue
    storage[str(p.relative_to(where))] = {"size": p.stat().st_size}
    with p.open("rb") as f:
        storage[str(p.relative_to(where))]["sha256"] = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()
assert all(row["size"] > 0 for row in storage.values())
result = {
    "stage": stage,
    "expected_pages": len(want),
    "present_pages": len(want.intersection(keys)),
    "files": storage,
    "total_bytes": sum(x["size"] for x in storage.values()),
}
if stage != "writer":
    ref = json.loads((run / "writer-disk.json").read_text())
    assert result["files"] == ref["files"], (stage, len(storage), len(ref["files"]))
(run / (stage + "-disk.json")).write_text(json.dumps(result, indent=2) + "\n")
print(
    f"{stage}: {len(want)} input pages in {len(storage)} files, {result['total_bytes']} bytes",
    flush=True,
)
