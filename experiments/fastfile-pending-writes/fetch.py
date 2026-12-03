import base64
import hashlib
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parent
basepath = "python/sglang/srt/mem_cache/storage/fast_file/"
versions = json.loads((root / "sources.json").read_text())


def fetch(job):
    name, sha, file = job
    cmd = ["gh", "api", f"repos/sgl-project/sglang/contents/{basepath}{file}?ref={sha}"]
    rec = json.loads(subprocess.check_output(cmd))
    raw = base64.b64decode(rec["content"])
    assert (
        hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        == rec["sha"]
    )
    dest = root / name / file
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(raw)
    return name, file, rec["sha"]


jobs = [
    (name, sha, file)
    for name, sha in versions.items()
    for file in ["lru_file_evictor.py", "fast_file_store.py"]
]
with ThreadPoolExecutor(max_workers=4) as pool:
    for row in pool.map(fetch, jobs):
        print(*row)
