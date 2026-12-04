"""Get the pinned ARM64 wheel used with the newer SGLang revision."""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
filename = "sglang_kernel-0.4.11-cp311-abi3-manylinux2014_aarch64.whl"
checksum = "32e7f6fb918cc737c8874413b1662d657f7579e199f5f7bc72cd92abf0ab67a0"
with urllib.request.urlopen(
    "https://pypi.org/pypi/sglang-kernel/0.4.11/json", timeout=30
) as response:
    rec = next(f for f in json.load(response)["urls"] if f["filename"] == filename)
assert rec["digests"]["sha256"] == checksum
wheel = here / filename
if not wheel.exists():
    with (
        urllib.request.urlopen(rec["url"], timeout=60) as response,
        wheel.open("xb") as output,
    ):
        shutil.copyfileobj(response, output)
with wheel.open("rb") as file:
    assert hashlib.file_digest(file, "sha256").hexdigest() == checksum
out = here / "kernel-0.4.11"
out.mkdir(exist_ok=True)
with zipfile.ZipFile(wheel) as archive:
    for entry in archive.infolist():
        path = (out / entry.filename).resolve()
        if out not in path.parents and path != out:
            raise ValueError(entry.filename)
    archive.extractall(out)
print(out)
