"""Evict only the isolated experiment files; measure their Linux page residency."""

import ctypes
import json
import mmap
import os
import sys
from pathlib import Path

where = Path(sys.argv[1]).resolve()
stage = sys.argv[2]
reference = json.loads((where / "writer-disk.json").read_text())
root = where / stage
if stage not in {"base", "candidate", "stream", "streamref", "abort", "best"}:
    raise ValueError(stage)
libc = ctypes.CDLL(None, use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.mincore.restype = ctypes.c_int
page_size = os.sysconf("SC_PAGE_SIZE")


def residency(fd, size):
    with mmap.mmap(fd, size, access=mmap.ACCESS_COPY) as region:
        address = ctypes.addressof(ctypes.c_char.from_buffer(region))
        total = (size + page_size - 1) // page_size
        output = (ctypes.c_ubyte * total)()
        if libc.mincore(address, size, output) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return total, sum(value & 1 for value in output)


counts = {"files": 0, "kernel_pages": 0, "resident_before": 0, "resident_after": 0}
for relative, row in reference["files"].items():
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(path)
    with path.open("rb") as obj:
        size = os.fstat(obj.fileno()).st_size
        assert size == row["size"]
        os.fsync(obj.fileno())
        total, cached = residency(obj.fileno(), size)
        os.posix_fadvise(obj.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        _, remaining = residency(obj.fileno(), size)
        counts["files"] += 1
        counts["kernel_pages"] += total
        counts["resident_before"] += cached
        counts["resident_after"] += remaining
counts["system_page_bytes"] = page_size
(where / (stage + "-file-residency.json")).write_text(
    json.dumps(counts, indent=2) + "\n"
)
print(f"{stage} file cache before serving: {counts}", flush=True)
