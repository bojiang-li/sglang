"""Drive the unchanged FastFile set and get entry points on a private tmpfs."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.storage.fast_file.fast_file_store import HiCacheFastFile

MIB = 1024 * 1024
base = Path("/case")
parser = argparse.ArgumentParser()
parser.add_argument("variant")
args = parser.parse_args()
result = []
for case in ("existing_enospc", "new_enospc", "after_rename"):
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        root = Path(tmp)
        cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            is_page_first_layout=True,
            model_name="fastfile-enospc-test",
            enable_storage_metrics=False,
            extra_config={
                "max_size": 8 * MIB,
                "evict_high_watermark": 1,
                "enable_metadata_cache": True,
            },
        )
        store = HiCacheFastFile(cfg, file_path=str(root))
        page = "first"
        data = lambda size, number: torch.full((size * MIB,), number, dtype=torch.uint8)
        if case != "new_enospc":
            assert store.set(page, data(2, 11))
        if case == "after_rename":
            with patch.object(
                store.metadata_cache, "add", side_effect=RuntimeError("after rename")
            ):
                assert not store.set(page, data(6, 21))
        else:
            # This unrelated file belongs to this experiment's isolated tmpfs.
            with (root / "filler").open("w+b") as f:
                os.posix_fallocate(
                    f.fileno(), 0, (9 if case == "existing_enospc" else 11) * MIB
                )
                z = os.statvfs(base)
                assert z.f_bavail * z.f_frsize == 5 * MIB
                assert not store.set(page, data(6, 21))
            (root / "filler").unlink()
        published = Path(store.file_path)

        def files():
            return {f.name: f.stat().st_size for f in published.glob("*.bin")}

        after_fail = files()
        expected_after = {"existing_enospc": 2, "new_enospc": 0, "after_rename": 6}[
            case
        ]
        assert sum(after_fail.values()) == expected_after * MIB
        expected_byte = 11 if case == "existing_enospc" else 21
        for f in published.glob("*.bin"):
            assert (
                hashlib.file_digest(f.open("rb"), "sha256").hexdigest()
                == hashlib.sha256(
                    bytes([expected_byte]) * (expected_after * MIB)
                ).hexdigest()
            )
        # Read the raw file above so a normal get cannot silently rebuild the LRU here.
        snap = store._evictor.snapshot()
        assert snap["pending_writes"] == 0
        assert not list(published.glob("*.tmp.*"))
        assert store.set("next", data(8, 32))
        final = files()
        checked = store.get("next", torch.empty(8 * MIB, dtype=torch.uint8))
        assert checked is not None and torch.all(checked == 32)
        row = {
            "case": case,
            "published_after_failed_write": after_fail,
            "reported_after_failed_write": snap["total_bytes"],
            "published_after_next_write": final,
            "reported_after_next_write": store._evictor.snapshot()["total_bytes"],
            "cap": 8 * MIB,
            "payloads_verified": True,
        }
        print(
            args.variant,
            case,
            "after abort",
            sum(after_fail.values()),
            snap["total_bytes"],
            "after subsequent write",
            sum(final.values()),
            flush=True,
        )
        result.append(row)
        store.close()
Path("/lab/" + args.variant + "-results.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
