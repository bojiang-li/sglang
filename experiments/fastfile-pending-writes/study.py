"""Exercise FastFile set/get using real statvfs and real atomic files on tmpfs."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig

MIB = 1024 * 1024
BASE = "sglang.srt.mem_cache.storage.fast_file"
ROOT = Path("/lab")
DATA = Path("/case")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def avail():
    info = os.statvfs(DATA)
    return info.f_bavail * info.f_frsize


def make_store(cls, path, floor):
    cfg = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="lab-fast-file",
        extra_config={"min_free_space": floor, "stale_temp_age_s": 0},
    )
    return cls(cfg, file_path=str(path))


def payload(mib, number):
    return torch.full((mib * MIB,), number, dtype=torch.uint8)


def read_ok(store, key, size, byte):
    target = torch.empty(size, dtype=torch.uint8)
    got = store.get(key, target)
    return got is not None and bool(torch.all(target == byte))


def launch(name, fn):
    result = {}

    def run():
        try:
            result["value"] = fn()
        except BaseException as exc:
            result["error"] = repr(exc)

    t = threading.Thread(name=name, target=run, daemon=True)
    t.start()
    return t, result


def finish(job):
    t, result = job
    t.join(timeout=15)
    assert not t.is_alive() and "error" not in result, result
    return result["value"]


def cases(cls, scenario, path):
    initial = avail()
    assert initial == 16 * MIB, initial
    floor = 5 * MIB if scenario == "read_adopts_external" else 6 * MIB
    store = make_store(cls, path, floor)
    config_root = Path(store.file_path)
    reader = None
    read_stat_seen = threading.Event()
    allow_read_touch = threading.Event()
    writer_stage = threading.Event()
    allow_write = threading.Event()
    original_write = store._writev_exact
    stat_get = os.path.getsize
    key_a = "first"
    key_b = "other"
    while store._write_lock_for(
        store._get_suffixed_key(key_a)
    ) is store._write_lock_for(store._get_suffixed_key(key_b)):
        key_b += "x"
    if scenario == "read_adopts_external":
        early = make_store(cls, path, floor)
        assert early.set(key_a, payload(1, 11)) and store.exists(key_a)
        early.close()
        assert store._evictor.snapshot()["entries"] == 0

    def stat(path):
        result = stat_get(path)
        if (
            threading.current_thread().name == "adopt-reader"
            and not read_stat_seen.is_set()
        ):
            read_stat_seen.set()
            assert allow_read_touch.wait(15)
        return result

    def write(fd, buffers):
        is_first = threading.current_thread().name == "first-writer"
        if is_first and scenario == "flushed_before_commit":
            original_write(fd, buffers)
            writer_stage.set()
            assert allow_write.wait(15)
            return
        if is_first:
            writer_stage.set()
            assert allow_write.wait(15)
        return original_write(fd, buffers)

    phases = {}
    if scenario == "flushed_before_commit":
        assert store.set("victim", payload(3, 51))
        first, second = 4, 2
    else:
        first, second = 6, 6
    try:
        with (
            patch.object(store, "_writev_exact", side_effect=write),
            patch.object(os.path, "getsize", side_effect=stat),
        ):
            if scenario == "read_adopts_external":
                reader = launch("adopt-reader", lambda: read_ok(store, key_a, MIB, 11))
                assert read_stat_seen.wait(15)
            writer = launch(
                "first-writer", lambda: store.set(key_a, payload(first, 23))
            )
            assert writer_stage.wait(15)
            phases["before_second_free"] = avail()
            phases["before_adopt_accounted"] = store._evictor.snapshot()["total_bytes"]
            if reader:
                allow_read_touch.set()
                assert finish(reader)
            phases["before_second_accounted"] = store._evictor.snapshot()["total_bytes"]
            second_ok = store.set(key_b, payload(second, 34))
            phases["after_second_free"] = avail()
            allow_write.set()
            first_ok = finish(writer)
    finally:
        allow_read_touch.set()
        allow_write.set()
    pages = sorted((p.name, p.stat().st_size) for p in config_root.glob("*.bin"))
    fs = avail()
    record = {
        "scenario": scenario,
        "capacity": initial,
        "floor": floor,
        "free_after": fs,
        "under_floor": max(0, floor - fs),
        "first_ok": first_ok,
        "second_ok": second_ok,
        "first_bytes_verified": read_ok(store, key_a, first * MIB, 23),
        "second_bytes_verified": read_ok(store, key_b, second * MIB, 34)
        if second_ok
        else None,
        "victim_exists": store.exists("victim")
        if scenario == "flushed_before_commit"
        else None,
        "pages": pages,
        **phases,
    }
    assert record["first_bytes_verified"]
    if second_ok:
        assert record["second_bytes_verified"]
    store.close()
    return record


all_results = {}
for variant in json.loads((ROOT / "sources.json").read_text()):
    evictor = load(BASE + ".lru_file_evictor", ROOT / variant / "lru_file_evictor.py")
    engine = load(BASE + ".fast_file_store", ROOT / variant / "fast_file_store.py")
    assert engine.LRUFileEvictor is evictor.LRUFileEvictor
    runs = []
    for scenario in ("both_unwritten", "flushed_before_commit", "read_adopts_external"):
        with tempfile.TemporaryDirectory(dir=DATA, prefix="floor-") as path:
            result = cases(engine.HiCacheFastFile, scenario, path)
            print(
                variant,
                scenario,
                result["second_ok"],
                result["under_floor"],
                result["victim_exists"],
                flush=True,
            )
            runs.append(result)
    all_results[variant] = runs
    (ROOT / "results.json").write_text(json.dumps(all_results, indent=2) + "\n")
