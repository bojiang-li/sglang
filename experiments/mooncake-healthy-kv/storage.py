"""Round-trip complete Qwen KV tensors using independent master, owner, writer and readers."""
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import threading

from mooncake.store import MooncakeDistributedStore


ROOT = Path("/job")
ADDRESS = "127.0.0.1:35189"


def memory_owner():
    client = MooncakeDistributedStore()
    assert client.setup("127.0.0.1", "P2PHANDSHAKE", 256 * 2**20, 8 * 2**20,
                        "tcp", "", ADDRESS) == 0
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_:stop.set())
    Path("/tmp/owner.ready").touch()
    stop.wait(240)
    client.close()


def get_adapter(revision):
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
    if revision == "candidate":
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
    else:
        from upstream_store import MooncakeStore
    settings = HiCacheStorageConfig(
        tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1,
        is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=True,
        model_name="Qwen3-0.6B", extra_config={
            "global_segment_size": 0, "metadata_server": "P2PHANDSHAKE",
            "master_server_address": ADDRESS, "local_hostname": "127.0.0.1",
            "device_name":"", "protocol":"tcp", "check_server":False,
            "local_buffer_size": 8 * 2**20,
        })
    return MooncakeStore(settings)


@contextlib.contextmanager
def registered_buffers(client, sizes, original=None):
    total = sum(sizes)
    buffer = ctypes.create_string_buffer(total)
    if original is not None:
        assert len(original) == total
        ctypes.memmove(buffer, original, total)
    addr = ctypes.addressof(buffer)
    assert client.register_buffer(addr, total) == 0
    offsets, offset = [], 0
    for n in sizes:
        offsets.append(addr + offset)
        offset += n
    try:
        yield buffer, offsets
    finally:
        assert client.unregister_buffer(addr) == 0


def pairs(items):
    return [items[i:i+2] for i in range(0, len(items), 2)]


def io(mode, revision, layout):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    sizes = manifest["sizes"]
    release = importlib.metadata.version("mooncake-transfer-engine-cuda13")
    writer = mode == "writer"
    adapter = get_adapter(revision)
    client = adapter.store
    keys = [f"test-layer-{i//2}-{'k' if i%2 == 0 else 'v'}" for i in range(len(sizes))]
    packed = layout == "packed"
    if packed:
        keys = [f"test-packed-layer-{i}" for i in range(len(sizes)//2)]
    original = (ROOT / "reference.bin").read_bytes() if writer else None
    with registered_buffers(client, sizes, original) as (buffer, ptrs):
        locations = pairs(ptrs) if packed else ptrs
        lengths = pairs(sizes) if packed else sizes
        if writer:
            assert adapter._put_batch_zero_copy_impl(keys, locations, lengths) == [0]*len(keys)
            assert list(client.batch_is_exist(keys)) == [1]*len(keys)
        else:
            receipts = adapter._get_batch_zero_copy_impl(keys, locations, lengths)
            expected = [sum(pair) for pair in lengths] if packed else lengths
            assert list(receipts) == expected, (receipts, expected)
            assert hashlib.sha256(buffer.raw).hexdigest() == manifest["sha256"]
            assert adapter.get(keys[0], locations[0], lengths[0])
            ctypes.memset(ctypes.addressof(buffer), 0, len(buffer))
            # In the legacy raw interface MHA counts each pair of input keys as one page.
            # Packed objects use a separate pair of pointers for each input key.
            complete_prefix = adapter.batch_get(keys, locations, lengths)
            assert complete_prefix == len(keys)//2, (complete_prefix, len(keys))
            restored = buffer.raw
            assert hashlib.sha256(restored).hexdigest() == manifest["sha256"]
            missing_idx = len(keys)//2
            missing = keys.copy()
            missing[missing_idx] = "absent-normal-no-such-key"
            prefix_before_miss = adapter.batch_get(missing, locations, lengths)
            assert prefix_before_miss == missing_idx//2
            assert not adapter.get(missing[missing_idx],locations[missing_idx],lengths[missing_idx])
            values = {"version":release, "sglang":revision, "layout":layout,
                      "objects":len(keys), "receipt_bytes":list(receipts), "complete_prefix":complete_prefix,
                      "contiguous_prefix_before_missing_key":prefix_before_miss,
                      "sha256":hashlib.sha256(restored).hexdigest(), "bytes":len(restored)}
            name = f"{release}-{revision}-{layout}"
            (ROOT / (name + ".bin")).write_bytes(restored)
            (ROOT / (name + ".json")).write_text(json.dumps(values, indent=2))
            print(json.dumps(values), flush=True)
    client.close()


if __name__ == "__main__":
    if sys.argv[1] == "owner":
        memory_owner()
    else:
        io(*sys.argv[1:])
