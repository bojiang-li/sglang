"""Exercise actual SGLang page-first MHA host pools with model-generated K and V."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from sglang.srt.mem_cache.device_pool_info import KVBufferLayout, KVBuffers, MHABufferInfo
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.base import host_memory_budget_scope
from storage import get_adapter


ROOT = Path("/job")
HEADS, WIDTH, PAGE = 8, 128, 8


def pool_for(layers, tokens):
    pages = (tokens + PAGE - 1) // PAGE
    capacity = (pages + 1) * PAGE
    groups = [tuple(torch.empty(capacity, HEADS, WIDTH, dtype=torch.bfloat16)
                    for _ in range(layers)) for _ in range(2)]
    k, v = groups
    buffers = KVBuffers(k=k, v=v, k_data_ptrs=torch.tensor([t.data_ptr() for t in k]),
                        v_data_ptrs=torch.tensor([t.data_ptr() for t in v]),
                        layout=KVBufferLayout.NHD)
    info = MHABufferInfo(buffers=buffers, page_size=PAGE, head_num=HEADS, head_dim=WIDTH,
                         v_head_dim=WIDTH, dtype=torch.bfloat16, device=torch.device("cpu"))
    return MHATokenToKVPoolHost(
        info, host_to_device_ratio=1.0, host_size=0, page_size=PAGE, layout="page_first_direct",
        pin_memory=False, device_capacity_tokens=capacity, start_layer=0, end_layer=layers,
        host_token_capacity=capacity), pages


def main():
    mode, revision, role = sys.argv[1:]
    manifest = json.loads((ROOT / "manifest.json").read_text())
    tokens, layers = manifest["prefix_tokens"], manifest["number_of_layers"]
    assert set(manifest["sizes"]) == {HEADS * WIDTH * tokens * 2}
    # An explicit 16 MiB rank budget inside the 4 GiB disposable CPU container.
    with host_memory_budget_scope(16 * 2**20):
        host, pages = pool_for(layers, tokens)
    written = (ROOT / "reference.bin").read_bytes()
    cells = torch.frombuffer(bytearray(written),dtype=torch.bfloat16).reshape(
        layers, 2, HEADS, tokens, WIDTH)
    assert pages > 1
    indices = torch.arange(pages * PAGE,dtype=torch.int64)
    keys = [f"pool-page-{page}" for page in range(pages)]
    adapter = get_adapter(revision)
    if role == "v1":
        adapter.register_mem_pool_host(host)
    else:
        # Qwen3 tensors represent the draft MHA storage pool, isolated from the target.
        adapter.register_mem_host_pool_v2(host, PoolName.DRAFT)
    host.kv_buffer.zero_()
    if mode == "writer":
        for i in range(tokens):
            host.kv_buffer[:, i//PAGE, :, i%PAGE].copy_(cells[:, :, :, i].transpose(0,1))
        if role == "v1":
            hits = adapter.batch_set_v1(keys,indices)
        else:
            hits = adapter.batch_set_v2([PoolTransfer(name=PoolName.DRAFT,keys=keys,host_indices=indices)])[PoolName.DRAFT]
        assert hits == [True] * pages, hits
    else:
        if role == "v1":
            hits = adapter.batch_get_v1(keys,indices)
        else:
            hits = adapter.batch_get_v2([PoolTransfer(name=PoolName.DRAFT,keys=keys,host_indices=indices)])[PoolName.DRAFT]
        assert hits == [True] * pages, hits
        restored_tensor = torch.stack([host.kv_buffer[:,i//PAGE,:,i%PAGE].transpose(0,1) for i in range(tokens)],dim=3)
        restored = restored_tensor.contiguous().view(torch.uint8).numpy().tobytes()
        assert restored == written
        missing = list(keys)
        missing[1] = "absent-page"
        if role == "v1":
            misses = adapter.batch_get_v1(missing,indices)
        else:
            misses = adapter.batch_get_v2([PoolTransfer(name=PoolName.DRAFT,keys=missing,host_indices=indices)])[PoolName.DRAFT]
        expected = [i != 1 for i in range(pages)]
        assert misses == expected, misses
        name = f"native-pool-{revision}-{role}"
        report = {"revision":revision,"role":role,"native_pool":type(host).__name__,
                  "native_layout":host.layout,"actual_cache_bytes":len(restored),"tokens":tokens,
                  "pages":pages,"page_size":PAGE,"hits":hits,"middle_missing":misses,
                  "sha256":hashlib.sha256(restored).hexdigest()}
        (ROOT / (name + ".json")).write_text(json.dumps(report,indent=2))
        (ROOT / (name + ".bin")).write_bytes(restored)
        print(json.dumps(report),flush=True)
    adapter.store.close()


if __name__ == "__main__":
    main()
