"""Instantiate the production MooncakeDirectLinker with small real CPU-resident DSA pools."""
import torch
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import MooncakeDirectLinker
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType


def create_linker(args, p, tp_group, cp_group, local_tp_group, options):
    page = 64
    pool = DSATokenToKVPool(size=128,page_size=page,kv_lora_rank=512,dtype=torch.bfloat16,
                            qk_rope_head_dim=64,layer_num=1,device="cpu",index_head_dim=128,
                            enable_memory_saver=False,kv_cache_dim=576)
    allocator = PagedTokenToKVPoolAllocator(128,page,torch.bfloat16,"cpu",pool,False)
    params = CacheInitParams(disable=False,req_to_token_pool=ReqToTokenPool(2,128,"cpu",False),
                             token_to_kv_pool_allocator=allocator,page_size=page,
                             tp_cache_group=tp_group,attn_tp_cache_group=local_tp_group,
                             attn_cp_cache_group=cp_group,attn_cp_size=p.attn_cp_size,
                             attn_cp_rank=p.attn_cp_rank,pp_size=p.pp_size,pp_rank=p.pp_rank)
    return MooncakeDirectLinker(args,params,components={ComponentType.FULL},
                                extra_config={**options,"load_mode":"all_layers","linker_load_threads":1})


def check_kv_namespace(linker, rank):
    import ctypes
    from sglang.srt.mem_cache.hicache_storage import PoolTransfer
    adapter = linker.storage
    indices = torch.arange(linker.page_size, dtype=torch.int64)
    transfers, regions, names = [], [], {}
    for i, (name, entry) in enumerate(linker.pools.items()):
        transfer = PoolTransfer(name=name, host_indices=indices, keys=[f"rank-{rank}-page"])
        transfers.append(transfer)
        raw_keys, _ = adapter._get_hybrid_page_component_keys(["common-page"], transfer)
        names[name.value] = adapter._tag_keys(raw_keys)
        pointers, sizes = entry.get_page_buffer_meta(indices)
        for addr, size in zip(pointers, sizes):
            assert isinstance(addr, int) and size > 0
            byte = 1 + rank * 8 + i
            ctypes.memset(addr, byte, size)
            regions.append((addr, size, byte))
    assert len(names) >= 2 and regions
    expected = {transfer.name:[True] for transfer in transfers}
    assert adapter.batch_set_v2(transfers) == expected
    for addr, size, _ in regions:
        ctypes.memset(addr, 0, size)
    assert adapter.batch_get_v2(transfers) == expected
    for addr, size, byte in regions:
        assert ctypes.string_at(addr, size) == bytes([byte]) * size
    return {"common_physical_keys": names, "verified_region_bytes": sum(size for _,size,_ in regions)}
