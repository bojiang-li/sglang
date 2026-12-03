import ctypes
import json
import sys
import time
from array import array
from pathlib import Path

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import MooncakeDirectLinker
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

PAGE=64
LAYERS=8
CAPACITY=PAGE*8
NSEG=32*2**20
arm=sys.argv[1]
options={"global_segment_size":NSEG,"local_buffer_size":64*2**20,"device_name":"","protocol":"tcp",
         "metadata_server":"P2PHANDSHAKE","master_server_address":"127.0.0.1:35189","local_hostname":"127.0.0.1",
         "check_server":False,"load_mode":"layer_wise","linker_load_threads":1,"enable_ssd_offload":True,
         "enable_ssd_prefetch":arm not in ("disabled","fixed"),"ssd_offload_path":"/nvme/worker"}
args = ServerArgs(model_path="/model",device="cpu",disable_overlap_schedule=True)
publish(args,role="scheduler",ranks=SpawnRanks(world_rank=0))
pool=DSATokenToKVPool(size=CAPACITY,page_size=PAGE,kv_lora_rank=512,dtype=torch.bfloat16,qk_rope_head_dim=64,
                      layer_num=LAYERS,device="cpu",index_head_dim=128,enable_memory_saver=False,kv_cache_dim=576)
allocator=PagedTokenToKVPoolAllocator(CAPACITY,PAGE,torch.bfloat16,"cpu",pool,False)
params=CacheInitParams(disable=False,req_to_token_pool=ReqToTokenPool(4,512,"cpu",False),
                       token_to_kv_pool_allocator=allocator,page_size=PAGE,
                       tree_slots=(TreeSlot(component=ComponentType.FULL.name,family=TREE_TOKEN),),tree_core_backend="python")
cache=UnifiedRadixCache(params)
linker=MooncakeDirectLinker(args,params,components={ComponentType.FULL},extra_config=options)
linker.prefetch_policy="wait_complete"
cache.init_cache_linker(linker)
scheduler=object.__new__(Scheduler)
scheduler.tree_cache=cache
scheduler.enable_unified_cache_external_linker=True
adapter=linker.storage
store=adapter.store
indexes=torch.arange(PAGE,PAGE*2,dtype=torch.int64)

def request(seed,attempt=0,rid=None):
    rid=rid or f"req-{seed}"
    req=Req(rid=rid, origin_input_text=None, origin_input_ids=array("q",range(seed*256,seed*256+3*PAGE+1)),
            sampling_params=SamplingParams(max_new_tokens=1))
    req.cache_request_handle=CacheRequestHandle(rid,attempt)
    return req

def hashes(req):
    req.refresh_fill_ids()
    tokens=req.full_untruncated_fill_ids
    key=RadixKey(tokens,extra_key=req.extra_key,cache_salt=req.cache_salt,limit=req._compute_max_prefix_len(len(tokens)))
    result=cache.match_prefix(MatchPrefixParams(key=key,cow_mamba=False))
    keys=cache.linker._tail_hashes(key,result,result.device_prefix_len)
    assert len(keys)==3
    return keys

def page_regions(page_key,number):
    transfers,regions,physical=[],[],[]
    for i,(name,entry) in enumerate(linker.pools.items()):
        transfer=PoolTransfer(name=name, host_indices=indexes, keys=[page_key])
        transfers.append(transfer)
        raw_keys,_=adapter._get_hybrid_page_component_keys([page_key],transfer)
        physical.extend(adapter._tag_keys(raw_keys))
        ptrs,sizes=entry.get_page_buffer_meta(indexes)
        regions.extend((addr,size,1+(number*3+i)%250) for addr,size in zip(ptrs,sizes))
    return transfers,regions,physical

def write_page(page_key,number):
    transfers,regions,physical=page_regions(page_key,number)
    for addr,size,byte in regions:
        ctypes.memset(addr,byte,size)
    statuses=adapter.batch_set_v2(transfers)
    return all(statuses.get(t.name)==[True] for t in transfers),physical,sum(size for _,size,_ in regions)

def check_page(page_key,number):
    transfers,regions,_=page_regions(page_key,number)
    for addr,size,_ in regions:
        ctypes.memset(addr,0,size)
    assert adapter.batch_get_v2(transfers)=={t.name:[True] for t in transfers}
    for addr,size,byte in regions:
        assert ctypes.string_at(addr,size)==bytes([byte])*size
    return sum(size for _,size,_ in regions)

def verify_layerwise(req,hashed,seed):
    slots=allocator.alloc(len(hashed)*PAGE)
    assert slots is not None and len(slots)==len(hashed)*PAGE
    regions=[]
    for j,key in enumerate(hashed):
        section=slots[j*PAGE:(j+1)*PAGE]
        for i,(name,entry) in enumerate(linker.pools.items()):
            addresses,sizes=entry.get_page_buffer_meta(entry.translate_indices(section))
            for addr,size in zip(addresses,sizes):
                ctypes.memset(addr,0,size)
                regions.append((addr,size,1+((seed*3+j)*3+i)%250))
    read_before=store.get_offload_rpc_read_count()
    assert linker.load(req.rid,[PoolTransfer(name=PoolName.KV,device_indices=slots,keys=hashed)])
    index=linker.start_layer_wise_loading()
    assert index>=0
    linker.layer_done_counter.set_consumer(index)
    for layer in range(LAYERS):
        linker.layer_done_counter.wait_until(layer)
    landed=linker.finish_layer_wise_loading(index)
    read_after=store.get_offload_rpc_read_count()
    if landed:
        for addr,size,byte in regions:
            assert ctypes.string_at(addr,size)==bytes([byte])*size
    allocator.free(slots)
    return {"landed":landed,"verified_bytes":sum(size for _,size,_ in regions) if landed else 0,
            "native_offload_rpc_reads":read_after-read_before,"restored_layers":LAYERS if landed else 0}

def describe(physical):
    result=store.batch_get_replica_desc(physical)
    return {k:[("MEMORY" if v.is_memory_replica() else "LOCAL_DISK" if v.is_local_disk_replica() else "DISK" if v.is_disk_replica() else "OTHER",
                v.status.name) for v in result.get(k,[])] for k in physical}

def main():
    req=request(1)
    keys=hashes(req)
    ok,physical,byte_count=write_page(keys[0],3)
    assert ok
    print("PROVISION",json.dumps({"keys":physical,"descriptors":describe(physical),"bytes":byte_count,"slots":allocator.available_size(),"host_pool":bool(cache.host_pool_group)}),flush=True)
    assert check_page(keys[0],3)==byte_count
    if arm=="provision":
        return
    from scenarios import execute
    execute(sys.modules[__name__])

try:
    main()
finally:
    linker.close()
    store.close()
