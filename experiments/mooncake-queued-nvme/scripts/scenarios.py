import collections
import json
import time
from pathlib import Path
from urllib.request import urlopen


def counters():
    with urlopen("http://127.0.0.1:35190/metrics",timeout=3) as stream:
        lines=stream.read().decode().splitlines()
    result={}
    for line in lines:
        if not line.startswith("#") and "{" not in line and any(word in line for word in ("offload","promot","evict")):
            parts=line.split()
            if len(parts)==2:
                result[parts[0]]=float(parts[1])
    return result


def residency(descriptors):
    found=collections.Counter()
    for items in descriptors.values():
        complete={kind for kind,status in items if status=="COMPLETE"}
        if "MEMORY" in complete:
            found["memory"]+=1
        elif "LOCAL_DISK" in complete:
            found["disk_only"]+=1
        else:
            found["missing_or_incomplete"]+=1
    return dict(found)


def execute(lab):
    report={"arm":lab.arm,"sglang":"11081309e181089e1928371f3b193bf6741a8752","native_version":"0.3.14","page":lab.PAGE,"layers":lab.LAYERS}
    path=Path("/nvme/result.json")
    def save():
        path.write_text(json.dumps(report,indent=2)+"\n")

    kept=[]
    totals=collections.Counter()
    for seed in range(1,43):
        hashed=lab.hashes(lab.request(seed))
        physical=[]
        ok=True
        for j,page in enumerate(hashed):
            done,names,size=lab.write_page(page,seed*3+j)
            totals["page_writes_attempted"]+=1
            if not done:
                ok=False
                break
            totals["successful_page_writes"]+=1
            totals["successful_page_bytes"]+=size
            physical.extend(names)
        if ok:
            kept.append((seed,hashed,physical))
        if seed%6==0:
            time.sleep(.7)
    assert kept
    all_keys=[k for _,_,names in kept for k in names]
    # Descriptor queries renew leases on resident objects. Allow both the TTL and
    # the file worker heartbeat to pass before inspecting the resident set.
    time.sleep(4)
    for i in range(11):
        state=lab.describe(all_keys)
        choices=[(residency({k:state[k] for k in names}),seed,hashed,names) for seed,hashed,names in kept]
        cold=[item for item in choices if item[0].get("disk_only") and not item[0].get("missing_or_incomplete")]
        if len(cold)>=3:
            break
        if i<7:
            # Bounded background traffic through the normal store API to induce
            # eviction. Each iteration writes at most 8 MiB of owned data.
            payload=bytes([i+1])*(1024*1024)
            for k in range(8):
                if lab.store.put(f"traffic-{i}-{k}",payload)==0:
                    totals["background_bytes"]+=len(payload)
        time.sleep(2)
    report.update(totals)
    report["valid_requests"]=len(kept)
    report["residency_before"]=residency(state)
    report["cold_requests"]=len(cold)
    report["raw_replica_states_before"]=dict(collections.Counter("|".join(sorted(kind+":"+status for kind,status in vals)) for vals in state.values()))
    report["nvme_files_before"]=[{"name":str(f.relative_to("/nvme/worker")),"bytes":f.stat().st_size} for f in Path("/nvme/worker").rglob("*") if f.is_file()]
    save()
    print("COLD",json.dumps({k:v for k,v in report.items() if k!="nvme_files_before"}),flush=True)
    assert len(cold)>=3,(len(cold),report["residency_before"])
    # Prefer entirely SSD resident pages first and a mixed request when one is available.
    cold.sort(key=lambda c:c[0].get("disk_only",0),reverse=True)
    representative=cold[0]
    mixed=next((c for c in cold[1:] if c[0].get("memory")),cold[1])
    cancel=next(c for c in cold if c[1] not in (representative[1],mixed[1]))
    slots0=lab.allocator.available_size()
    def occupancy():
        return [lab.allocator.available_size(),lab.cache.protected_size(),lab.cache.linker.prefetch_size(lab.PoolName.KV),lab.cache.host_pool_group is None]
    expected=[slots0,0,0,True]
    assert occupancy()==expected
    def enqueue(item,attempt=0,rid=None):
        req=lab.request(item[1],attempt,rid)
        t=time.perf_counter()
        lab.scheduler._prefetch_kvcache(req)
        elapsed=1000*(time.perf_counter()-t)
        return req,elapsed
    def drain(req,limit):
        start=time.perf_counter()
        samples=[]
        while True:
            lab.cache.check_hicache_events()
            ready=lab.cache.check_prefetch_progress(req.cache_request_handle)
            slots=occupancy()
            assert slots==expected,slots
            samples.append((time.perf_counter()-start,ready))
            if ready or samples[-1][0] > limit:
                break
            time.sleep(.005)
        return {"admitted":ready,"checks":len(samples),"elapsed_ms":1000*samples[-1][0],"slots":slots}

    before=counters()
    for label,item in (("cold",representative),("mixed",mixed)):
        _,seed,hashed,names=item
        desc0=lab.describe(names)
        req,elapsed=enqueue(item)
        pending=req.cache_request_handle in lab.cache.linker.store_prefetches
        assert occupancy()==expected
        progress=drain(req,1.5 if lab.arm=="disabled" else 12)
        desc1=lab.describe(names)
        result={"seed":seed,"before":residency(desc0),"after":residency(desc1),"raw_before":desc0,"raw_after":desc1,"queued":pending,"enqueue_ms":elapsed,**progress}
        if progress["admitted"] and not result["after"].get("missing_or_incomplete"):
            if lab.arm in ("fixed","ready"):
                result["layer_wise"]=lab.verify_layerwise(req,hashed,seed)
            result["verified_bytes"]=sum(lab.check_page(key,seed*3+j) for j,key in enumerate(hashed))
        else:
            lab.cache.linker.release_request(req.cache_request_handle)
        report[label]=result
        save()
    _,seed,hashed,names=cancel
    request,elapsed=enqueue(cancel,rid="can-retry")
    old=request.cache_request_handle
    initially_pending=old in lab.cache.linker.store_prefetches
    lab.cache.linker.release_request(old)
    assert old not in lab.cache.linker.store_prefetches and request.rid not in lab.linker.pending_prefetches
    req2,elapsed2=enqueue(cancel,attempt=1,rid="can-retry")
    retry=drain(req2,1.5 if lab.arm=="disabled" else 12)
    report["cancel_and_retry"]={"seed":seed,"original_queued":initially_pending,"retired_handle_ready":lab.cache.check_prefetch_progress(old),"enqueue_ms":elapsed,"retry_enqueue_ms":elapsed2,**retry}
    lab.cache.linker.release_request(req2.cache_request_handle)
    warm_req,elapsed=enqueue(representative,rid="warm-control")
    report["warm_control"]={"queued":warm_req.cache_request_handle in lab.cache.linker.store_prefetches,"enqueue_ms":elapsed,"residency":residency(lab.describe(representative[3]))}
    lab.cache.linker.release_request(warm_req.cache_request_handle)
    after=counters()
    report["counter_delta"]={key:v-before.get(key,0) for key,v in after.items() if v!=before.get(key,0)}
    report["final_occupancy"]=occupancy()
    report["request_state_at_end"]={"wrapped":len(lab.cache.linker.store_prefetches),"native":len(lab.linker.pending_prefetches)}
    save()
    print("RESULT",json.dumps(report,sort_keys=True),flush=True)
