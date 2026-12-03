"""Measure Mooncake master capacity while real SGLang backend ranks are mounted."""
import datetime
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

BUDGET = 64 * 2**20
ROOT = Path("/lab")


def get_metrics():
    with urlopen("http://127.0.0.1:35190/metrics",timeout=3) as resp:
        body = resp.read().decode()
    return {k: float(v) for k, v in re.findall(
        r"^([a-zA-Z_][a-zA-Z0-9_:]*(?:\{[^\n}]*\})?)\s+([0-9.eE+-]+)(?:\s|$)",body,re.MULTILINE)
            if "capacity" in k or "segment" in k}


def rank_run(rank, revision, shape, tp, dp, cp, pp):
    import torch.distributed as dist
    from sglang.srt.layers.dp_attention import initialize_dp_attention_flags, is_dp_attention_enabled
    from sglang.srt.managers.cache_controller import HiCacheController
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
    from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
    from sglang.srt.server_args import ServerArgs
    world = tp*pp
    dist.init_process_group("gloo",init_method="tcp://127.0.0.1:35191",rank=rank,
                            world_size=world,timeout=datetime.timedelta(seconds=55))
    args = ServerArgs(model_path="/model", device="cpu", tp_size=tp, pp_size=pp,
                      attn_dp_size=dp, attn_cp_size=cp, disable_overlap_schedule=True)
    publish(args,role="scheduler",ranks=SpawnRanks(world_rank=rank))
    initialize_dp_attention_flags(args)
    p = get_parallel()
    row = {"rank":rank, "tp_rank":p.tp_rank, "tp_size":p.tp_size, "pp_rank":p.pp_rank,
           "pp_size":p.pp_size, "attention_dp_rank":p.attn_dp_rank, "attention_dp_size":p.attn_dp_size,
           "attention_cp_rank":p.attn_cp_rank, "attention_cp_size":p.attn_cp_size,
           "attention_tp_rank":p.attn_tp_rank, "attention_tp_size":p.attn_tp_size,
           "dp_attention_enabled":is_dp_attention_enabled()}
    rows = [None]*world
    dist.all_gather_object(rows,row)
    group_ranks = {}
    for r in rows:
        group_id = (r["pp_rank"],r["attention_dp_rank"],r["attention_tp_rank"])
        group_ranks.setdefault(group_id,[]).append((r["attention_cp_rank"],r["rank"]))
    cp_group = None
    if cp > 1:
        for group_id in sorted(group_ranks):
            indices = [r for _,r in sorted(group_ranks[group_id])]
            group = dist.new_group(indices,backend="gloo")
            if rank in indices:
                cp_group = group
    controller = object.__new__(HiCacheController)
    # Capacity is initialized before any KV is registered. Provide only the model
    # layout metadata that the real controller queries at this stage.
    controller.mem_pool_device = object()
    controller.mem_pool_host = SimpleNamespace(layout="page_first_direct",storage_format_tag=None)
    controller.storage_host_pool = controller.mem_pool_host
    controller.attn_cp_group = cp_group
    controller.page_size = 8
    controller.enable_storage_metrics = False
    options = {"global_segment_size":BUDGET, "device_name":"", "protocol":"tcp",
               "metadata_server":"P2PHANDSHAKE", "master_server_address":"127.0.0.1:35189",
               "local_hostname":"127.0.0.1", "check_server":False}
    scratch = Path("/tmp/sgl-private-rank-ssd")
    ssd_probe = revision in ("latest", "ssd")
    use_disk = ssd_probe and (revision == "ssd" or shape == "directtp4")
    if use_disk:
        assert scratch.is_dir() and scratch.is_mount()
        options.update(enable_ssd_offload=True, ssd_offload_path=str(scratch))
    linker = None
    if shape.startswith("direct"):
        from direct import create_linker
        # All direct-linker cases run PP=1. Use real Gloo attention-TP groups
        # with the same member order as the scheduler topology.
        assert pp == 1
        group_ranks = {}
        for r in rows:
            group_id = (r["attention_dp_rank"],r["attention_cp_rank"])
            group_ranks.setdefault(group_id,[]).append((r["attention_tp_rank"],r["rank"]))
        local_tp = None
        for group_id in sorted(group_ranks):
            indices = [r for _,r in sorted(group_ranks[group_id])]
            group = dist.new_group(indices,backend="gloo")
            if rank in indices:
                local_tp = group
        linker = create_linker(args,p,dist.group.WORLD,cp_group,local_tp,options)
        adapter = linker.storage
        cfg = adapter.storage_config
        if ssd_probe:
            row["object_suffixes"] = {name.value:suffix for name,suffix in adapter.pool_suffixes.items()}
            row["storage_dp_rank"] = cfg.dp_rank
            row["storage_tp_rank"] = cfg.tp_rank
            row["storage_cp_rank"] = cfg.attn_cp_rank
            if os.environ.get("CHECK_OBJECT_KEYS"):
                from direct import check_kv_namespace
                row.update(check_kv_namespace(linker,rank))
    else:
        cfg = controller._generate_storage_config("qwen3-topology",options)
        adapter = MooncakeStore(cfg)
    row["storage_tp_size"] = cfg.tp_size
    row["storage_cp_size"] = cfg.attn_cp_size
    row["storage_dp_size"] = getattr(cfg,"dp_size",None)
    row["storage_physical_tp_size"] = getattr(cfg,"physical_tp_size",None)
    dist.barrier()
    if rank == 0:
        assert adapter.store.put("normal-rank-roundtrip",b"four rank experiment") == 0
    dist.barrier()
    assert adapter.store.get("normal-rank-roundtrip") == b"four rank experiment"
    dist.all_gather_object(rows,row)
    if rank == 0:
        deadline = time.monotonic()+15
        metrics = {}
        while time.monotonic() < deadline:
            metrics = get_metrics()
            if metrics.get("master_total_capacity_bytes",0) > 0:
                break
            time.sleep(.3)
        total = int(metrics["master_total_capacity_bytes"])
        segments = sorted(int(value) for key,value in metrics.items() if key.startswith("segment_total_capacity_bytes{"))
        assert len(segments)==world and sum(segments)==total and total>0, metrics
        result = {"sglang":revision, "shape":shape,"configured_bytes":BUDGET,
                  "master_total_capacity_bytes":total,"segment_total_capacity_bytes":segments,
                  "master_mount_segment_requests_total":int(metrics["master_mount_segment_requests_total"]),
                  "workers":rows,"all_workers_read_object":True}
        if ssd_probe:
            result["ssd_enabled"] = use_disk
            if use_disk:
                actual = sorted(p.name for p in scratch.iterdir() if p.is_dir())
                expected = sorted(f"rank_{r['attention_dp_rank']}_{r['attention_tp_rank']}_{r['pp_rank']}_{r['attention_cp_rank']}" for r in rows)
                assert len(set(expected)) == world and actual == expected, (expected, actual)
                result["ssd_directories"] = actual
        prefix = "keys-" if os.environ.get("CHECK_OBJECT_KEYS") else ""
        (ROOT / f"{prefix}{revision}-{shape}.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    dist.barrier()
    if linker:
        linker.close()
    adapter.store.close()
    dist.destroy_process_group()


def main():
    revision, shape = sys.argv[1:]
    tp,dp,cp,pp = {"tp4":(4,1,1,1), "dp4":(4,4,1,1), "dp2":(4,2,1,1), "dp2cp2":(4,2,2,1),
                   "cp2":(4,1,2,1), "dp2pp2":(2,2,1,2)}[shape.removeprefix("direct")]
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=rank_run,args=(r,revision,shape,tp,dp,cp,pp)) for r in range(tp*pp)]
    for worker in workers:
        worker.start()
    deadline = time.monotonic()+220
    try:
        for worker in workers:
            worker.join(max(0,deadline-time.monotonic()))
        assert all(p.exitcode == 0 for p in workers), [p.exitcode for p in workers]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(5)


if __name__ == "__main__":
    main()
