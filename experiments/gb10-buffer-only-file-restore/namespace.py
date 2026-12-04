import json
import sys
from types import SimpleNamespace
from pathlib import Path
import torch

from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.hicache_storage import HiCacheFile, HiCacheStorageConfig

flavor=sys.argv[1]
pool=SimpleNamespace(storage_format_tag=None)
raw_name="Qwen3-0.6B" if flavor=="stream" else "Qwen3-0.6B-dtype_bfloat16"
derived=(storage_model_name(raw_name,pool,torch.bfloat16) if flavor=="stream" else storage_model_name(raw_name,pool))
cfg=HiCacheStorageConfig(tp_rank=0,tp_size=1,pp_rank=0,pp_size=1,attn_cp_rank=0,attn_cp_size=1,
    is_mla_model=False,is_page_first_layout=True,model_name=derived,enable_storage_metrics=False)
storage=HiCacheFile.__new__(HiCacheFile)
storage._init_config_suffix(cfg)
assert storage.config_suffix=="_Qwen3-0.6B-dtype_bfloat16_0_1",storage.config_suffix
print(flavor,raw_name,derived,storage.config_suffix,flush=True)
