import json
from array import array
from pathlib import Path

from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str

for prompt in json.loads(Path("/lab/prompts.json").read_text()):
    ids = prompt["ids"]
    full = (len(ids) // 16) * 16
    generated = get_storage_hash_str(RadixKey(array("q", ids[:full])), page_size=16)
    assert generated == prompt["page_hashes"], (prompt["label"], generated[:1], prompt["page_hashes"][:1])
    print(f"{prompt['label']} matched every one of {len(generated)} production page hashes", flush=True)
