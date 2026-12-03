import json
from array import array
from pathlib import Path

from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
context = "Lena keeps a notebook about the small observatory near the lake. The code written on the blue door is 3187. "
suffix = " What number is written on the blue door? Answer with the number only."
tail = tok.encode(suffix, add_special_tokens=False)
ids = tok.encode(context * 12, add_special_tokens=False)[: 129 - len(tail)] + tail
assert len(ids) == 129 and len(tail) < 100
page = 16
hashes = get_storage_hash_str(RadixKey(array("q", ids[:128])), None, page_size=page)
assert len(hashes) == 8
Path("/data/prompt.json").write_text(
    json.dumps(
        {"ids": ids, "text": tok.decode(ids), "page_size": page, "hashes": hashes}
    )
)
