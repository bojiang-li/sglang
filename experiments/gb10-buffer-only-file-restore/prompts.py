import hashlib
import json
import struct
import sys
from pathlib import Path
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("/model/tokenizer.json")
contexts = {
    "fits": (
        513,
        "Apricot trees grow by the river in the valley. The blue gate has the number 3187. ",
    ),
    "oversized": (
        2049,
        "Museum curators in the old city label each exhibit. The green display has the number 4926. ",
    ),
}
requests = []
for label, (size, text) in contexts.items():
    body = tokenizer.encode(text * 220, add_special_tokens=False).ids
    tail = tokenizer.encode(
        " What number did the note give? The number is", add_special_tokens=False
    ).ids
    ids = body[: size - len(tail)] + tail
    assert len(ids) == size
    digest = b""
    hashes = []
    for start in range(0, len(ids) - 15, 16):
        chunk = ids[start : start + 16]
        digest = hashlib.sha256(digest + struct.pack("<16I", *chunk)).digest()
        hashes.append(digest.hex())
    requests.append({"label": label, "ids": ids, "page_hashes": hashes})
assert requests[0]["ids"][0] != requests[1]["ids"][0]
assert set(requests[0]["page_hashes"]).isdisjoint(requests[1]["page_hashes"])
Path(sys.argv[1]).write_text(json.dumps(requests))
print(
    [(item["label"], len(item["ids"]), len(item["page_hashes"])) for item in requests]
)
