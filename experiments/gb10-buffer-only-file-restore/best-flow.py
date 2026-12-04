"""Release a real decoding slot after a queued cold read crosses a byte threshold."""

import importlib.util
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

lab = Path("/lab")
run = Path("/run-data")
spec = importlib.util.spec_from_file_location("sclient", lab / "sample-endpoint.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
rows = json.loads((lab / "prompts.json").read_text())
reference = json.loads((run / "writer-requests.json").read_text())
clock = time.monotonic


def body(ids, rid, new=8):
    return {
        "rid": rid,
        "input_ids": ids,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": new,
            "ignore_eos": True,
        },
        "return_logprob": True,
        "logprob_start_len": len(ids) - 1,
    }


def summary(ans):
    frame, tokens, first, elapsed, events = ans
    meta = frame["meta_info"]
    return {
        "tokens": tokens,
        "text": frame["text"],
        "first_token_seconds": first,
        "elapsed": elapsed,
        "cached_tokens": meta.get("cached_tokens"),
        "source": meta.get("cached_tokens_details"),
        "first_frame_tokens": next(x["n"] for x in events if x["n"]),
    }


if sys.argv[1] == "warm":
    x = summary(cl.sample_completion(body(rows[0]["ids"], "warm-best")))
    assert x["tokens"] == reference[0]["tokens"]
    print("best startup control", x, flush=True)
    sys.exit(0)

active = threading.Event()
blocker_frames = []


def hold_slot():
    # The blocker's first token differs from the two stored prompts.
    ids = [198, 17, 198, 18, 198, 19]
    req = Request(
        "http://127.0.0.1:19636/generate",
        data=json.dumps(body(ids, "hold-only-slot", 768)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=65) as response:
        for line in response:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            frame = json.loads(line[5:])
            meta = frame.get("meta_info") or {}
            n = meta.get("completion_tokens", 0)
            if n:
                active.set()
            blocker_frames.append((n, meta.get("finish_reason")))


result = {
    "limit": Path("/sys/fs/cgroup/io.max").read_text().strip(),
    "threshold": 140 * 1024 * 1024,
}
with ThreadPoolExecutor(max_workers=2) as pool:
    block = pool.submit(hold_slot)
    assert active.wait(20)
    start_io = cl.io_bytes()["rbytes"]
    t0 = clock()
    target = pool.submit(cl.sample_completion, body(rows[1]["ids"], "queued-best"))
    while not target.done() and not block.done() and clock() - t0 < 12:
        delta = cl.io_bytes()["rbytes"] - start_io
        if delta >= result["threshold"]:
            break
        time.sleep(0.003)
    result.update(
        {
            "rbytes_at_release": cl.io_bytes()["rbytes"] - start_io,
            "release_seconds": clock() - t0,
            "target_already_finished": target.done(),
            "blocker_already_finished": block.done(),
            "blocker_generated_at_release": blocker_frames[-1][0]
            if blocker_frames
            else None,
        }
    )
    result["release_reply"] = cl.request(
        "/abort_request", {"rid": "hold-only-slot"}
    ).decode()
    result["target"] = summary(target.result(timeout=35))
    block.result(timeout=25)
    result["blocker_finish"] = blocker_frames[-1]
result["target_reference_match"] = result["target"]["tokens"] == reference[1]["tokens"]
result["io_delta_after"] = cl.io_bytes()["rbytes"] - start_io
try:
    result["flush"] = cl.request("/flush_cache?timeout=8", timeout=15).decode().strip()
except Exception as exc:
    result["flush_error"] = str(exc)
result["next"] = summary(cl.sample_completion(body(rows[0]["ids"], "next-best")))
result["next_reference_match"] = result["next"]["tokens"] == reference[0]["tokens"]
(run / "best-flow.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
