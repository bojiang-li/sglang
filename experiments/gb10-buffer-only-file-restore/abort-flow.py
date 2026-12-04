"""Use HTTP and the reader container's own I/O counters to interrupt a real restore."""

import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

base = Path("/lab")
spec = importlib.util.spec_from_file_location(
    "buffer_client", base / "sample-endpoint.py"
)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)
run = Path("/run-data")
prompts = json.loads((base / "prompts.json").read_text())
cold_results = json.loads((run / "writer-requests.json").read_text())
clock = time.monotonic


def body(prompt, rid):
    return {
        "rid": rid,
        "input_ids": prompt["ids"],
        "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": len(prompt["ids"]) - 1,
    }


def compact(record):
    frame, tokens, first, elapsed, events = record
    meta = frame["meta_info"]
    return {
        "tokens": tokens,
        "text": frame["text"],
        "first_token_seconds": first,
        "seconds": elapsed,
        "cached_tokens": meta.get("cached_tokens"),
        "source": meta.get("cached_tokens_details"),
        "first_generated_event_tokens": next(x["n"] for x in events if x["n"]),
    }


mode = sys.argv[1]
if mode == "warm":
    out = compact(client.sample_completion(body(prompts[0], "control-fits")))
    assert (out["source"] or {}).get("storage") == 512 and out[
        "tokens"
    ] == cold_results[0]["tokens"]
    (run / "abort-warmup.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Warmup recovered 512 storage tokens.", flush=True)
    sys.exit(0)

rid = "oversized-mid-restore"
frames = []


def serve():
    request = Request(
        "http://127.0.0.1:19636/generate",
        data=json.dumps(body(prompts[1], rid)).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = clock()
    try:
        with urlopen(request, timeout=90) as response:
            code = response.status
            for line in response:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                obj = json.loads(raw)
                meta = obj.get("meta_info") or {}
                frames.append(
                    {
                        "s": clock() - started,
                        "tokens": meta.get("completion_tokens"),
                        "finish": meta.get("finish_reason"),
                        "error": obj.get("error"),
                    }
                )
            return {"status": code, "seconds": clock() - started, "frames": frames}
    except HTTPError as exc:
        return {
            "status": exc.code,
            "body": exc.read().decode()[:2048],
            "seconds": clock() - started,
            "frames": frames,
        }


start_io = client.io_bytes()
threshold = 140 * 1024 * 1024
result = {
    "device_read_limit": Path("/sys/fs/cgroup/io.max").read_text().strip(),
    "trigger_rbytes": threshold,
}
assert "rbps=67108864" in result["device_read_limit"]
with ThreadPoolExecutor(max_workers=1) as pool:
    future = pool.submit(serve)
    t0 = clock()
    while not future.done() and clock() - t0 < 75:
        delta = client.io_bytes()["rbytes"] - start_io["rbytes"]
        if delta >= threshold:
            result["rbytes_before_abort"] = delta
            result["elapsed_before_abort"] = clock() - t0
            result["frames_received_before_abort"] = len(frames)
            result["abort_response"] = client.request(
                "/abort_request", {"rid": rid}
            ).decode()
            result["abort_ack_seconds"] = clock() - t0
            break
        time.sleep(0.003)
    result["interrupted"] = future.result(timeout=25)
result["io_after_abort"] = client.io_bytes()["rbytes"] - start_io["rbytes"]
try:
    result["flush"] = (
        client.request("/flush_cache?timeout=8", timeout=15).decode().strip()
    )
except Exception as exc:
    result["flush_error"] = str(exc)
result["recovery"] = compact(
    client.sample_completion(body(prompts[1], "recover-after-abort"))
)
result["recovery_tokens_match"] = (
    result["recovery"]["tokens"] == cold_results[1]["tokens"]
)
(run / "abort-flow.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
