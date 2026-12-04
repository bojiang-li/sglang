import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

root = Path("/lab")
run = Path("/run-data")
prompts = json.loads((root / "prompts.json").read_text())


def request(path, data=None, timeout=8):
    req = Request(
        "http://127.0.0.1:19636" + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            return response.read()
    except HTTPError as e:
        raise RuntimeError(
            f"HTTP {e.code}: {e.read().decode(errors='replace')[:800]}"
        ) from e


def io_bytes():
    totals = {"rbytes": 0, "wbytes": 0}
    stats = Path("/sys/fs/cgroup/io.stat")
    if not stats.is_file():
        return None
    for line in stats.read_text().splitlines():
        for field in line.split()[1:]:
            key, value = field.split("=")
            if key in totals:
                totals[key] += int(value)
    return totals


def sample_completion(body):
    body["stream"] = True
    req = Request(
        "http://127.0.0.1:19636/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    first_token = None
    frames = []
    token_ids = []
    finished = False
    start = time.monotonic()
    with urlopen(req, timeout=120) as response:
        for raw in response:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                finished = True
                break
            frame = json.loads(data)
            if "error" in frame:
                raise RuntimeError(frame["error"])
            info = frame["meta_info"]
            n = info.get("completion_tokens", 0)
            if n and first_token is None:
                first_token = time.monotonic() - start
            logs = info.get("output_token_logprobs") or []
            visible = [int(row[1]) for row in logs]
            if len(visible) == n:
                token_ids = visible
            elif len(token_ids) + len(visible) == n:
                token_ids.extend(visible)
            frames.append(
                {"frame": frame, "n": n, "stream_seconds": time.monotonic() - start}
            )
    assert finished and frames and first_token is not None
    return frames[-1]["frame"], token_ids, first_token, time.monotonic() - start, frames


def metrics():
    return [
        line
        for line in request("/metrics").decode().splitlines()
        if not line.startswith("#")
        and not "_bucket{" in line
        and not "_created" in line
        and any(
            x in line
            for x in (
                "cached_tokens",
                "storage_prefetch",
                "hicache",
                "prefetch_outcome",
            )
        )
    ]


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = []
    for prompt in prompts:
        before = metrics()
        body = {
            "input_ids": prompt["ids"],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": len(prompt["ids"]) - 1,
        }
        start_io = io_bytes()
        response, tokens, first, elapsed, frames = sample_completion(body)
        stop_io = io_bytes()
        (run / (stage + "-" + prompt["label"] + "-stream.json")).write_text(
            json.dumps(frames, indent=2) + "\n"
        )
        meta = response["meta_info"]
        assert len(tokens) == 8
        assert meta["prompt_tokens"] == len(prompt["ids"])
        after = metrics()
        changes = [x for x in after if x not in before]
        record = {
            "label": prompt["label"],
            "tokens": tokens,
            "text": response["text"],
            "prompt_tokens": meta["prompt_tokens"],
            "cached_tokens": meta.get("cached_tokens"),
            "cached_tokens_details": meta.get("cached_tokens_details"),
            "finish_reason": meta.get("finish_reason"),
            "request_seconds": elapsed,
            "cgroup_io_delta": {k: stop_io[k] - v for k, v in start_io.items()}
            if start_io and stop_io
            else None,
            "first_token_seconds": first,
            "first_generated_event_tokens": next(f["n"] for f in frames if f["n"]),
            "metric_changes": changes,
        }
        rows.append(record)
        (run / (stage + "-requests.json")).write_text(json.dumps(rows, indent=2) + "\n")
        print(
            f"{stage} {record['label']} cached={record['cached_tokens']} details={record['cached_tokens_details']} tokens={tokens}",
            flush=True,
        )
