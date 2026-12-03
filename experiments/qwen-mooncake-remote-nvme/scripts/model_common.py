import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path("/data")
PY = sys.executable
arm = sys.argv[1]
report = {
    "model": "Qwen/Qwen3-0.6B",
    "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "engine_source": "4b706f8fa5331c877f01b5597614558cef511ad7",
    "prefetch": "off",
    "mha_adapter": "sgl-project/sglang#49713@35d15eea5f773283b76c1bc91218917c96c41116 (two production pool files)",
    "runs": [],
}


def save():
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def start(name, argv):
    print("Starting", name, flush=True)
    with (ROOT / (name + ".log")).open("w") as out:
        return subprocess.Popen(
            argv, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )


def end(p):
    if p is None or p.poll() is not None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=18)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=5)


def wait_ready(p, condition, limit, label):
    t = time.perf_counter()
    while time.perf_counter() - t < limit:
        if p.poll() is not None:
            raise RuntimeError(f"{label} exited {p.returncode}")
        try:
            if condition():
                return time.perf_counter() - t
        except (OSError, ValueError):
            pass
        time.sleep(0.4)
    raise TimeoutError(label)


def req(path, body=None, timeout=100):
    r = Request(
        "http://127.0.0.1:18767" + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(r, timeout=timeout) as resp:
            return resp.read()
    except HTTPError as e:
        raise RuntimeError(f"{e.code} {e.read().decode()[:550]}") from e


sequence = 0
provider = None


def command(op, **kwargs):
    global sequence
    f = ROOT / f"command-{sequence}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"op": op, **kwargs}))
    tmp.replace(f)
    reply = ROOT / f"reply-{sequence}.json"
    wait_ready(provider, reply.exists, 50, "provider reply")
    sequence += 1
    return json.loads(reply.read_text())


def engine_argv():
    opts = {
        "master_server_address": "127.0.0.1:35189",
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "tcp",
        "local_hostname": "127.0.0.1",
        "device_name": "",
        "global_segment_size": 0,
        "local_buffer_size": 32 * 2**20,
        "check_server": False,
        "load_mode": "layer_wise",
        "prefetch_policy": "wait_complete",
        "enable_ssd_prefetch": False,
    }
    argv = [
        PY,
        "-m",
        "sglang.launch_server",
        "--model-path",
        "/model",
        "--served-model-name",
        "Qwen3-0.6B",
        "--host",
        "127.0.0.1",
        "--port",
        "18767",
        "--device",
        "cpu",
        "--dtype",
        "bfloat16",
        "--page-size",
        "16",
        "--disable-overlap-schedule",
        "--context-length",
        "512",
        "--max-total-tokens",
        "1024",
        "--chunked-prefill-size",
        "256",
        "--max-running-requests",
        "1",
        "--skip-server-warmup",
        "--enable-metrics",
        "--enable-cache-report",
        "--enable-unified-cache-external-linker",
        "--unified-cache-external-linker-backend",
        "mooncake",
        "--unified-cache-external-linker-config",
        json.dumps(opts),
    ]
    return argv


def metric():
    s = req("/metrics", timeout=5).decode().splitlines()
    return [
        row
        for row in s
        if row.startswith("sglang:")
        and any(word in row for word in ("linker_", "cached_tokens"))
        and "bucket{" not in row
        and "_created" not in row
    ]


def generate(stage, ids):
    t = time.perf_counter()
    body = {
        "input_ids": ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
        "return_logprob": True,
        "logprob_start_len": len(ids) - 1,
    }
    reply = json.loads(req("/generate", body, timeout=100))
    meta = reply["meta_info"]
    tokens = [int(row[1]) for row in meta["output_token_logprobs"]]
    result = {
        "stage": stage,
        "pid": worker.pid,
        "elapsed_s": time.perf_counter() - t,
        "text": reply["text"],
        "tokens": tokens,
        "prompt_tokens": meta["prompt_tokens"],
        "cached_tokens": meta.get("cached_tokens"),
        "cached_tokens_details": meta.get("cached_tokens_details"),
        "finish": meta.get("finish_reason"),
        "metrics": metric(),
    }
    assert len(tokens) == 8 and meta["prompt_tokens"] == len(ids), result
    report["runs"].append(result)
    save()
    print(
        "GENERATED",
        stage,
        tokens,
        result["cached_tokens"],
        result["cached_tokens_details"],
        flush=True,
    )
    return result
