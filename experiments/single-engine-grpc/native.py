"""Typed loopback client for the pinned SGLang native service."""
import json
import time
from http.client import HTTPConnection
from pathlib import Path
from uuid import uuid4

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


BASE = "sglang.api.v1"
path = f"/{BASE}.SglangService/"
pool = descriptor_pool.DescriptorPool()
for desc in descriptor_pb2.FileDescriptorSet.FromString(Path("/lab/native/service.desc").read_bytes()).file:
    pool.Add(desc)


def message(name):
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(f"{BASE}.{name}"))


class Worker:
    def __init__(self, port=18731):
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.generate = self.channel.unary_stream(
            path + "Generate", request_serializer=message("GenerateRequest").SerializeToString,
            response_deserializer=message("GenerateStreamItem").FromString)
        self.abort = self.channel.unary_unary(
            path + "Abort", request_serializer=message("AbortRequest").SerializeToString,
            response_deserializer=message("AbortResponse").FromString)


def request(n_tokens, stream, label):
    req = message("GenerateRequest")(stream=stream)
    req.rid.one = label + "-" + uuid4().hex
    req.text.one = "Sequence of prime numbers: 2, 3, 5, 7,"
    req.sampling_params.one.max_new_tokens = n_tokens
    req.sampling_params.one.temperature = 0
    req.sampling_params.one.ignore_eos = True
    return req


def loads():
    conn = HTTPConnection("127.0.0.1", 18730, timeout=3)
    try:
        conn.request("GET", "/v1/loads")
        res = conn.getresponse()
        raw = res.read()
        if res.status != 200:
            return {"status": res.status, "data": raw.decode()[:240]}
        data = json.loads(raw)["loads"]
        if not data:
            return {"loads": []}
        return {k: data[0].get(k) for k in ("num_running_reqs","num_waiting_reqs","token_usage")}
    finally:
        conn.close()


def gather(w, req):
    start = time.monotonic()
    frames = []
    for item in w.generate(req, timeout=100):
        if item.WhichOneof("item") != "frame":
            raise RuntimeError(str(item.error))
        f = item.frame
        assert f.meta_info.id == req.rid.one, (f.meta_info.id, req.rid.one)
        frames.append({"ms": round(1000 * (time.monotonic() - start), 2), "text": f.text,
                       "ids": list(f.output_ids.ids), "ntoks": f.meta_info.completion_tokens,
                       "finish": f.meta_info.finish_reason.WhichOneof("kind")})
    return frames


def audit():
    w = Worker()
    grpc.channel_ready_future(w.channel).result(timeout=120)
    buf = gather(w, request(24, False, "native-buffered"))
    stream = gather(w, request(24, True, "native-stream"))
    assert len(buf) == 1 and len(stream) > 1
    assert buf[-1]["ntoks"] == stream[-1]["ntoks"] == 24
    cumulative = stream[-1]["ids"] == buf[0]["ids"]
    ids = stream[-1]["ids"] if cumulative else sum((f["ids"] for f in stream), [])
    txt = stream[-1]["text"] if cumulative else "".join(f["text"] for f in stream)
    assert ids == buf[0]["ids"] and txt == buf[0]["text"]
    observations = {"buffered": buf, "stream": stream, "cumulative_output": cumulative}
    for mode in ("transport_cancel", "explicit_abort"):
        req = request(128, True, mode)
        start = time.monotonic()
        call = w.generate(req, timeout=60)
        first = next(call)
        assert first.frame.meta_info.id == req.rid.one
        assert not first.frame.meta_info.HasField("finish_reason")
        before = loads()
        if mode == "transport_cancel":
            matched = call.cancel()
            outcome = call.code().name
        else:
            matched = w.abort(message("AbortRequest")(rid=req.rid.one), timeout=5).success
            remaining = []
            try:
                for item in call:
                    if item.WhichOneof("item") == "error":
                        remaining.append("error: " + str(item.error))
                    else:
                        remaining.append(item.frame.meta_info.finish_reason.WhichOneof("kind"))
                outcome = {"code":call.code().name,"frames":remaining}
            except grpc.RpcError as exc:
                outcome = {"code":exc.code().name,"details":exc.details(),"frames":remaining}
        assert matched
        follow = gather(w, request(2, False, "after-" + mode))
        probe_end = time.monotonic()
        res = w.abort(message("AbortRequest")(rid=req.rid.one), timeout=5)
        assert not res.success and follow[-1]["ntoks"] == 2
        observations[mode] = {
            "rid":req.rid.one, "load_at_first_frame":before, "action_matched":matched,
            "first_frame_tokens":first.frame.meta_info.completion_tokens, "outcome":outcome,
            "short_probe_ms":follow[-1]["ms"],"start_to_short_probe_complete_ms":round(1000*(probe_end-start),2),
            "duplicate_abort_matched":res.success, "load_after":loads()
        }
    Path("/results/native-direct.json").write_text(json.dumps(observations, indent=2)+"\n")
    print(json.dumps({k:{"frames":len(v),"first_ms":v[0]["ms"],"last_ms":v[-1]["ms"]} if isinstance(v,list) else v
                      for k,v in observations.items()}), flush=True)


if __name__ == "__main__":
    audit()
