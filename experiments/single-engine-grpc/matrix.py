"""Compare real upstream and candidate output across API shapes and two worker frame modes."""
import contextlib
import json
import sys
import threading
import time
from concurrent import futures
from http.client import HTTPConnection, HTTPException
from uuid import uuid4
import grpc
import gateway as g


def response(binary, name, extra, route="/v1/completions", override_body=None):
    params = {**g.body(4), **extra} if override_body is None else override_body
    start = len(g.events)
    rid=uuid4().hex
    trace="00-"+uuid4().hex+"-"+uuid4().hex[:16]+"-01"
    then=time.monotonic()
    conn=HTTPConnection("127.0.0.1", g.http_edge,timeout=45)
    reply={"request_id":rid,"traceparent":trace}
    parts=[]
    try:
        conn.request("POST",route,json.dumps(params),{"Content-Type":"application/json",
                      "x-request-id":rid,"traceparent":trace})
        r=conn.getresponse()
        reply["status"]=r.status
        reply["code"]=r.getheader("x-router-error-code")
        if r.getheader("Content-Type","").startswith("text/event-stream"):
            for line in r:
                if line.startswith(b"data:"):
                    data=line[5:].strip()
                    if data==b"[DONE]":
                        parts.append("[DONE]")
                    else:
                        parts.append(json.loads(data))
            reply["sse"]=parts
        else:
            raw=r.read()
            try: reply["json"]=json.loads(raw)
            except ValueError: reply["raw"]=raw.decode()
    except (HTTPException,OSError) as e:
        reply["read_error"]=repr(e)
        reply["sse"]=parts
    finally:
        conn.close()
    reply["elapsed_ms"]=round(1000*(time.monotonic()-then),2)
    seen=g.events[start:]
    reply["events"]=[{**e,"at":round(1000*(e["at"]-then),2)} for e in seen]
    print(binary,name,reply.get("status"),[e["kind"] for e in seen],flush=True)
    return reply


def normalize(obj):
    if isinstance(obj,list): return [normalize(x) for x in obj]
    if isinstance(obj,dict):
        return {k:normalize(v) for k,v in obj.items()
                if k not in ("id","created","cached_tokens","prompt_tokens_details","cached_tokens_details")}
    if isinstance(obj,float): return round(obj,3)
    return obj


def run(mode):
    cases=[
      ("prompt_ids",{"prompt":[9707,11,220],"return_token_ids":True}),
      ("batch_strings",{"prompt":["Hello","First prime"],"return_token_ids":True}),
      ("parallel_samples",{"n":2,"return_token_ids":True}),
      ("echo_and_logprobs",{"echo":True,"logprobs":2,"return_token_ids":True}),
      ("plain_logprobs",{"logprobs":2,"return_token_ids":True}),
      ("sse_usage",{"stream":True,"stream_options":{"include_usage":True,"continuous_usage_stats":True},
                    "return_token_ids":True}),
      ("sse_logprobs",{"stream":True,"logprobs":2,"return_token_ids":True}),
      ("batch_sse",{"stream":True,"prompt":["Hello","First prime"],"return_token_ids":True}),
      ("zero_tokens",{"max_tokens":0,"echo":True,"logprobs":2}),
      ("stop_sequence",{"stop":[","],"max_tokens":10}),
    ]
    records={}
    output=g.results/("matrix-"+mode+".json")
    def write(): output.write_text(json.dumps(records,indent=2)+"\n")
    for binary in ("fixed-router","candidate-router"):
        with g.router(binary):
            g.deny_http_generate=False
            records[binary]={}
            for name, extra in cases:
                records[binary][name]=response(binary,name,extra)
                write()
            if binary=="candidate-router" and mode=="cumulative":
                for fault in ("status","early_eof"):
                    g.fault_after_frames=fault
                    for stream in (False,True):
                        name=fault+("_stream" if stream else "_buffered")
                        records[binary][name]=response(binary,name,{"max_tokens":16,"stream":stream})
                        write()
                    g.fault_after_frames=None
    comparisons={}
    for name,_ in cases:
        old,new=[records[b][name] for b in ("fixed-router","candidate-router")]
        if "json" in old and "json" in new:
            same=normalize(old["json"])==normalize(new["json"])
        elif "sse" in old and "sse" in new:
            same=normalize(old["sse"])==normalize(new["sse"])
        else: same=False
        methods=[e["kind"] for e in new["events"] if e["kind"] in ("http","grpc_begin")]
        comparisons[name]={"same_output":same,"same_status":old.get("status")==new.get("status"),
                           "candidate_transport":methods}
    records["comparisons"]=comparisons
    write()
    print(json.dumps(comparisons),flush=True)


if __name__=="__main__":
    h=g.ThreadingHTTPServer(("127.0.0.1",g.http_relay),g.HttpRelay)
    threading.Thread(target=h.serve_forever,daemon=True).start()
    proxy=grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    proxy.add_generic_rpc_handlers((g.NativeRelay(),))
    assert proxy.add_insecure_port(f"127.0.0.1:{g.grpc_relay}")==g.grpc_relay
    proxy.start()
    try: run(sys.argv[1])
    finally:
        proxy.stop(0).wait(); h.shutdown(); h.server_close()
