"""Exercise the unmodified llm-d Coordinator between sgl-router and a real SGLang Rust worker."""
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
from concurrent import futures
from http.client import HTTPConnection
from pathlib import Path
from uuid import uuid4
import grpc
import gateway as g
from native import Worker, gather, request

coord_port=18737
metrics_port=18738
worker_relay_port=18739


@contextlib.contextmanager
def coordinator(worker_port, name, binary="llmd-coordinator"):
    cfg=g.results/("llmd-"+name+".yaml")
    cfg.write_text(f"""log_level: 2
server:
  listen_addr: "127.0.0.1:{coord_port}"
  metrics_port: {metrics_port}
  secure_serving: false
  shutdown_timeout: 3s
gateway:
  address: "http://127.0.0.1:{worker_port}"
  timeout: 65s
pipeline:
  kv_connector: kv-sglang
  steps:
    - type: decode
""")
    with (g.results/("llmd-"+name+".log")).open("w") as log:
        p=subprocess.Popen(["/lab/native/"+binary,"--config",str(cfg)],stdout=log,stderr=subprocess.STDOUT,
                           env={**os.environ,"GOMAXPROCS":"2","GOMEMLIMIT":"300MiB"})
        try:
            start=time.monotonic()
            while time.monotonic()-start<30:
                if p.poll() is not None: raise RuntimeError("Coordinator startup failed: "+str(p.returncode))
                try:
                    if g.http(metrics_port,"/metrics",timeout=3)[0]==200: break
                except OSError: pass
                time.sleep(.25)
            else: raise TimeoutError("metrics not ready")
            yield
        finally:
            if p.poll() is None: p.send_signal(signal.SIGTERM)
            try: p.wait(timeout=6)
            except subprocess.TimeoutExpired: p.kill(); p.wait()


def metrics():
    status,_,raw=g.http(metrics_port,"/metrics")
    assert status==200
    data={}
    for line in raw.decode().splitlines():
        if not line or line.startswith("#"): continue
        match=re.match(r'([^ {]+)(?:\{.*?\})? ([0-9.eE+\-]+)$',line)
        if not match: continue
        key,val=match.groups()
        if key.endswith(("request_ttft_seconds_sum","request_ttft_seconds_count","request_total")):
            data[key]=data.get(key,0)+float(val)
    return data


def probe(name, fn):
    before=metrics(); t=time.monotonic()
    output=fn()
    elapsed=time.monotonic()-t
    after=metrics()
    delta={k:round(v-before.get(k,0),5) for k,v in after.items()}
    print(name,round(elapsed,3),delta,flush=True)
    return {"elapsed_s":round(elapsed,5),"coordinator_metrics_delta":delta,"result":output}


def serve():
    result={}
    outfile=g.results/"real-llmd.json"
    def write(): outfile.write_text(json.dumps(result,indent=2)+"\n")
    g.grpc_relay=coord_port
    g.deny_http_generate=True
    h=g.ThreadingHTTPServer(("127.0.0.1",g.http_relay),g.HttpRelay)
    threading.Thread(target=h.serve_forever,daemon=True).start()
    try:
        with coordinator(g.grpc_worker,"direct"):
            w=Worker(coord_port)
            result["native_unary"]=probe("native_unary",lambda:gather(w,request(7,False,"via-coord-buf")))
            result["native_stream"]=probe("native_stream",lambda:gather(w,request(7,True,"via-coord-stream")))
            write()
            def buffered(count=10):
                rid=uuid4().hex
                s,hd,raw=g.http(g.http_edge,"/v1/completions",g.body(count),timeout=50,headers={"x-request-id":rid})
                return {"status":s,"data":json.loads(raw),"x-request-id":rid}
            with g.router("candidate-router"):
                result["buffered_http"]=probe("buffered_http",buffered)
                expected=result["buffered_http"]["result"]["data"]["choices"][0]["text"]
                assert result["buffered_http"]["result"]["status"]==200
                def sse():
                    conn=HTTPConnection("127.0.0.1",g.http_edge,timeout=40)
                    start=time.monotonic(); first=None; done=False; pieces=[]
                    try:
                        conn.request("POST","/v1/completions",json.dumps(g.body(10,True)),{"Content-Type":"application/json"})
                        r=conn.getresponse()
                        for line in r:
                            if not line.startswith(b"data:"): continue
                            payload=line[5:].strip()
                            if payload==b"[DONE]":done=True;break
                            if first is None:first=time.monotonic()-start
                            pieces.append(json.loads(payload)["choices"][0]["text"])
                        return {"status":r.status,"first_s":round(first,5),"done":done,"text":"".join(pieces)}
                    finally: conn.close()
                result["stream_http"]=probe("stream_http",sse)
                assert result["stream_http"]["result"]["text"]==expected
                assert result["stream_http"]["result"]["done"]
                write()
    finally: h.shutdown();h.server_close()


if __name__=="__main__": serve()
