"""Observe the real single-target router with a loopback relay and real native worker."""
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import threading
from concurrent import futures
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4
import grpc
from native import Worker, message, path, request

model = "Qwen3-0.6B"
http_worker, grpc_worker, http_relay, grpc_relay, http_edge, grpc_edge = range(18730,18736)
results = Path("/results")
events = []
cv = threading.Condition()
deny_http_generate = False
inject_first_error = False
fault_after_frames = None


def event(kind, **payload):
    with cv:
        events.append({"kind":kind, "at":time.monotonic(), **payload})
        cv.notify_all()


def wait_event(offset, kind, timeout=10):
    deadline = time.monotonic() + timeout
    with cv:
        while True:
            for e in events[offset:]:
                if e["kind"] == kind:
                    return e
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"missing {kind}: {events[offset:]}")
            cv.wait(remaining)


def http(port, route, body=None, timeout=20, headers=None):
    conn = HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        conn.request("GET" if body is None else "POST",route,None if body is None else json.dumps(body),
                     {"Content-Type":"application/json",**(headers or {})})
        r = conn.getresponse()
        return r.status, dict(r.getheaders()), r.read()
    finally:
        conn.close()


class HttpRelay(BaseHTTPRequestHandler):
    def serve(self):
        global deny_http_generate
        payload = self.rfile.read(int(self.headers.get("content-length",0)))
        route = urlsplit(self.path).path
        if self.command == "POST":
            data = json.loads(payload or b"{}")
            event("http",route=route,stream=data.get("stream"),rid=data.get("rid"))
        if route == "/generate" and deny_http_generate:
            self.send_response(404)
            self.send_header("Content-Type","application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"HTTP generation is disabled on the experiment relay"}')
            return
        conn = HTTPConnection("127.0.0.1",http_worker,timeout=80)
        try:
            conn.request(self.command,self.path,payload if self.command=="POST" else None,
                         {"Content-Type":self.headers.get("content-type","application/json")})
            r = conn.getresponse()
            self.send_response(r.status)
            typ = r.getheader("content-type","application/json")
            self.send_header("Content-Type",typ)
            self.end_headers()
            if typ.startswith("text/event-stream"):
                for line in r:
                    self.wfile.write(line)
                    self.wfile.flush()
            else:
                out=r.read()
                if route=="/server_info" and r.status==200:
                    info=json.loads(out)
                    assert info["grpc_port"]==grpc_worker
                    info["grpc_port"]=grpc_relay
                    out=json.dumps(info).encode()
                self.wfile.write(out)
        except (BrokenPipeError,ConnectionResetError):
            pass
        finally:
            conn.close()
    do_GET = serve
    do_POST = serve
    def log_message(self,*_): pass


class NativeRelay(grpc.GenericRpcHandler):
    def __init__(self, fingerprint=None):
        self.fingerprint=fingerprint
        self.worker=grpc.insecure_channel(f"127.0.0.1:{grpc_worker}")

    def service(self,details):
        method=details.method
        if method == path+"Generate":
            def generate(raw,ctx):
                req=message("GenerateRequest").FromString(raw)
                rid=req.rid.one
                meta=[(k,v) for k,v in ctx.invocation_metadata() if k in ("x-request-id","traceparent")]
                event("grpc_begin",rid=rid,stream=req.stream,metadata=meta,
                      max_tokens=req.sampling_params.one.max_new_tokens,has_input_ids=req.HasField("input_ids"))
                if inject_first_error:
                    event("fault_before_worker",rid=rid)
                    ctx.abort(grpc.StatusCode.UNAVAILABLE,"controlled relay outage before generation")
                if self.fingerprint is not None:
                    meta = [*meta, ("x-render-fingerprint", self.fingerprint)]
                call=self.worker.unary_stream(method)(raw,timeout=80,metadata=meta)
                ctx.add_callback(call.cancel)
                first=None
                frames=0
                terminal=False
                try:
                    for output in call:
                        item=message("GenerateStreamItem").FromString(output)
                        frames+=1
                        if first is None:
                            first=time.monotonic()
                            event("grpc_first",rid=rid,frame_type=item.WhichOneof("item"),
                                  completion_tokens=item.frame.meta_info.completion_tokens)
                        terminal=(item.WhichOneof("item")=="error" or item.frame.meta_info.HasField("finish_reason"))
                        yield output
                        if fault_after_frames and frames == 2:
                            event("fault_after_real_frames",rid=rid,mode=fault_after_frames,frames=frames)
                            if fault_after_frames == "status":
                                ctx.abort(grpc.StatusCode.UNAVAILABLE,"controlled relay outage after two worker frames")
                            if fault_after_frames == "early_eof":
                                return
                except grpc.RpcError as exc:
                    if ctx.is_active():
                        trailers=exc.trailing_metadata()
                        if trailers: ctx.set_trailing_metadata(trailers)
                        ctx.abort(exc.code(),exc.details())
                finally:
                    if not terminal:
                        call.cancel()
                    event("grpc_end",rid=rid,frames=frames,terminal=terminal)
            return grpc.unary_stream_rpc_method_handler(generate)
        if method==path+"Abort":
            def abort(raw,ctx):
                req=message("AbortRequest").FromString(raw)
                out=self.worker.unary_unary(method)(raw,timeout=8)
                event("abort",rid=req.rid,matched=message("AbortResponse").FromString(out).success)
                return out
            return grpc.unary_unary_rpc_method_handler(abort)
        return None


@contextlib.contextmanager
def router(binary):
    log=(results/(binary+".log")).open("w")
    proc=subprocess.Popen(["/lab/native/"+binary,"--model-id",model,"--tokenizer-path","/model/tokenizer.json",
                           "--worker-urls",f"http://127.0.0.1:{http_relay}","--host","127.0.0.1","--port",str(http_edge),
                           "--grpc-port",str(grpc_edge),"--shutdown-drain-secs","0"],stdout=log,stderr=subprocess.STDOUT,
                          env={**os.environ,**({"SGLANG_EXPERIMENTAL_LOWERED_GRPC":"1"} if binary=="candidate-router" else {})})
    try:
        deadline=time.monotonic()+90
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"router exited {proc.returncode}")
            try:
                if http(http_edge,"/readyz",timeout=2)[0]==200:
                    break
            except OSError: pass
            if time.monotonic()>deadline: raise TimeoutError("router readiness")
            time.sleep(.3)
        yield
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def body(count,stream=False):
    return {"model":model,"prompt":"Sequence of prime numbers: 2, 3, 5, 7,","max_tokens":count,"temperature":0,"stream":stream}


def cases(binary):
    global deny_http_generate,inject_first_error
    records={}
    def record(name,fn):
        start=len(events)
        at=time.monotonic()
        result=fn()
        kinds=[{**e,"at":round(1000*(e["at"]-at),2)} for e in events[start:]]
        records[name]={"elapsed_ms":round(1000*(time.monotonic()-at),2),"events":kinds,"client":result}
        (results/(binary+".json")).write_text(json.dumps(records,indent=2)+"\n")
        print(name,result,[e["kind"] for e in kinds],flush=True)
        return records[name]
    def buffered(count=8):
        rid=uuid4().hex
        s,h,b=http(http_edge,"/v1/completions",body(count),timeout=50,headers={"x-request-id":rid})
        return {"status":s,"body":json.loads(b),"request_id":rid,"router_code":h.get("x-router-error-code")}
    def native_client():
        w=Worker(grpc_edge)
        req=request(5,True,"edge")
        items=list(w.generate(req,timeout=30))
        assert len(items)>1 and items[-1].frame.meta_info.completion_tokens==5
        return {"n":len(items),"request_id":req.rid.one,"text":items[-1].frame.text}
    with router(binary):
        record("native_client",native_client)
        baseline=record("http_generation_allowed",buffered)
        assert baseline["client"]["status"]==200,baseline
        deny_http_generate=True
        only=record("only_grpc_generation",buffered)
        if binary=="fixed-router":
            assert only["client"]["status"]==404,only
            return
        assert only["client"]["status"]==200,only
        assert only["client"]["body"]["choices"][0]["text"]==baseline["client"]["body"]["choices"][0]["text"]
        gen=next(e for e in only["events"] if e["kind"]=="grpc_begin")
        assert gen["stream"] and gen["has_input_ids"]
        assert next(e for e in only["events"] if e["kind"]=="grpc_first")["at"] < next(e for e in only["events"] if e["kind"]=="grpc_end")["at"] < only["elapsed_ms"]
        def sse(cancel):
            conn=HTTPConnection("127.0.0.1",http_edge,timeout=30)
            try:
                started=time.monotonic()
                conn.request("POST","/v1/completions",json.dumps(body(96 if cancel else 8,True)),{"Content-Type":"application/json"})
                r=conn.getresponse()
                status=r.status; pieces=[]; done=False; first=None
                try:
                    for raw in r:
                        line=raw.decode().strip()
                        if not line.startswith("data:"): continue
                        payload=line[5:].strip()
                        if payload=="[DONE]": done=True; break
                        msg=json.loads(payload)
                        pieces.append(msg["choices"][0]["text"])
                        if first is None: first=round(1000*(time.monotonic()-started),2)
                        if cancel: break
                finally: r.close()
            finally: conn.close()
            return {"status":status,"done":done,"text":"".join(pieces),"first_ms":first}
        streamed=record("http_sse_client",lambda:sse(False))
        assert streamed["client"]["status"]==200 and streamed["client"]["done"]
        assert streamed["client"]["text"]==only["client"]["body"]["choices"][0]["text"]
        def disconnect(buffering):
            start=len(events)
            if buffering:
                s=socket.create_connection(("127.0.0.1",http_edge),timeout=10)
                encoded=json.dumps(body(96)).encode()
                s.sendall((f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(encoded)}\r\n\r\n").encode()+encoded)
                wait_event(start,"grpc_first")
                s.close()
            else:
                assert sse(True)["status"]==200
            rid=wait_event(start,"grpc_first")["rid"]
            try:
                end=wait_event(start,"grpc_end",8)
                clean=not end["terminal"]
            except TimeoutError:
                clean=False
            w=Worker()
            fallback=False
            if not clean:
                fallback=w.abort(message("AbortRequest")(rid=rid),timeout=5).success
            then=time.monotonic()
            probe=buffered(2)
            return {"released_before_recovery":clean,"explicit_cleanup_matched":fallback,"probe_status":probe["status"],
                    "probe_ms":round(1000*(time.monotonic()-then),2),"rid":rid}
        record("sse_disconnect",lambda:disconnect(False))
        record("buffered_disconnect_after_gateway_first",lambda:disconnect(True))
        inject_first_error=True
        broken=record("gateway_unavailable_before_first",buffered)
        assert broken["client"]["status"]>=400
        inject_first_error=False
        deny_http_generate=False


def main():
    h=ThreadingHTTPServer(("127.0.0.1",http_relay),HttpRelay)
    threading.Thread(target=h.serve_forever,daemon=True).start()
    g=grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    g.add_generic_rpc_handlers((NativeRelay(),))
    assert g.add_insecure_port(f"127.0.0.1:{grpc_relay}")==grpc_relay
    g.start()
    try: cases(sys.argv[1])
    finally:
        g.stop(0).wait()
        h.shutdown()
        h.server_close()


if __name__=="__main__":
    main()
