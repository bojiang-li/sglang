"""One-header controlled comparison of real llm-d, grpcio C-core, and SGLang tonic."""
import json
import socket
import threading
import time
from concurrent import futures
from uuid import uuid4
import grpc
import gateway as g
import coordinator as c
from native import Worker, gather, request

outfile=g.results/"llmd-te-ab.json"
records={}
def save(): outfile.write_text(json.dumps(records,indent=2)+"\n")

def run():
    g.grpc_relay=c.coord_port
    g.deny_http_generate=True
    h=g.ThreadingHTTPServer(("127.0.0.1",g.http_relay),g.HttpRelay)
    threading.Thread(target=h.serve_forever,daemon=True).start()
    poll=grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    poll.add_generic_rpc_handlers((g.NativeRelay(),))
    assert poll.add_insecure_port(f"127.0.0.1:{c.worker_relay_port}")==c.worker_relay_port
    poll.start()
    try:
        for stage,binary,target in [
            ("upstream_c_core","llmd-coordinator",c.worker_relay_port),
            ("fixed_c_core","llmd-coordinator-with-te",c.worker_relay_port),
            ("fixed_tonic","llmd-coordinator-with-te",g.grpc_worker)]:
            with c.coordinator(target,stage,binary):
                start=len(g.events)
                w=Worker(c.coord_port)
                req=request(5,True,stage)
                try:
                    pieces=gather(w,req)
                    result={"status":"OK","frames":len(pieces),"tokens":pieces[-1]["ntoks"],
                            "first_ms":pieces[0]["ms"],"last_ms":pieces[-1]["ms"],"rid":req.rid.one}
                except grpc.RpcError as exc:
                    result={"status":exc.code().name,"detail":exc.details(),"rid":req.rid.one}
                result["grpcio_events"]=g.events[start:]
                records[stage]=result;save()
                print(stage,result["status"],[e["kind"] for e in result["grpcio_events"]],flush=True)
                if stage=="upstream_c_core":
                    assert result["status"]!="OK" and not any(e["kind"]=="grpc_begin" for e in result["grpcio_events"])
                else: assert result["status"]=="OK" and result["tokens"]==5
        with c.coordinator(c.worker_relay_port,"fixed-full","llmd-coordinator-with-te"),g.router("candidate-router"):
            start=len(g.events)
            raw=socket.create_connection(("127.0.0.1",g.http_edge),timeout=10)
            data=json.dumps(g.body(80)).encode()
            raw.sendall((f"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n").encode()+data)
            first=g.wait_event(start,"grpc_first")
            t=time.monotonic()
            raw.close()
            end=g.wait_event(start,"grpc_end",8)
            after=(time.monotonic()-t)*1000
            status,_,out=g.http(g.http_edge,"/v1/completions",g.body(2),timeout=12)
            response=json.loads(out)
            records["fixed_real_loopback_cancel"]={
                "first":first,"end":end,"worker_stop_observed_ms_after_disconnect":round(after,2),
                "probe_status":status,"probe":response,"events":g.events[start:],"metrics":c.metrics()}
            save()
            assert not end["terminal"] and end["frames"]<80
            assert status==200 and response["usage"]["completion_tokens"]==2
            print("Full official Coordinator cancel and probe passed",round(after,1),"ms",flush=True)
    finally:
        poll.stop(0).wait();h.shutdown();h.server_close()

if __name__=="__main__":run()
