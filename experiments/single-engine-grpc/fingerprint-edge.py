"""Record how the HTTP adapter maps a structured error from a real SGLang worker."""
import json
import threading
from concurrent import futures
import grpc
import gateway as g
from matrix import response


def main():
    records={}
    h=g.ThreadingHTTPServer(("127.0.0.1",g.http_relay),g.HttpRelay)
    threading.Thread(target=h.serve_forever,daemon=True).start()
    server=grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    active=json.loads((g.results/"fingerprint-1536.json").read_text())["digest"]
    prior=json.loads((g.results/"fingerprint-2048.json").read_text())["digest"]
    relay=g.NativeRelay(fingerprint=active)
    server.add_generic_rpc_handlers((relay,))
    assert server.add_insecure_port(f"127.0.0.1:{g.grpc_relay}")==g.grpc_relay
    server.start()
    try:
        with g.router("candidate-router"):
            records["matching"]=response("candidate-router","matching",{"max_tokens":4})
            assert records["matching"]["status"]==200
            relay.fingerprint=prior
            records["old_deployment"]=response("candidate-router","old_deployment",{"max_tokens":4})
            assert records["old_deployment"]["status"]==400
            assert records["old_deployment"]["code"]=="upstream_grpc_status"
        (g.results/"fingerprint-http.json").write_text(json.dumps(records,indent=2)+"\n")
    finally:
        server.stop(0).wait();h.shutdown();h.server_close()


if __name__=="__main__":main()
