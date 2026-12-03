"""Retest the one incremental shape which lost prefill logprobs in the first draft."""
import json
import threading
from concurrent import futures
import grpc
import gateway as g
from matrix import normalize, response


h=g.ThreadingHTTPServer(("127.0.0.1",g.http_relay),g.HttpRelay)
threading.Thread(target=h.serve_forever,daemon=True).start()
server=grpc.server(futures.ThreadPoolExecutor(max_workers=4))
server.add_generic_rpc_handlers((g.NativeRelay(),))
assert server.add_insecure_port(f"127.0.0.1:{g.grpc_relay}")==g.grpc_relay
server.start()
try:
    old=json.loads((g.results/"matrix-incremental.json").read_text())
    sample=old["fixed-router"]["echo_and_logprobs"]["json"]
    first=old["candidate-router"]["echo_and_logprobs"]["json"]
    assert len(sample["choices"][0]["logprobs"]["tokens"])==21
    assert len(first["choices"][0]["logprobs"]["tokens"]) in (4, 21)
    with g.router("candidate-router"):
        check=response("candidate-router","echo_retest",{"echo":True,"logprobs":2,"return_token_ids":True})
    assert normalize(check["json"])==normalize(sample)
    report={"before_entries":len(first["choices"][0]["logprobs"]["tokens"]),
            "expected_entries":len(sample["choices"][0]["logprobs"]["tokens"]),
            "after_entries":len(check["json"]["choices"][0]["logprobs"]["tokens"]),"full_response_matches":True,
            "result":check}
    (g.results/"incremental-echo-retest.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Full prompt and output logprob arrays match baseline", report["after_entries"])
finally:
    server.stop(0).wait(); h.shutdown(); h.server_close()
