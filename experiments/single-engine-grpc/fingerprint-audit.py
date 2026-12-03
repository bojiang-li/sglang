"""Compare two real SGLang workers' render fingerprints across a context-length rollout."""
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
import grpc
from native import Worker, request

folder=Path("/results")
err_pool=descriptor_pool.DescriptorPool()
for desc in descriptor_pb2.FileDescriptorSet.FromString(Path("/lab/fingerprint/native/errors.desc").read_bytes()).file:
    err_pool.Add(desc)
def err_class(name):
    return message_factory.GetMessageClass(err_pool.FindMessageTypeByName("google.rpc."+name))

def stats():
    data=urlopen("http://127.0.0.1:18730/metrics",timeout=5).read().decode().splitlines()
    digest=next(re.search(r'render_fingerprint="([^"]+)"',l)[1] for l in data if l.startswith("sglang:render_info{"))
    counters={}
    for key in ("sglang:generation_tokens_total","sglang:num_requests_total"):
        counters[key]=sum(float(l.rsplit(" ",1)[-1]) for l in data if l.startswith(key+"{"))
    return digest,counters

def test(w,digest,label):
    req=request(4,True,label)
    _,before=stats()
    t=time.monotonic()
    output=[]
    try:
        for item in w.generate(req,metadata=(("x-render-fingerprint",digest),),timeout=30):
            assert item.WhichOneof("item")=="frame",item
            assert item.frame.meta_info.id==req.rid.one
            output.append({"text":item.frame.text,"ids":list(item.frame.output_ids.ids),"ntoks":item.frame.meta_info.completion_tokens})
        result={"status":"OK","frames":output}
    except grpc.RpcError as e:
        md=dict(e.trailing_metadata())
        rich=err_class("Status").FromString(md["grpc-status-details-bin"])
        info=[err_class("ErrorInfo").FromString(i.value) for i in rich.details if i.type_url.endswith("/google.rpc.ErrorInfo")]
        result={"status":e.code().name,"message":e.details(),"status_proto_code":rich.code,
                "error_info":[{"reason":i.reason,"domain":i.domain,"metadata":dict(i.metadata)} for i in info],
                "frames":output}
    result["elapsed_ms"]=round(1000*(time.monotonic()-t),2)
    _,after=stats()
    result["metric_delta"]={k:after[k]-v for k,v in before.items()}
    print(label,result["status"],result["elapsed_ms"],result["metric_delta"],flush=True)
    return result


if __name__=="__main__":
    length=int(sys.argv[1])
    server=json.loads(urlopen("http://127.0.0.1:18730/server_info",timeout=8).read())
    assert server["context_length"]==length,(server["context_length"],length)
    digest,_=stats()
    w=Worker()
    out={"context_length":length,"digest":digest,"matching":test(w,digest,"matching")}
    assert out["matching"]["status"]=="OK" and out["matching"]["frames"][-1]["ntoks"]==4
    if length!=2048:
        a=json.loads((folder/"fingerprint-2048.json").read_text())
        assert a["digest"]!=digest
        other=test(w,a["digest"],"rolled-from-2048")
        assert other["status"]=="FAILED_PRECONDITION"
        assert any(i["reason"]=="RENDER_FINGERPRINT_MISMATCH" for i in other["error_info"])
        assert not other["frames"]
        assert not any(other["metric_delta"].values()),other
        out["old_deployment"]=other
        recovered=test(w,digest,"matching-after-rollout")
        assert recovered["status"]=="OK" and recovered["frames"][-1]["ntoks"]==4
        out["matching_after_rejection"]=recovered
    (folder/f"fingerprint-{length}.json").write_text(json.dumps(out,indent=2)+"\n")
