"""Generate a real CPU Qwen BF16 cache and check a restored cache in a fresh process."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path("/job")
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        "/model", local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    prompt = "Store this attention prefix in a shared cache. Restore the key and value tensors in another worker and predict the next token."
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.inference_mode():
        cache = model(input_ids=ids[:, :-1], use_cache=True).past_key_values
        cells = [cell for layer in cache.layers for cell in (layer.keys, layer.values)]
        sizes = [t.numel() * t.element_size() for t in cells]
        expected = b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in cells)
        full = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        if sys.argv[1] == "create":
            (root / "reference.bin").write_bytes(expected)
            (root / "manifest.json").write_text(json.dumps({
                "sizes": sizes, "sha256": digest(expected), "prefix_tokens": ids.size(1)-1,
                "number_of_layers": len(cache.layers), "tensor_dtype": str(cells[0].dtype),
            }, indent=2))
            return
        restored = (root / sys.argv[1]).read_bytes()
        assert expected == restored
        for t in cells:
            t.zero_()
        offset = 0
        for t, size in zip(cells, sizes):
            raw = bytearray(restored[offset:offset+size])
            t.copy_(torch.frombuffer(raw, dtype=t.dtype).view_as(t))
            offset += size
        assert offset == len(restored)
        logits = model(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True).logits[0, -1].float()
        report = {"storage_output":sys.argv[1], "restored_bytes":len(restored),
                  "cache_sha256":digest(restored), "logits_sha256":digest(logits.numpy().tobytes()),
                  "full_argmax":int(full.argmax()), "resumed_argmax":int(logits.argmax()),
                  "full_vs_resumed_max_abs":float((full-logits).abs().max())}
        assert report["full_argmax"] == report["resumed_argmax"]
        (root / (Path(sys.argv[1]).stem + "-logits.json")).write_text(json.dumps(report, indent=2))
        print(json.dumps(report))


if __name__ == "__main__":
    main()
