import json, os, struct
import paths
import numpy as np
from huggingface_hub import hf_hub_download

MID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
OUT = os.path.join(paths.MODELS, "model_fp16.bin")
MAN = os.path.join(paths.MODELS, "manifest.json")
ALIGN = 256

def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n

def to_fp16(raw, dtype):
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2")
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return u.view("<f4").astype("<f2")
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype("<f2")
    raise ValueError("unsupported dtype " + dtype)

def main():
    p = hf_hub_download(MID, "model.safetensors")
    header, data_start = read_safetensors_header(p)
    meta = header.pop("__metadata__", None)
    names = list(header.keys())
    print(f"safetensors tensors={len(names)} data_start={data_start}", flush=True)

    manifest = []
    off = 0
    dtypes = {}
    with open(p, "rb") as f, open(OUT, "wb") as fo:
        for i, name in enumerate(names):
            info = header[name]
            dtype = info["dtype"]; shape = info["shape"]; s, e = info["data_offsets"]
            dtypes[dtype] = dtypes.get(dtype, 0) + 1
            f.seek(data_start + s)
            raw = f.read(e - s)
            arr = to_fp16(raw, dtype).reshape(shape) if shape else to_fp16(raw, dtype)
            b = arr.tobytes()
            pad = (-len(b)) % ALIGN
            fo.write(b)
            if pad:
                fo.write(b"\x00" * pad)
            manifest.append({"name": name, "offset": off, "nbytes": len(b),
                             "shape": list(shape), "dtype": "float16"})
            off += len(b) + pad
            if i % 50 == 0:
                print(f"  {i+1}/{len(names)} {name} {shape}", flush=True)

    json.dump(manifest, open(MAN, "w"), indent=1)
    print(f"DONE {OUT} {off/1e9:.3f} GB tensors={len(manifest)} dtypes={dtypes}")
    d = {m["name"]: m for m in manifest}
    for k in ["model.embed_tokens.weight",
              "model.layers.0.self_attn.q_proj.weight",
              "model.layers.0.self_attn.k_proj.weight",
              "model.layers.0.self_attn.v_proj.weight",
              "model.layers.0.self_attn.o_proj.weight",
              "model.layers.0.mlp.gate_proj.weight",
              "model.layers.0.mlp.up_proj.weight",
              "model.layers.0.mlp.down_proj.weight",
              "model.norm.weight"]:
        if k in d:
            print("  ", k, d[k]["shape"])

if __name__ == "__main__":
    main()
