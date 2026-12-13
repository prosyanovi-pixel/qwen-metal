import json, os, struct, argparse
import paths
import numpy as np
from huggingface_hub import hf_hub_download

ALIGN = 256

def read_header(path):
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
    return np.frombuffer(raw, dtype="<f4").astype("<f2")

def is_linear(name):
    return name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight") or name.endswith("_proj.weight")

def shard_paths(mid):
    try:
        idxp = hf_hub_download(mid, "model.safetensors.index.json")
        idx = json.load(open(idxp))
        return [hf_hub_download(mid, s) for s in sorted(set(idx["weight_map"].values()))]
    except Exception:
        return [hf_hub_download(mid, "model.safetensors")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--tag", default="int8")
    args = ap.parse_args()
    OUT = os.path.join(paths.MODELS, f"model_{args.tag}.bin")
    MAN = os.path.join(paths.MODELS, f"manifest_{args.tag}.json")
    shards = shard_paths(args.model_id)
    print(f"{args.model_id}: {len(shards)} shard(s)")

    manifest = []
    off = 0
    tot_i8 = 0
    idx_all = 0
    with open(OUT, "wb") as fo:
        def emit(name, arr_bytes, shape, dtype):
            nonlocal off
            pad = (-len(arr_bytes)) % ALIGN
            fo.write(arr_bytes)
            if pad: fo.write(b"\x00" * pad)
            manifest.append({"name": name, "offset": off, "nbytes": len(arr_bytes),
                             "shape": shape, "dtype": dtype})
            off += len(arr_bytes) + pad
        for sp in shards:
            header, data_start = read_header(sp)
            header.pop("__metadata__", None)
            with open(sp, "rb") as f:
                for name, info in header.items():
                    idx_all += 1
                    dtype = info["dtype"]; shape = info["shape"]
                    s, e = info["data_offsets"]
                    f.seek(data_start + s); raw = f.read(e - s)
                    arr = to_fp16(raw, dtype).reshape(shape)
                    if is_linear(name):
                        rows, cols = int(shape[0]), int(shape[1])
                        wf = arr.reshape(rows, cols).astype(np.float32)
                        mx = np.abs(wf).max(axis=1)
                        mx[mx == 0.0] = 1.0
                        scale = (mx / 127.0).astype(np.float32)
                        q = np.rint(wf / scale[:, None])
                        np.clip(q, -127.0, 127.0, out=q)
                        qi = q.astype(np.int8)
                        emit(name, qi.tobytes(), [rows, cols], "int8")
                        emit(name + ".scale", scale.tobytes(), [rows], "float32")
                        tot_i8 += qi.nbytes
                    else:
                        emit(name, arr.tobytes(), [int(x) for x in shape], "float16")
                    if idx_all % 50 == 0:
                        print(f"  {idx_all} {name} {shape}", flush=True)
    json.dump(manifest, open(MAN, "w"), indent=1)
    print(f"DONE {OUT} {off/1e9:.3f} GB (int8 weights {tot_i8/1e9:.3f} GB) tensors={len(manifest)}")

if __name__ == "__main__":
    main()
