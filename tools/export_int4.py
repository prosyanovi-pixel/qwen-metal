import json, os, struct, argparse
import paths
import numpy as np
from huggingface_hub import hf_hub_download

ALIGN = 256
G = 64  # размер группы вдоль столбцов (cols должно делиться на G)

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

def is_sensitive(name):
    return (name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight")
            or name.endswith("down_proj.weight") or name.endswith("o_proj.weight"))

def quant_int8(wf):
    mx = np.abs(wf).max(axis=1)
    mx[mx == 0.0] = 1.0
    scale = (mx / 127.0).astype(np.float32)
    q = np.rint(wf / scale[:, None])
    np.clip(q, -127.0, 127.0, out=q)
    return q.astype(np.int8), scale

def quant_int4(wf, G):
    rows, cols = wf.shape
    assert cols % G == 0, f"cols {cols} not divisible by G {G}"
    ng = cols // G
    grp = wf.reshape(rows, ng, G)
    mx = np.abs(grp).max(axis=2)
    mx[mx == 0.0] = 1.0
    scale = (mx / 7.0).astype(np.float32)
    q = np.rint(grp / scale[:, :, None])
    np.clip(q, -7.0, 7.0, out=q)
    qi = q.astype(np.int8)
    lo = (qi[:, :, 0::2] & 0xF).astype(np.uint8)
    hi = (qi[:, :, 1::2] & 0xF).astype(np.uint8) << 4
    packed = (lo | hi).astype(np.uint8)
    return packed, scale, ng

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
    ap.add_argument("--tag", default="int4")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--mixed", action="store_true",
                    help="Keep sensitive layers (embed, lm_head, down_proj, o_proj) in int8")
    ap.add_argument("--mixed-layers", default="",
                    help="Additional weight suffixes kept in int8, comma-separated "
                         "(e.g. q_proj.weight,k_proj.weight,v_proj.weight,gate_proj.weight,up_proj.weight)")
    ap.add_argument("--cfg", default="", help="config json to copy (group is updated)")
    ap.add_argument("--cfg-out", default="", help="output config path (default: config_<tag>.json)")
    args = ap.parse_args()

    extra_int8 = tuple(x.strip() for x in args.mixed_layers.split(",") if x.strip())

    def sensitive(name):
        return is_sensitive(name) or any(name.endswith(x) for x in extra_int8)

    OUT = os.path.join(paths.MODELS, f"model_{args.tag}.bin")
    MAN = os.path.join(paths.MODELS, f"manifest_{args.tag}.json")
    if args.cfg:
        cfg = json.load(open(args.cfg))
        cfg["group"] = args.group
        cfg_out = args.cfg_out or os.path.join(paths.MODELS, f"config_{args.tag}.json")
        json.dump(cfg, open(cfg_out, "w"), indent=2)
        print(f"config -> {cfg_out} (group={args.group})")
    shards = shard_paths(args.model_id)
    print(f"{args.model_id}: {len(shards)} shard(s)")

    manifest = []
    off = 0
    tot_i4 = 0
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
                        if args.mixed and sensitive(name):
                            qi, scale = quant_int8(wf)
                            emit(name, qi.tobytes(), [rows, cols], "int8")
                            emit(name + ".scale", scale.tobytes(), [rows], "float32")
                        else:
                            packed, scale, ng = quant_int4(wf, args.group)
                            emit(name, packed.tobytes(), [rows, cols], "int4")
                            emit(name + ".scale", scale.tobytes(), [rows, ng], "float32")
                            tot_i4 += packed.nbytes
                    else:
                        emit(name, arr.tobytes(), [int(x) for x in shape], "float16")
                    if idx_all % 50 == 0:
                        print(f"  {idx_all} {name} {shape}", flush=True)
    json.dump(manifest, open(MAN, "w"), indent=1)
    print(f"DONE {OUT} {off/1e9:.3f} GB (int4 weights {tot_i4/1e9:.3f} GB) tensors={len(manifest)}")

if __name__ == "__main__":
    main()
