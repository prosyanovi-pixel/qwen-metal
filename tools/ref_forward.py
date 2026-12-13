import json, os, sys, math
import paths
import numpy as np

MAN = os.path.join(paths.MODELS, "manifest.json")
BIN = os.path.join(paths.MODELS, "model_fp16.bin")
HID, NL, NH, NKV, HD, INTER, VOCAB = 1536, 28, 12, 2, 128, 8960, 151936
EPS, THETA = 1e-6, 1e6

man = {m["name"]: m for m in json.load(open(MAN))}
buf = np.memmap(BIN, dtype=np.uint8, mode="r")
cache = {}

def W(name, dtype=np.float32):
    if name in cache:
        return cache[name]
    m = man[name]; off = m["offset"]; nb = m["nbytes"]; shape = m["shape"]
    a = np.frombuffer(buf[off:off + nb].tobytes(), dtype="<f2").reshape(shape)
    a = a.astype(dtype)
    cache[name] = a
    return a

def rms(x, w):
    v = x.astype(np.float32)
    s = np.mean(v * v, axis=-1, keepdims=True)
    return (v * (1.0 / np.sqrt(s + EPS))) * w

def silu(x):
    return x * (1.0 / (1.0 + np.exp(-x)))

inv_freq = 1.0 / (THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))  # [64]

def rope(vec, pos, nheads):
    v = vec.reshape(nheads, HD).astype(np.float32)
    ang = pos * inv_freq  # [64]
    c = np.cos(ang).astype(np.float32); s = np.sin(ang).astype(np.float32)
    x1 = v[:, :HD // 2]; x2 = v[:, HD // 2:]
    out = np.empty_like(v)
    out[:, :HD // 2] = x1 * c - x2 * s
    out[:, HD // 2:] = x2 * c + x1 * s
    return out.reshape(-1)

def forward(tokens):
    Kc = [None] * NL
    Vc = [None] * NL
    x = None
    for pos, tok in enumerate(tokens):
        x = W("model.embed_tokens.weight")[tok].copy()
        for l in range(NL):
            p = f"model.layers.{l}."
            h = rms(x, W(p + "input_layernorm.weight"))
            q = h @ W(p + "self_attn.q_proj.weight").T + W(p + "self_attn.q_proj.bias")
            k = h @ W(p + "self_attn.k_proj.weight").T + W(p + "self_attn.k_proj.bias")
            v = h @ W(p + "self_attn.v_proj.weight").T + W(p + "self_attn.v_proj.bias")
            q = rope(q, pos, NH)
            k = rope(k, pos, NKV)
            k = k.reshape(NKV, HD); v = v.reshape(NKV, HD)
            if Kc[l] is None:
                Kc[l] = np.zeros((0, NKV, HD), np.float32); Vc[l] = np.zeros((0, NKV, HD), np.float32)
            Kc[l] = np.concatenate([Kc[l], k[None]], 0)
            Vc[l] = np.concatenate([Vc[l], v[None]], 0)
            group = NH // NKV
            attn = np.zeros((NH, HD), np.float32)
            for hh in range(NH):
                kvh = hh // group
                qh = q.reshape(NH, HD)[hh]
                Kh = Kc[l][:, kvh, :]  # [t,HD]
                Vh = Vc[l][:, kvh, :]
                sc = (Kh @ qh) / math.sqrt(HD)
                sc = sc - sc.max()
                pr = np.exp(sc); pr /= pr.sum()
                attn[hh] = pr @ Vh
            attn = attn.reshape(-1)
            o = attn @ W(p + "self_attn.o_proj.weight").T
            x = x + o
            h2 = rms(x, W(p + "post_attention_layernorm.weight"))
            g = h2 @ W(p + "mlp.gate_proj.weight").T
            u = h2 @ W(p + "mlp.up_proj.weight").T
            d = (silu(g) * u) @ W(p + "mlp.down_proj.weight").T
            x = x + d
        xf = rms(x, W("model.norm.weight"))
        logits = xf @ W("model.embed_tokens.weight").T
    return logits

if __name__ == "__main__":
    toks = [int(a) for a in sys.argv[1:] if not a.startswith("-")]
    if not toks:
        toks = [9707]
    lg = forward(toks)
    top = np.argsort(-lg)[:10]
    print("REF TOP10", " ".join(f"{int(i)}:{float(lg[i]):.5f}" for i in top))
    print("REF ARGMAX", int(top[0]))
