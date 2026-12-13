#!/usr/bin/env python3
import os, sys, time, subprocess
import paths
from transformers import AutoTokenizer

MID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EOS = 151645
_TOKS = {}


def use_tokenizer(model_id=None):
    """Переключить глобальный токенизатор (Qwen2.5/Qwen3 используют один vocab)."""
    global tok
    mid = model_id or MID
    if mid not in _TOKS:
        _TOKS[mid] = AutoTokenizer.from_pretrained(mid)
    tok = _TOKS[mid]
    return tok


tok = use_tokenizer(MID)


class Engine:
    def __init__(self, man, binm, ctx, cfg=None, kv_int8=False):
        env = dict(os.environ, ENG_DIR=paths.MODELS)
        cmd = [paths.BIN, "--repl", "--man", man, "--bin", binm, "--ctx", str(ctx)]
        if cfg:
            cmd += ["--cfg", cfg]
        if kv_int8:
            cmd += ["--kv-int8"]
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine died during init")
            if line.strip() == "READY":
                break

    def _cmd(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def reset(self):
        self._cmd("RESET")
        while True:
            line = self.p.stdout.readline()
            if line.startswith("OK") or line.startswith("ERR"):
                return line.strip()

    def rewind(self, pos):
        self._cmd(f"REWIND {int(pos)}")
        while True:
            line = self.p.stdout.readline()
            if line.startswith("OK") or line.startswith("ERR"):
                return line.strip()

    def add(self, ids):
        if not ids:
            return
        self._cmd("ADD " + " ".join(map(str, ids)))
        while True:
            line = self.p.stdout.readline()
            if line.startswith("OK") or line.startswith("ERR"):
                return line.strip()

    def prefill(self, ids):
        if not ids:
            return "OK 0"
        self._cmd("PREFILL " + " ".join(map(str, ids)))
        while True:
            line = self.p.stdout.readline()
            if line.startswith("OK") or line.startswith("ERR"):
                return line.strip()

    def feed(self, ids):
        if not ids:
            return
        if len(ids) >= 32:
            return self.prefill(ids)
        return self.add(ids)

    def candidates(self, n=256, temp=0.0, topk=0, topp=1.0):
        """Top-n (id, logit) по текущим логитам, без продвижения состояния."""
        self._cmd(f"CAND {int(n)} {temp} {int(topk)} {topp}")
        line = self.p.stdout.readline()
        if line.startswith("ERR"):
            raise RuntimeError(line.strip())
        parts = line.split()
        # CAND id logit id logit ... ; читаем до ENDC
        vals = parts[1:]
        out = []
        for i in range(0, len(vals) - 1, 2):
            out.append((int(vals[i]), float(vals[i + 1])))
        while True:
            tail = self.p.stdout.readline()
            if not tail or tail.startswith("ENDC"):
                break
        return out

    def push(self, tok_id):
        self._cmd(f"PUSH {int(tok_id)}")
        while True:
            line = self.p.stdout.readline()
            if line.startswith("OK") or line.startswith("ERR"):
                return line.strip()

    def verify(self, ids):
        """Прогнать до KMAX токенов батчем и вернуть argmax для каждой позиции."""
        if not ids:
            return []
        self._cmd("VERIFY " + " ".join(map(str, ids)))
        preds = {}
        err = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                break
            if line.startswith("ARGMAX "):
                _, i, t = line.split()
                preds[int(i)] = int(t)
            elif line.startswith("ERR"):
                err = line.strip()
            elif line.startswith("OK"):
                break
        if err and not preds:
            raise RuntimeError(err)
        return [preds[i] for i in sorted(preds)]

    def gen(self, n, temp, topk, topp, on_tok):
        self._cmd(f"GEN {n} {temp} {topk} {topp}")
        while True:
            line = self.p.stdout.readline()
            if not line:
                return
            if line.startswith("TOK "):
                on_tok(int(line.split()[1]))
            elif line.startswith("END"):
                return
            elif line.startswith("ERR"):
                sys.stderr.write("[engine] " + line.strip() + "\n"); return

    def close(self):
        try:
            if self.p.poll() is None:
                self._cmd("QUIT")
        except Exception:
            pass
        try:
            self.p.wait(timeout=2)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass
        for f in (self.p.stdin, self.p.stdout):
            try:
                if f:
                    f.close()
            except Exception:
                pass


class SpecEngine:
    """Speculative decoding: draft генерирует K токенов, target проверяет батчем.

    Greedy-режим (temp<=0). Для temp>0 откатывается к обычной генерации target.
    """

    def __init__(self, tgt, draft, ctx, k=4):
        self.tgt = tgt
        self.draft = draft
        self.ctx = int(ctx)
        self.k = max(1, int(k))
        self.pos = 0

    def reset(self):
        self.tgt.reset(); self.draft.reset(); self.pos = 0

    def feed(self, ids):
        if not ids:
            return
        self.tgt.feed(ids); self.draft.feed(ids)
        self.pos += len(ids)

    def rewind(self, pos):
        self.tgt.rewind(pos); self.draft.rewind(pos)
        self.pos = int(pos)

    def close(self):
        try: self.tgt.close()
        except Exception: pass
        try: self.draft.close()
        except Exception: pass

    def gen(self, n, temp, topk, topp, on_tok):
        if temp > 0:
            out = []
            self.tgt.gen(n, temp, topk, topp, lambda t: (out.append(t), on_tok(t)))
            if out:
                self.draft.feed(out)
                self.pos += len(out)
            return
        emitted = 0
        while emitted < n:
            rem = self.ctx - self.pos
            K = min(self.k, rem - 1, n - emitted)
            if K <= 0:
                break
            d = []
            self.draft.gen(K, 0.0, 0, 1.0, d.append)
            if not d:
                break
            pre = self.tgt.candidates(1)[0][0]
            preds = self.tgt.verify(d)
            acc = 0
            while acc < len(d):
                tp = pre if acc == 0 else preds[acc - 1]
                if d[acc] == tp:
                    acc += 1
                else:
                    break
            final = preds[-1] if acc == len(d) else (pre if acc == 0 else preds[acc - 1])
            for t in d[:acc]:
                on_tok(t); emitted += 1
                if t == EOS:
                    return
            on_tok(final); emitted += 1
            base = self.pos
            self.tgt.rewind(base + acc); self.draft.rewind(base + acc)
            self.tgt.push(final); self.draft.push(final)
            self.pos = base + acc + 1
            if final == EOS:
                return


class Chat:
    def __init__(self, eng):
        self.eng = eng
        self.fed = []
        self.started = False

    def turn(self, user, maxn=256, temp=0.2, topk=50, topp=0.9):
        if not self.started:
            full = tok.apply_chat_template([{"role": "user", "content": user}],
                                           add_generation_prompt=True, tokenize=True)
            t0 = time.time(); self.eng.feed(full); t1 = time.time()
            self.fed = list(full); self.started = True
        else:
            if self.fed and self.fed[-1] != EOS:
                self.eng.add([EOS]); self.fed.append(EOS)
            delta = tok.encode("\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n",
                               add_special_tokens=False)
            t0 = time.time(); self.eng.feed(delta); t1 = time.time()
            self.fed += delta
        out = []
        printed = [0]

        def on_tok(t):
            out.append(t)
            txt = tok.decode(out, skip_special_tokens=True)
            if len(txt) > printed[0]:
                sys.stdout.write(txt[printed[0]:]); sys.stdout.flush()
                printed[0] = len(txt)

        self.eng.gen(maxn, temp, topk, topp, on_tok)
        t2 = time.time()
        txt = tok.decode(out, skip_special_tokens=True)
        if len(txt) > printed[0]:
            sys.stdout.write(txt[printed[0]:]); sys.stdout.flush()
        self.fed += out
        dt = max(t2 - t1, 1e-6)
        sys.stderr.write(f"[prefill {1000*(t1-t0):.0f} ms | gen {len(out)} tok @ {len(out)/dt:.1f} tok/s]\n")
        return txt


def main():
    ctx = int(os.environ.get("CTX", "2048"))
    eng = Engine("manifest_int8.json", "model_int8.bin", ctx)
    chat = Chat(eng)
    inter = sys.stdin.isatty()
    try:
        while True:
            if inter:
                sys.stderr.write("\nUSER> "); sys.stderr.flush()
            line = sys.stdin.readline()
            if not line:
                break
            user = line.strip()
            if not user:
                continue
            if user in ("/quit", "/exit", "quit", "exit"):
                break
            sys.stdout.write("ASSISTANT:\n"); sys.stdout.flush()
            chat.turn(user)
            sys.stdout.write("\n"); sys.stdout.flush()
    finally:
        eng.close()


if __name__ == "__main__":
    main()
