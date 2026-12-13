#!/usr/bin/env python3
import os, sys, time, subprocess
import paths
from transformers import AutoTokenizer

MID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EOS = 151645
tok = AutoTokenizer.from_pretrained(MID)


class Engine:
    def __init__(self, man, binm, ctx, cfg=None):
        env = dict(os.environ, ENG_DIR=paths.MODELS)
        cmd = [paths.BIN, "--repl", "--man", man, "--bin", binm, "--ctx", str(ctx)]
        if cfg:
            cmd += ["--cfg", cfg]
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
            self._cmd("QUIT")
        except Exception:
            pass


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
