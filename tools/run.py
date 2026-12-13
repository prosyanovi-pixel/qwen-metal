import os, re, subprocess, sys
import paths
from transformers import AutoTokenizer

MID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MID)

def generate(prompt, gen=128, temp=0.2, topk=50, topp=0.9, ctx=2048, model="int8"):
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    man, binm = ("manifest_int8.json", "model_int8.bin") if model == "int8" else ("manifest.json", "model_fp16.bin")
    args = [paths.BIN] + [str(i) for i in ids] + \
           ["--gen", str(gen), "--temp", str(temp), "--topk", str(topk), "--topp", str(topp), "--ctx", str(ctx),
            "--man", man, "--bin", binm]
    env = dict(os.environ, ENG_DIR=paths.MODELS)
    r = subprocess.run(args, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stderr); sys.exit(1)
    for line in r.stdout.splitlines():
        if line.startswith(("prefill", "gen ", "weights", "DEVICE")):
            print("[engine]", line)
    m = re.search(r"^GEN(.*)$", r.stdout, re.M)
    gids = [int(x) for x in m.group(1).split()] if m else []
    return tok.decode(gids, skip_special_tokens=True), r.stdout

if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Write a TypeScript function that reverses a string."
    gen = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    text, _ = generate(prompt, gen=gen)
    print("=" * 60)
    print(text)
