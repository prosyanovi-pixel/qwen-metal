#!/usr/bin/env python3
"""Проверка «полезности» модели: генерация → tsc --strict → поведенческий тест.

Делает несколько попыток (сэмплинг) и берёт лучшую.
Использование:
  python3 tests/verify_model.py --model qwen3b-int4 --attempts 3 --temp 0.4
"""
import os, sys, re, json, argparse, subprocess

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import paths  # noqa: E402

import contextlib
with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
    import repl  # noqa: E402

FEW = ("Example of the desired style:\n```ts\n/** A simple stack of numbers. */\n"
       "class NumStack {\n  private items: number[] = [];\n  /** Push a value. */\n"
       "  push(v: number): void { this.items.push(v); }\n}\n```\n")
SPEC = ("Specification:\n- Nodes hold a numeric key (number); no separate value.\n"
        "- insert: ignore duplicate keys.\n- search: return boolean.\n"
        "- delete: handle leaf, one child, two children (in-order successor).\n"
        "- inOrderTraversal: return number[] in ascending order.\n- height: return the number of nodes on the longest path from root to leaf; empty tree = 0.\n")
RESTRICT = ("\n- inOrderTraversal must return number[] (not a callback).\n"
            "- insert/search/delete must be recursive and correctly reattach child pointers.\n"
            "- Define `class TreeNode` first; finish the whole class before the closing ``` fence.\n"
            "- Return only TypeScript code; no usage examples and no prose.\n")
TASK = ("Write a TypeScript class named BinarySearchTree with insert, search, delete, "
        "inOrderTraversal, and height methods.")
PROMPT = FEW + "\n" + TASK + " Follow the same documented style.\n\n" + SPEC + RESTRICT

TEST = r"""
;(function(){
  try{
    const b = new BinarySearchTree();
    [5,3,7,2,4,6,8].forEach(function(v){ b.insert(v); });
    const arr = b.inOrderTraversal();
    const s1 = b.search(4), s2 = b.search(9);
    b.delete(4);
    const arr2 = b.inOrderTraversal();
    const h = b.height();
    const okArr = Array.isArray(arr)  && JSON.stringify(arr) ==='[2,3,4,5,6,7,8]';
    const okDel = Array.isArray(arr2) && JSON.stringify(arr2)==='[2,3,5,6,7,8]';
    console.log('TEST ' + ((okArr&&s1===true&&s2===false&&okDel&&h===3)?'PASS':'FAIL')
      + ' | inorder='+JSON.stringify(arr)+' delete4='+JSON.stringify(arr2)
      + ' height='+h+' search4='+s1+' search9='+s2);
  }catch(e){ console.log('TEST ERROR | '+e.message); }
})();
"""

def extract(txt):
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", txt, re.S)
    if m:
        return m.group(1), True
    m = re.search(r"```[a-zA-Z]*\n(.*)$", txt, re.S)
    return (m.group(1) if m else txt), False

def evaluate(code, closed, outdir, tag):
    ts = os.path.join(outdir, f"{tag}.ts")
    open(ts, "w").write(code + "\n")
    r = subprocess.run(["npx", "--yes", "-p", "typescript@5", "tsc", "--noEmit",
                        "--strict", "--target", "ES2020", "--skipLibCheck", ts],
                       capture_output=True, text=True)
    tsc_out = (r.stdout + r.stderr).strip()
    nerr = len([l for l in tsc_out.splitlines() if ": error TS" in l])
    open(os.path.join(outdir, f"{tag}.tsc.log"), "w").write(tsc_out + "\n")

    runfile = os.path.join(outdir, f"{tag}.run.ts")
    open(runfile, "w").write(code + "\n" + TEST)
    # Компилируем в JS: Node type-stripping не поддерживает parameter properties и т.п.
    jsdir = os.path.join(outdir, f"{tag}.jsdir")
    os.makedirs(jsdir, exist_ok=True)
    comp = subprocess.run(["npx", "--yes", "-p", "typescript@5", "tsc",
                           "--target", "ES2020", "--module", "commonjs",
                           "--skipLibCheck", "--rootDir", outdir, "--outDir", jsdir, runfile],
                          capture_output=True, text=True)
    jsfile = os.path.join(jsdir, os.path.basename(runfile)[:-3] + ".js")
    if os.path.exists(jsfile):
        rb = subprocess.run(["node", jsfile], capture_output=True, text=True)
        line = next((l for l in rb.stdout.splitlines() if l.startswith("TEST")), "")
        if not line:
            line = "TEST ERROR | " + (rb.stderr.strip().splitlines()[-1] if rb.stderr.strip() else "no output")
    else:
        msg = (comp.stdout + comp.stderr).strip().splitlines()
        line = "TEST ERROR | tsc emit failed: " + (msg[-1] if msg else "no output")
    open(os.path.join(outdir, f"{tag}.behave.log"), "w").write(line + "\n")
    behave = "PASS" if line.startswith("TEST PASS") else ("FAIL" if line.startswith("TEST FAIL") else "ERROR")

    t = code.lower()
    api = bool(re.search(r"inorder\w*\s*\(\s*\)\s*:\s*number\s*\[\]\s*", code, re.I))
    meth = sum(1 for x in ["insert", "search", "delete", "inorder", "height"] if x in t)
    return dict(tag=tag, closed=closed, tsc=(r.returncode == 0), nerr=nerr,
                api=api, meth=meth, behave=behave, line=line, chars=len(code))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3b-int4")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--gen", type=int, default=900)
    ap.add_argument("--temp", type=float, default=0.4)
    args = ap.parse_args()

    reg = json.load(open(os.path.join(paths.MODELS, "registry.json")))
    meta = reg["models"][args.model]
    repl.use_tokenizer(meta.get("tokenizer", repl.MID))
    outdir = os.path.join(paths.TESTS, "results", args.model)
    os.makedirs(outdir, exist_ok=True)

    full = repl.tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                        add_generation_prompt=True, tokenize=True)
    eng = repl.Engine(meta["manifest"], meta["bin"], 2048, meta.get("config"))
    results = []
    try:
        for i in range(args.attempts):
            eng.reset(); eng.feed(full)
            out = []
            eng.gen(args.gen, args.temp, 0 if args.temp <= 0 else 40, 0.9, lambda x: out.append(x))
            txt = repl.tok.decode(out, skip_special_tokens=True)
            open(os.path.join(outdir, f"raw_{i}.txt"), "w").write(txt)
            code, closed = extract(txt)
            m = evaluate(code, closed, outdir, f"attempt{i}")
            m["ptok"] = len(full); m["gen"] = len(out)
            results.append(m)
            print(f"[{i}] gen={len(out):4d} closed={closed} tsc={'OK' if m['tsc'] else 'FAIL'}"
                  f" err={m['nerr']} api[]={m['api']} meth={m['meth']} behave={m['behave']}")
    finally:
        eng.close()

    def score(m):
        return (m["tsc"] and m["behave"] == "PASS", m["tsc"], m["api"], m["meth"], m["chars"])
    best = max(results, key=score)
    summary = "\n".join(
        f"attempt{r['tag'].replace('attempt','')}: tsc={'OK' if r['tsc'] else 'FAIL'} err={r['nerr']} "
        f"behave={r['behave']} api[]={r['api']} meth={r['meth']} gen={r['gen']} chars={r['chars']}"
        for r in results
    )
    besttxt = (f"BEST={best['tag']} tsc={'OK' if best['tsc'] else 'FAIL'} behave={best['behave']} "
               f"useful={best['tsc'] and best['behave']=='PASS'}\n{best['line']}")
    open(os.path.join(outdir, "VERDICT.txt"), "w").write(summary + "\n\n" + besttxt + "\n")
    print("\n=== SUMMARY ===")
    print(summary)
    print("\n=== BEST ===")
    print(besttxt)
    print("saved ->", outdir)

if __name__ == "__main__":
    main()
