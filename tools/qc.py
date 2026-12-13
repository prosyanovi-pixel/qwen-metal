#!/usr/bin/env python3
"""qc — минимальный opencode-подобный CLI поверх локального Metal-движка.

Возможности MVP:
  * интерактивный режим и one-shot;
  * выбор модели через models/registry.json (/model, -m, $QC_MODEL);
  * добавление файлов в контекст (/add, --file);
  * переиспользование KV-кэша между ходами (через repl.Engine/Chat).

Запуск:
  qc
  qc -m qwen1.5b-int8 "напиши функцию ..."
  qc --file src/a.ts "..."
"""
import os
import sys
import argparse
import contextlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import paths

# Импорт repl тянет transformers/torch (нужен только токенизатор) и печатает
# безвредные предупреждения NumPy/OpenSSL. Гасим их на время импорта.
with open(os.devnull, "w") as _devnull, contextlib.redirect_stderr(_devnull), contextlib.redirect_stdout(_devnull):
    import repl  # noqa: E402  (Engine, Chat, токенизатор)

REG_PATH = os.path.join(paths.MODELS, "registry.json")

HELP = """команды:
  /model [id]   показать список моделей или переключиться
  /add <path>   добавить файл(ы) к следующему сообщению
  /files        показать файлы, ожидающие отправки
  /context      показать модель и состояние контекста
  /reset        очистить диалог и файлы
  /compact      очистить диалог, сохранив ожидающие файлы
  /help         эта справка
  /quit, /exit  выход
"""


def load_registry():
    import json
    with open(REG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def files_block(paths_list):
    if not paths_list:
        return ""
    parts = ["\n\nContext files:"]
    for p in paths_list:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                src = f.read()
        except OSError as e:
            parts.append(f"\n=== {p} (unreadable: {e}) ===")
            continue
        ext = os.path.splitext(p)[1].lstrip(".")
        parts.append(f"\n=== {p} ===\n```{ext}\n{src}\n```")
    return "".join(parts)


class Qc:
    def __init__(self, reg, model_id, ctx, gen, temp, topk, topp, kv_int8=False,
                 spec=False, draft=None, spec_k=4):
        self.reg = reg
        self.ctx = ctx
        self.gen = gen
        self.temp = temp
        self.topk = topk
        self.topp = topp
        self.kv_int8 = kv_int8
        self.spec = spec
        self.draft = draft
        self.spec_k = spec_k
        self.files = []
        self.eng = None
        self._start(model_id)

    def _start(self, model_id):
        models = self.reg.get("models", {})
        if model_id not in models:
            avail = ", ".join(models) or "-"
            print(f"неизвестная модель: {model_id}; доступно: {avail}", file=sys.stderr)
            sys.exit(2)
        self.model_id = model_id
        self.meta = models[model_id]
        repl.use_tokenizer(self.meta.get("tokenizer", repl.MID))
        tgt = repl.Engine(self.meta["manifest"], self.meta["bin"], self.ctx,
                          self.meta.get("config"), kv_int8=self.kv_int8)
        if self.spec:
            dm = models.get(self.draft)
            if not dm:
                print(f"неизвестная draft-модель: {self.draft}", file=sys.stderr)
                sys.exit(2)
            draft = repl.Engine(dm["manifest"], dm["bin"], self.ctx,
                                dm.get("config"), kv_int8=self.kv_int8)
            self.eng = repl.SpecEngine(tgt, draft, self.ctx, k=self.spec_k)
        else:
            self.eng = tgt
        self.chat = repl.Chat(self.eng)

    def label(self):
        return self.meta.get("label", self.model_id)

    def switch(self, model_id):
        if model_id == self.model_id:
            print(f"[model] уже выбрана: {self.label()}")
            return
        try:
            self.eng.close()
        except Exception:
            pass
        self._start(model_id)
        print(f"[model] {self.label()}")

    def add_files(self, items):
        for p in items:
            if os.path.isfile(p):
                self.files.append(p)
                print(f"[add] {p}")
            else:
                print(f"[add] пропуск (не файл): {p}", file=sys.stderr)

    def ask(self, text):
        block = ""
        if self.files:
            block = files_block(self.files)
            self.files = []
        return self.chat.turn(text + block, maxn=self.gen, temp=self.temp,
                              topk=self.topk, topp=self.topp)

    def reset(self):
        self.eng.reset()
        self.chat = repl.Chat(self.eng)
        self.files = []
        print("[reset]")

    def compact(self):
        self.eng.reset()
        self.chat = repl.Chat(self.eng)
        print("[compact] диалог очищен, файлы сохранены")

    def info(self):
        print(f"модель : {self.label()} ({self.model_id})")
        print(f"ctx    : {self.ctx}   max_new: {self.gen}   temp: {self.temp}   top-k: {self.topk}   top-p: {self.topp}")
        print(f"kv i8  : {'on' if self.kv_int8 else 'off'}")
        if self.spec:
            print(f"spec   : on (draft={self.draft}, k={self.spec_k})")
        print(f"файлы  : {', '.join(self.files) if self.files else '-'}")
        print(f"fed    : {len(self.chat.fed)} токенов в KV-кэше")


def pick_model(qc):
    """Меню выбора модели по номеру (без ручного ввода id)."""
    models = list(qc.reg.get("models", {}).items())
    if not models:
        print("нет моделей в registry.json")
        return
    print("доступные модели:")
    for i, (mid, m) in enumerate(models, 1):
        mark = "*" if mid == qc.model_id else " "
        print(f" {mark} {i}) {mid}  —  {m.get('label', '')}")
    try:
        choice = input("номер или id (Enter — отмена): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if not choice:
        return
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(models):
            qc.switch(models[idx][0])
        else:
            print("нет такого номера")
        return
    qc.switch(choice)


def do_slash(qc, line):
    parts = line.strip().split()
    cmd = parts[0]
    args = parts[1:]
    if cmd in ("/quit", "/exit"):
        return False
    if cmd == "/help":
        print(HELP)
    elif cmd == "/model":
        if args:
            sel = args[0]
            models = list(qc.reg.get("models", {}).items())
            if sel.isdigit() and 1 <= int(sel) <= len(models):
                qc.switch(models[int(sel) - 1][0])
            else:
                qc.switch(sel)
        else:
            pick_model(qc)
    elif cmd == "/add":
        if not args:
            print("usage: /add <path> [path...]")
        else:
            qc.add_files(args)
    elif cmd == "/files":
        print("\n".join(qc.files) if qc.files else "(нет ожидающих файлов)")
    elif cmd == "/context":
        qc.info()
    elif cmd == "/reset":
        qc.reset()
    elif cmd == "/compact":
        qc.compact()
    else:
        print(f"неизвестная команда: {cmd}; /help — справка")
    return True


def interactive(qc):
    print(f"qc — {qc.label()}")
    print("введите /help для списка команд\n")
    while True:
        try:
            line = input("qc> ")
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\n(прервано, /quit для выхода)")
            continue
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if not do_slash(qc, line):
                break
            continue
        try:
            qc.ask(line)
        except KeyboardInterrupt:
            print("\n(генерация прервана)")
        print()
    try:
        qc.eng.close()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(prog="qc", description="Локальный кодинг-CLI поверх Metal-движка")
    ap.add_argument("prompt", nargs="*", help="запрос (если задан — one-shot и выход)")
    ap.add_argument("-m", "--model", default=os.environ.get("QC_MODEL"), help="id модели из registry.json")
    ap.add_argument("--file", action="append", default=[], help="файл в контекст (можно несколько раз)")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--topp", type=float, default=0.9)
    ap.add_argument("--kv-int8", action="store_true",
                    default=os.environ.get("QC_KV_INT8", "").lower() in ("1", "true", "yes"),
                    help="квантизовать KV-кэш в int8 (экономия VRAM)")
    ap.add_argument("--spec", action="store_true",
                    default=os.environ.get("QC_SPEC", "").lower() in ("1", "true", "yes"),
                    help="speculative decoding (draft-модель + target)")
    ap.add_argument("--draft", default=os.environ.get("QC_DRAFT", "qwen1.5b-int4"),
                    help="id draft-модели для --spec")
    ap.add_argument("--spec-k", type=int, default=int(os.environ.get("QC_SPEC_K", "4")),
                    help="сколько токенов предлагает draft за шаг")
    ap.add_argument("--select", action="store_true", help="меню выбора модели при старте")
    args = ap.parse_args()

    reg = load_registry()
    model_id = args.model or reg.get("default")
    if not model_id:
        print("в registry.json нет default и не задан -m", file=sys.stderr)
        sys.exit(2)

    qc = Qc(reg, model_id, args.ctx, args.gen, args.temp, args.topk, args.topp,
            kv_int8=args.kv_int8, spec=args.spec, draft=args.draft, spec_k=args.spec_k)

    if args.prompt:
        qc.add_files(args.file)
        qc.ask(" ".join(args.prompt))
        print()
        qc.eng.close()
    else:
        if args.select:
            pick_model(qc)
        if args.file:
            qc.add_files(args.file)
        interactive(qc)


if __name__ == "__main__":
    main()
