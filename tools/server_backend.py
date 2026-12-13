"""Общие компоненты OpenAI-сервера: реестр, Backend, текстовые утилиты, tools."""
import os, sys, json, time, contextlib, threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
    import repl  # noqa: E402
import json_constrain  # noqa: E402
from server_utils import (  # noqa: E402,F401
    TOOL_RESPONSE_SCHEMA, extract_text, parse_tool_calls, sanitize, tools_prompt,
)


def load_registry():
    with open(os.path.join(paths.MODELS, "registry.json"), encoding="utf-8") as f:
        return json.load(f)


SERVER_CFG = os.path.join(paths.MODELS, "server.json")


def load_server_cfg():
    try:
        with open(SERVER_CFG, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_server_cfg(cfg):
    os.makedirs(os.path.dirname(SERVER_CFG), exist_ok=True)
    tmp = SERVER_CFG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    try:
        os.chmod(tmp, 0o600)
    except Exception:
        pass
    os.replace(tmp, SERVER_CFG)


def available_models():
    """Модели из registry.json, у которых есть manifest и .bin на диске."""
    try:
        reg = load_registry()
    except Exception:
        return []
    out = []
    for mid, m in (reg.get("models") or {}).items():
        try:
            ok = os.path.exists(os.path.join(paths.MODELS, m["manifest"])) and \
                 os.path.exists(os.path.join(paths.MODELS, m["bin"]))
            if ok:
                out.append(mid)
        except Exception:
            pass
    return out


class Backend:
    def __init__(self, model_id, ctx=2048, kv_int8=False, spec=None, spec_draft=None,
                 spec_k=4, idle_unload=0):
        self.ctx = int(ctx)
        self.lock = threading.RLock()
        self.kv_int8 = bool(kv_int8)
        self.spec = spec
        self.spec_draft = spec_draft
        self.spec_k = int(spec_k or 4)
        self.idle_unload = int(idle_unload or 0)
        self.model_id = None
        self.label = ""
        self.eng = None
        self.cached_ids = []
        self.last_used = time.time()
        self._stop = threading.Event()
        self._idle_thread = None
        self._load(model_id)
        if self.idle_unload > 0:
            self._idle_thread = threading.Thread(target=self._idle_loop, daemon=True)
            self._idle_thread.start()

    @property
    def loaded(self):
        return self.eng is not None

    def touch(self):
        self.last_used = time.time()

    def _load(self, model_id):
        reg = load_registry()
        meta = reg["models"][model_id]
        repl.use_tokenizer(meta.get("tokenizer", repl.MID))
        tgt = repl.Engine(meta["manifest"], meta["bin"], self.ctx, meta.get("config"),
                          kv_int8=self.kv_int8)
        if self.spec:
            if not self.spec_draft:
                raise RuntimeError("--spec requires --draft <model-id>")
            dm = reg["models"][self.spec_draft]
            draft = repl.Engine(dm["manifest"], dm["bin"], self.ctx, dm.get("config"),
                                kv_int8=self.kv_int8)
            eng = repl.SpecEngine(tgt, draft, self.ctx, k=self.spec_k)
        else:
            eng = tgt
        self.model_id = model_id
        self.label = meta.get("label", model_id)
        self.eng = eng
        self.cached_ids = []
        self.touch()
        print(f"[openai_server] loaded {model_id}", file=sys.stderr, flush=True)

    def _unload_locked(self):
        eng = self.eng
        if eng is None:
            return False
        self.eng = None
        self.cached_ids = []
        try:
            eng.close()
        except Exception as e:
            print(f"[openai_server] unload error: {e}", file=sys.stderr, flush=True)
        print(f"[openai_server] unloaded {self.model_id}", file=sys.stderr, flush=True)
        return True

    def unload(self):
        with self.lock:
            return self._unload_locked()

    def switch(self, model_id):
        """Загрузить модель, при необходимости выгрузив текущую."""
        if not model_id:
            model_id = self.model_id
        if not model_id:
            return
        if model_id == self.model_id and self.eng is not None:
            return
        try:
            reg = load_registry()
        except Exception:
            return
        if model_id not in (reg.get("models") or {}):
            return
        old = self.model_id
        if self.eng is not None:
            try:
                self.eng.close()
            except Exception:
                pass
            self.eng = None
            self.cached_ids = []
        try:
            self._load(model_id)
        except Exception as e:
            print(f"[openai_server] switch to {model_id} failed: {e}", file=sys.stderr, flush=True)
            if old:
                try:
                    self._load(old)
                except Exception:
                    pass

    def ensure(self, model_id=None):
        with self.lock:
            self.switch(model_id or self.model_id)

    def _idle_loop(self):
        while not self._stop.wait(1.0):
            if self.idle_unload <= 0 or not self.loaded:
                continue
            if time.time() - self.last_used < self.idle_unload:
                continue
            with self.lock:
                if self.loaded and time.time() - self.last_used >= self.idle_unload:
                    self._unload_locked()

    def close(self):
        self._stop.set()
        self.unload()

    def status(self):
        return {"loaded": self.loaded, "model": self.model_id, "label": self.label,
                "ctx": self.ctx, "kv_i8": self.kv_int8, "spec": bool(self.spec),
                "idle_unload": self.idle_unload, "last_used": int(self.last_used)}

    def tokenize(self, messages):
        msgs = sanitize(messages)
        limit = self.ctx - 8

        def enc(seq):
            return repl.tok.apply_chat_template(seq, add_generation_prompt=True, tokenize=True)

        ids = enc(msgs)
        if len(ids) <= limit:
            return ids

        system = [m for m in msgs if m["role"] == "system"]
        convo = [m for m in msgs if m["role"] != "system"]
        # убираем старую историю, оставляя минимум последнее сообщение
        while len(convo) > 1:
            ids = enc(system + convo)
            if len(ids) <= limit:
                return ids
            convo.pop(0)
        # одно последнее сообщение слишком большое (например, файл) — режем текст
        if convo:
            orig = str(convo[-1].get("content") or "")
            text = orig
            while text and len(enc(system + [{"role": convo[-1]["role"], "content": text + "\n[...обрезано]"}])) > limit:
                text = text[: max(1, int(len(text) * 0.85))]
            last = dict(convo[-1])
            last["content"] = text + ("\n[...обрезано]" if len(text) < len(orig) else "")
            convo = [last]
            ids = enc(system + convo)
            if len(ids) <= limit:
                return ids
        # остался только system — урезаем его
        sys_text = system[-1]["content"] if system else ""
        while sys_text and len(enc([{"role": "system", "content": sys_text}])) > limit:
            sys_text = sys_text[: int(len(sys_text) * 0.85)]
        base = [{"role": "system", "content": sys_text}] if sys_text else []
        return enc(base + [{"role": "user", "content": "..."}])[-limit:]

    def complete(self, messages, max_tokens=256, temperature=0.0, top_p=1.0, stream_cb=None,
                 model_id=None, json_mode=False, json_schema=None, retries=2):
        ids = self.tokenize(messages)
        mt = max(1, min(int(max_tokens or 256), self.ctx - len(ids) - 1))
        topk = 0 if temperature <= 0 else 40
        with self.lock:
            if model_id:
                self.switch(model_id)
            if self.eng is None:
                raise RuntimeError("model not loaded")
            self.touch()
            spec = isinstance(self.eng, repl.SpecEngine)
            # JSON-constrained режим идёт через target (draft-проверка тут не нужна)
            eng = self.eng.tgt if (spec and json_mode) else self.eng
            if spec and json_mode:
                self.eng.reset()
                self.cached_ids = []
            cached = getattr(self, "cached_ids", [])
            lcp = 0
            limit_lcp = min(len(cached), len(ids))
            while lcp < limit_lcp and cached[lcp] == ids[lcp]:
                lcp += 1
            if lcp > 0:
                eng.rewind(lcp)
                if lcp < len(ids):
                    eng.feed(ids[lcp:])
            else:
                eng.reset()
                eng.feed(ids)
            out_ids = []
            printed = [0]

            def on_tok(t):
                out_ids.append(t)
                if stream_cb is not None:
                    txt = repl.tok.decode(out_ids, skip_special_tokens=True)
                    if len(txt) > printed[0]:
                        delta = txt[printed[0]:]
                        printed[0] = len(txt)
                        stream_cb(delta)

            if json_mode:
                # constrained JSON: движок отдаёт кандидатов, клиент оставляет валидные
                text = ""
                n_try = 0 if stream_cb is not None else max(0, int(retries))
                for attempt in range(n_try + 1):
                    if attempt:
                        eng.rewind(len(ids))
                        out_ids.clear()
                        printed[0] = 0
                    temp = temperature if attempt == 0 else max(temperature, 0.4)
                    text, got = json_constrain.constrained_json(
                        eng, repl.tok, mt, temperature=temp, top_n=256,
                        on_delta=stream_cb)
                    out_ids.extend(got)
                    obj = json_constrain.parse_complete(text)
                    if obj is not None and json_constrain.schema_ok(obj, json_schema):
                        break
            else:
                eng.gen(mt, temperature, topk, top_p, on_tok)
                text = repl.tok.decode(out_ids, skip_special_tokens=True)
            if spec and json_mode:
                self.eng.reset()
                self.cached_ids = []
            else:
                self.cached_ids = list(ids) + list(out_ids)
            self.touch()

        if stream_cb is not None:
            text = ""
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                 "total_tokens": len(ids) + len(out_ids)}
        return text, usage


