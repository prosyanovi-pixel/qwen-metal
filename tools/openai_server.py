#!/usr/bin/env python3
"""OpenAI-совместимый локальный сервер поверх Metal-движка.

Минимальный контракт, который использует titan-crm (provider='custom'):
  GET  /v1/models
  POST /v1/chat/completions   (stream и non-stream, response_format игнорируется)

Запуск:
  python3 tools/openai_server.py --model qwen3b-int8 --port 8787
Затем в titan-crm: provider=custom, baseUrl=http://127.0.0.1:8787/v1,
apiKey любой непустой, model=qwen3b-int8.
"""
import os, sys, json, time, argparse, contextlib, secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
    import repl  # noqa: E402  (Engine, токенизатор)
import json_constrain  # noqa: E402

CTX = 2048
KV_I8 = False

WEBUI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui.html")


def load_webui():
    try:
        with open(WEBUI_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return "<!doctype html><meta charset='utf-8'><h1>webui.html не найден</h1>"


UI_HTML = load_webui()



from server_backend import (  # noqa: E402
    Backend, TOOL_RESPONSE_SCHEMA, tools_prompt, parse_tool_calls,
    load_registry, load_server_cfg, save_server_cfg, available_models,
    extract_text, sanitize,
)


class Handler(BaseHTTPRequestHandler):
    backend = None
    api_key = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # тише
        pass

    def _same_origin(self):
        if (self.headers.get("Sec-Fetch-Site") or "").lower() == "same-origin":
            return True
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        if origin and host:
            try:
                return urlparse(origin).netloc == host
            except Exception:
                pass
        return False

    def _authorized(self):
        key = Handler.api_key
        if not key:
            return True
        h = (self.headers.get("Authorization") or "").strip()
        if h == f"Bearer {key}" or h == key:
            return True
        return self._same_origin()

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def _unsupported(self, method):
        print(f"[openai_server] unsupported method {method} {self.path}", file=sys.stderr, flush=True)
        self._send_json(405, {"error": {"message": f"method {method} not allowed; use POST /v1/chat/completions"}})

    def do_PUT(self):
        self._unsupported("PUT")

    def do_PATCH(self):
        self._unsupported("PATCH")

    def do_DELETE(self):
        self._unsupported("DELETE")

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("", "/ui", "/index.html"):
            self._send_html(200, UI_HTML)
            return
        if path in ("/health", "/healthz"):
            self._send_json(200, {"status": "ok", "model": self.backend.model_id,
                                  "loaded": self.backend.loaded,
                                  "auth": bool(Handler.api_key), "ctx": CTX})
            return
        if path == "/api/settings":
            if not self._same_origin():
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            self._send_json(200, {"auth": bool(Handler.api_key), "api_key": Handler.api_key or ""})
            return
        if path == "/api/status":
            if not (self._same_origin() or self._authorized()):
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            self._send_json(200, self.backend.status())
            return
        if not self._authorized():
            self._send_json(401, {"error": {"message": "unauthorized"}})
            return
        if path.endswith("/models"):
            ids = available_models()
            cur = self.backend.model_id
            if cur in ids:
                ids = [cur] + [m for m in ids if m != cur]
            elif ids:
                ids = ids
            else:
                ids = [cur]
            body = {"object": "list", "data": [
                {"id": m, "object": "model", "created": int(time.time()),
                 "owned_by": "local", "context_length": CTX}
                for m in ids
            ]}
            self._send_json(200, body)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/api/unload":
            if not (self._same_origin() or self._authorized()):
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            changed = self.backend.unload()
            self._send_json(200, {"unloaded": changed, **self.backend.status()})
            return
        if path == "/api/load":
            if not (self._same_origin() or self._authorized()):
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                req = {}
            model = req.get("model") or self.backend.model_id
            try:
                self.backend.ensure(model)
            except Exception as e:
                self._send_json(500, {"error": {"message": f"load failed: {e}"}})
                return
            self._send_json(200, self.backend.status())
            return
        if path.endswith("/api/settings/key"):
            if not self._same_origin():
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                self._send_json(400, {"error": {"message": f"bad json: {e}"}})
                return
            action = str(req.get("action") or "generate")
            if action == "clear":
                Handler.api_key = ""
                try:
                    save_server_cfg({})
                except Exception:
                    pass
                self._send_json(200, {"auth": False, "api_key": ""})
                return
            if action == "set":
                newk = str(req.get("key") or "").strip()
                if len(newk) < 8:
                    self._send_json(400, {"error": {"message": "key too short (min 8)"}})
                    return
            else:
                newk = secrets.token_hex(12)
            Handler.api_key = newk
            try:
                save_server_cfg({"api_key": newk})
            except Exception as e:
                print(f"[openai_server] save key failed: {e}", file=sys.stderr, flush=True)
            self._send_json(200, {"auth": True, "api_key": newk})
            return
        if path == "/api/extract":
            if not self._same_origin():
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except Exception:
                n = 0
            if n <= 0:
                self._send_json(400, {"error": {"message": "empty body"}})
                return
            if n > 20_000_000:
                self._send_json(413, {"error": {"message": "file too large (>20MB)"}})
                return
            data = self.rfile.read(n)
            qs = parse_qs(urlparse(self.path).query)
            name = (qs.get("name", ["file"])[0])[:200]
            try:
                text = extract_text(name, data)
            except ValueError as e:
                self._send_json(415, {"error": {"message": str(e)}})
                return
            except Exception as e:
                self._send_json(500, {"error": {"message": f"extract error: {e}"}})
                return
            if not text.strip():
                self._send_json(422, {"error": {"message": "Не удалось извлечь текст (возможно, скан/изображение — нужен OCR)"}})
                return
            self._send_json(200, {"name": name, "text": text, "chars": len(text)})
            return
        if path == "/api/tokenize":
            if not self._same_origin():
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                self._send_json(400, {"error": {"message": f"bad json: {e}"}})
                return
            msgs = req.get("messages") or []
            try:
                raw = len(repl.tok.apply_chat_template(sanitize(msgs), add_generation_prompt=True, tokenize=True))
            except Exception:
                raw = 0
            try:
                eff = len(self.backend.tokenize(msgs))
            except Exception:
                eff = 0
            self._send_json(200, {"raw": raw, "effective": eff, "ctx": CTX, "limit": CTX - 8})
            return
        if path == "/api/summarize":
            if not self._same_origin():
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                self._send_json(400, {"error": {"message": f"bad json: {e}"}})
                return
            msgs = req.get("messages") or []
            model = req.get("model") or self.backend.model_id
            convo = [m for m in sanitize(msgs) if m.get("role") != "system"]
            instr = ("Сделай краткое резюме диалога: ключевые факты, принятые решения, "
                     "код/файлы, договорённости и открытые вопросы. Пиши по-русски, максимум ~300 слов.")
            prompt = [{"role": "system", "content": instr}] + convo + [{"role": "user", "content": "Резюме:"}]
            try:
                text, usage = self.backend.complete(prompt, max_tokens=384, temperature=0.1, model_id=model)
            except Exception as e:
                self._send_json(500, {"error": {"message": f"summarize failed: {e}"}})
                return
            if not text.strip():
                self._send_json(422, {"error": {"message": "пустое резюме"}})
                return
            self._send_json(200, {"summary": text.strip(), "usage": usage})
            return
        if not self._authorized():
            self._send_json(401, {"error": {"message": "unauthorized"}})
            return
        if path == "/v1/tokenize":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                self._send_json(400, {"error": {"message": f"bad json: {e}"}})
                return
            msgs = req.get("messages") or []
            try:
                raw = len(repl.tok.apply_chat_template(sanitize(msgs), add_generation_prompt=True, tokenize=True))
            except Exception:
                raw = 0
            try:
                eff = len(self.backend.tokenize(msgs))
            except Exception:
                eff = 0
            self._send_json(200, {"model": self.backend.model_id, "tokens_raw": raw,
                                  "tokens_effective": eff, "ctx": CTX, "limit": CTX - 8})
            return
        if not path.endswith("/chat/completions"):
            self._send_json(404, {"error": {"message": "not found"}})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._send_json(400, {"error": {"message": f"bad json: {e}"}})
            return

        model = req.get("model") or self.backend.model_id
        if model:
            self.backend.ensure(model)
        model = self.backend.model_id
        messages = req.get("messages") or []
        rf = req.get("response_format")
        is_json_rf = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
        json_schema = None
        json_mode = False
        tools = req.get("tools")
        tool_choice = req.get("tool_choice")
        tool_mode = bool(tools) and tool_choice != "none"

        if tool_mode:
            json_mode = True
            json_schema = TOOL_RESPONSE_SCHEMA
            messages = [{"role": "system", "content": tools_prompt(tools, tool_choice)}] + list(messages)
        elif is_json_rf:
            json_mode = True
            hint = "Respond ONLY with valid JSON. Do not include markdown fences or extra text."
            if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), dict):
                json_schema = rf["json_schema"].get("schema")
                if json_schema:
                    hint += f" Follow this JSON schema: {json.dumps(json_schema, ensure_ascii=False)}"
            messages = [{"role": "system", "content": hint}] + list(messages)

        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or 256
        temperature = req.get("temperature", 0.0) or 0.0
        top_p = req.get("top_p", 1.0) or 1.0
        stream = bool(req.get("stream"))
        ts = int(time.time())
        cid = f"chatcmpl-local-{ts}"

        if not stream:
            text, usage = self.backend.complete(
                messages, max_tokens, temperature, top_p, model_id=model,
                json_mode=json_mode, json_schema=json_schema)
            message = {"role": "assistant", "content": text}
            finish = "stop"
            if json_mode:
                obj = json_constrain.parse_complete(text)
                if tool_mode:
                    calls, content = parse_tool_calls(obj, cid)
                    if calls:
                        message = {"role": "assistant", "content": None, "tool_calls": calls}
                        finish = "tool_calls"
                    elif content is not None:
                        message["content"] = content
                elif obj is not None:
                    message["content"] = json.dumps(obj, ensure_ascii=False)
            body = {
                "id": cid, "object": "chat.completion", "created": ts, "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage,
            }
            self._send_json(200, body)
            return

        # SSE-стриминг
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()

        def chunk(delta, finish=None, usage=None):
            obj = {"id": cid, "object": "chat.completion.chunk", "created": ts, "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                obj["usage"] = usage
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())
            self.wfile.flush()

        try:
            chunk({"role": "assistant"})
            if tool_mode:
                # tool-calls не стримим по кускам: отдаём одним чанком
                text, usage = self.backend.complete(
                    messages, max_tokens, temperature, top_p, model_id=model,
                    json_mode=True, json_schema=json_schema)
                obj = json_constrain.parse_complete(text)
                calls, content = parse_tool_calls(obj, cid)
                if calls:
                    chunk({"tool_calls": calls}, finish="tool_calls", usage=usage)
                else:
                    chunk({"content": (content if content is not None else text)},
                          finish="stop", usage=usage)
            else:
                text, usage = self.backend.complete(
                    messages, max_tokens, temperature, top_p,
                    stream_cb=lambda d: chunk({"content": d}), model_id=model,
                    json_mode=json_mode, json_schema=json_schema)
                chunk({}, finish="stop", usage=usage)
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:
            try:
                chunk({"content": f"\n[error: {e}]"}, finish="stop")
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            except Exception:
                pass

    def _send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, code, html):
        data = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)


def main():
    global CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("QC_MODEL", "qwen3b-int8"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("QC_PORT", "8787")))
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--host", default=os.environ.get("QC_HOST", "127.0.0.1"))
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY", ""))
    ap.add_argument("--kv-int8", action="store_true",
                    default=os.environ.get("QC_KV_INT8", "").lower() in ("1", "true", "yes"),
                    help="квантизовать KV-кэш в int8 (экономия VRAM)")
    ap.add_argument("--spec", action="store_true",
                    default=os.environ.get("QC_SPEC", "").lower() in ("1", "true", "yes"),
                    help="speculative decoding (draft-модель проверяется target-моделью)")
    ap.add_argument("--draft", default=os.environ.get("QC_DRAFT", "qwen1.5b-int4"),
                    help="id draft-модели для --spec")
    ap.add_argument("--spec-k", type=int, default=int(os.environ.get("QC_SPEC_K", "4")),
                    help="сколько токенов предлагает draft за шаг")
    ap.add_argument("--idle-unload", type=int,
                    default=int(os.environ.get("QC_IDLE_UNLOAD", "0")),
                    help="выгрузить модель после N секунд без запросов (0 = не выгружать)")
    args = ap.parse_args()
    global CTX, KV_I8
    CTX = args.ctx
    KV_I8 = bool(args.kv_int8)

    print(f"[openai_server] loading {args.model} (ctx={CTX}, kv_i8={'on' if KV_I8 else 'off'}"
          f"{', spec=' + args.draft if args.spec else ''}"
          f"{', idle_unload=' + str(args.idle_unload) if args.idle_unload else ''}) ...", flush=True)
    Handler.backend = Backend(args.model, CTX, kv_int8=KV_I8, spec=args.spec,
                              spec_draft=args.draft, spec_k=args.spec_k,
                              idle_unload=args.idle_unload)
    key = (args.api_key or "").strip()
    if key:
        try:
            save_server_cfg({"api_key": key})
        except Exception:
            pass
    else:
        key = str((load_server_cfg() or {}).get("api_key") or "")
    Handler.api_key = key
    auth = "auth=on" if key else "auth=off"
    print(f"[openai_server] ready: http://{args.host}:{args.port}/v1  model={args.model}  {auth}", flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            Handler.backend.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
