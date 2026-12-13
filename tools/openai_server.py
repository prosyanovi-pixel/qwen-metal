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
import os, sys, json, time, argparse, threading, contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
    import repl  # noqa: E402  (Engine, токенизатор)

CTX = 2048

UI_HTML = r'''<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>qwen-coder chat</title>
<style>
  :root { color-scheme: light dark; }
  body { margin:0; font:15px/1.4 -apple-system,Segoe UI,Roboto,sans-serif; background:#0f1115; color:#e6e6e6; }
  header { display:flex; gap:8px; align-items:center; padding:10px 14px; background:#171a21; border-bottom:1px solid #262b36; flex-wrap:wrap; }
  header b { margin-right:6px; }
  select,input,button,textarea { font:inherit; background:#0f1115; color:#e6e6e6; border:1px solid #2b3140; border-radius:8px; padding:6px 8px; }
  button { cursor:pointer; background:#2563eb; border-color:#2563eb; color:#fff; }
  button:disabled { opacity:.5; cursor:default; }
  #token { width:150px; }
  #status { margin-left:auto; color:#9aa4b2; font-size:13px; }
  #log { height: calc(100vh - 190px); overflow:auto; padding:14px; display:flex; flex-direction:column; gap:10px; }
  .msg { display:flex; }
  .msg.user { justify-content:flex-end; }
  .bubble { max-width:min(760px,85%); padding:9px 12px; border-radius:12px; white-space:pre-wrap; word-wrap:break-word; }
  .user .bubble { background:#1d4ed8; color:#fff; }
  .assistant .bubble { background:#1b1f27; border:1px solid #262b36; }
  footer { display:flex; gap:8px; padding:10px 14px; border-top:1px solid #262b36; background:#171a21; }
  #input { flex:1; resize:none; height:44px; }
</style></head>
<body>
<header>
  <b>qwen-coder</b>
  <select id="model" title="модель"></select>
  <input id="token" type="password" placeholder="API‑ключ (если включён)" autocomplete="off">
  <button id="clear" title="очистить">Очистить</button>
  <span id="status"></span>
</header>
<div id="log"></div>
<footer>
  <textarea id="input" placeholder="Вопрос… (Enter — отправить, Shift+Enter — перенос)"></textarea>
  <button id="send">Отправить</button>
</footer>
<script>
(function(){
  var messages=[];
  var $=function(id){return document.getElementById(id);};
  function refreshModels(){
    var token=$('token').value.trim();
    fetch('/v1/models',{headers: token?{Authorization:'Bearer '+token}:{}})
      .then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); })
      .then(function(j){
        var sel=$('model'); sel.innerHTML='';
        (j.data||[]).forEach(function(m){ var o=document.createElement('option'); o.value=m.id; o.textContent=m.id; sel.appendChild(o); });
        if(!sel.children.length){ var o=document.createElement('option'); o.textContent='(нет моделей)'; sel.appendChild(o); }
        $('status').textContent='';
      })
      .catch(function(e){ $('status').textContent = (e.message.indexOf('401')>=0) ? 'HTTP 401: введите/проверьте API‑ключ' : ('Модели: '+e.message); });
  }
  function addMsg(role,text){
    var d=document.createElement('div'); d.className='msg '+role;
    var b=document.createElement('div'); b.className='bubble'; b.textContent=text||''; d.appendChild(b);
    $('log').appendChild(d); $('log').scrollTop=$('log').scrollHeight; return b;
  }
  function send(){
    var text=$('input').value.trim(); if(!text) return;
    $('input').value='';
    messages.push({role:'user',content:text}); addMsg('user',text);
    var bubble=addMsg('assistant',''); var acc='';
    var token=$('token').value.trim(); var model=$('model').value;
    $('send').disabled=true; $('status').textContent='генерирую…';
    fetch('/v1/chat/completions',{method:'POST',
      headers:Object.assign({'Content-Type':'application/json'}, token?{Authorization:'Bearer '+token}:{}),
      body:JSON.stringify({model:model,messages:messages,stream:true,temperature:0.2,max_tokens:512})
    }).then(function(resp){
      if(!resp.ok) return resp.text().then(function(t){ throw new Error('HTTP '+resp.status+' '+t.slice(0,140)); });
      var reader=resp.body.getReader(); var dec=new TextDecoder(); var buf='';
      function pump(){
        return reader.read().then(function(r){
          if(r.done){ return; }
          buf+=dec.decode(r.value,{stream:true});
          var i, stop=false;
          while((i=buf.indexOf('\n\n'))>=0){
            var chunk=buf.slice(0,i); buf=buf.slice(i+2);
            var lines=chunk.split('\n');
            for(var k=0;k<lines.length;k++){
              var line=lines[k]; if(line.indexOf('data: ')!==0) continue;
              var data=line.slice(6); if(data==='[DONE]'){ stop=true; break; }
              try{ var j=JSON.parse(data); var d=j.choices&&j.choices[0]&&j.choices[0].delta; if(d&&d.content){ acc+=d.content; bubble.textContent=acc; $('log').scrollTop=$('log').scrollHeight; } }catch(e){}
            }
            if(stop) break;
          }
          if(stop) return;
          return pump();
        });
      }
      return pump();
    }).then(function(){
      messages.push({role:'assistant',content:acc});
      $('status').textContent='готово';
    }).catch(function(e){ $('status').textContent='Ошибка: '+e.message; })
      .finally(function(){ $('send').disabled=false; });
  }
  window.addEventListener('DOMContentLoaded', function(){
    $('token').value=localStorage.getItem('qc_token')||'';
    $('token').addEventListener('change', function(){ localStorage.setItem('qc_token',$('token').value.trim()); refreshModels(); });
    $('send').onclick=send;
    $('clear').onclick=function(){ messages=[]; $('log').innerHTML=''; };
    $('input').addEventListener('keydown', function(e){ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send(); } });
    fetch('/health').then(function(r){ return r.json(); }).then(function(h){
      if(h.auth){
        $('token').placeholder='API‑ключ обязателен';
        if(!$('token').value.trim()){ $('status').textContent='Введите API‑ключ'; $('token').focus(); }
      }
    }).catch(function(){});
    refreshModels();
  });
})();
</script>
</body></html>'''



def load_registry():
    with open(os.path.join(paths.MODELS, "registry.json"), encoding="utf-8") as f:
        return json.load(f)


def sanitize(messages):
    """Оставить только system/user/assistant с текстовым content."""
    out = []
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant"):
            continue
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if not isinstance(content, str):
            continue
        if role == "assistant" and not content.strip():
            continue
        out.append({"role": role, "content": content})
    return out or [{"role": "user", "content": "ping"}]


class Backend:
    def __init__(self, model_id):
        reg = load_registry()
        meta = reg["models"][model_id]
        self.model_id = model_id
        self.label = meta.get("label", model_id)
        self.eng = repl.Engine(meta["manifest"], meta["bin"], CTX, meta.get("config"))
        self.lock = threading.Lock()

    def tokenize(self, messages):
        msgs = sanitize(messages)
        limit = CTX - 8

        def enc(seq):
            return repl.tok.apply_chat_template(seq, add_generation_prompt=True, tokenize=True)

        ids = enc(msgs)
        if len(ids) <= limit:
            return ids

        # Сохраняем system (там RAG-фрагменты/персона), режем самую старую историю.
        system = [m for m in msgs if m["role"] == "system"]
        convo = [m for m in msgs if m["role"] != "system"]
        last = ids
        while convo:
            ids = enc(system + convo)
            last = ids
            if len(ids) <= limit:
                return ids
            convo.pop(0)

        # Остался только system — при необходимости урезаем его текст.
        sys_text = system[-1]["content"] if system else ""
        while sys_text and len(enc([{"role": "system", "content": sys_text}])) > limit:
            sys_text = sys_text[: int(len(sys_text) * 0.8)]
        base = [{"role": "system", "content": sys_text}] if sys_text else []
        return enc(base + [{"role": "user", "content": "..."}])[-limit:]

    def complete(self, messages, max_tokens=256, temperature=0.0, top_p=1.0, stream_cb=None):
        ids = self.tokenize(messages)
        mt = max(1, min(int(max_tokens or 256), CTX - len(ids) - 1))
        topk = 0 if temperature <= 0 else 40
        with self.lock:
            self.eng.reset()
            self.eng.feed(ids)
            out_ids = []
            printed = [0]
            text_parts = []

            def on_tok(t):
                out_ids.append(t)
                if stream_cb is not None:
                    txt = repl.tok.decode(out_ids, skip_special_tokens=True)
                    if len(txt) > printed[0]:
                        delta = txt[printed[0]:]
                        printed[0] = len(txt)
                        stream_cb(delta)
                else:
                    text_parts.append(t)

            self.eng.gen(mt, temperature, topk, top_p, on_tok)

        if stream_cb is None:
            text = repl.tok.decode(out_ids, skip_special_tokens=True)
        else:
            text = ""
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                 "total_tokens": len(ids) + len(out_ids)}
        return text, usage


class Handler(BaseHTTPRequestHandler):
    backend = None
    api_key = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # тише
        pass

    def _authorized(self):
        key = Handler.api_key
        if not key:
            return True
        h = (self.headers.get("Authorization") or "").strip()
        return h == f"Bearer {key}" or h == key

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
                                  "auth": bool(Handler.api_key), "ctx": CTX})
            return
        if not self._authorized():
            self._send_json(401, {"error": {"message": "unauthorized"}})
            return
        if path.endswith("/models"):
            model = self.backend.model_id
            body = {"object": "list", "data": [
                {"id": model, "object": "model", "created": int(time.time()), "owned_by": "local"}
            ]}
            self._send_json(200, body)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self._authorized():
            self._send_json(401, {"error": {"message": "unauthorized"}})
            return
        path = self.path.split("?")[0].rstrip("/")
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
        messages = req.get("messages") or []
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or 256
        temperature = req.get("temperature", 0.0) or 0.0
        top_p = req.get("top_p", 1.0) or 1.0
        stream = bool(req.get("stream"))
        ts = int(time.time())
        cid = f"chatcmpl-local-{ts}"

        if not stream:
            text, usage = self.backend.complete(messages, max_tokens, temperature, top_p)
            body = {
                "id": cid, "object": "chat.completion", "created": ts, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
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
            holder = {}
            text, usage = self.backend.complete(
                messages, max_tokens, temperature, top_p,
                stream_cb=lambda d: chunk({"content": d}))
            holder["usage"] = usage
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
    args = ap.parse_args()
    CTX = args.ctx

    print(f"[openai_server] loading {args.model} (ctx={CTX}) ...", flush=True)
    Handler.backend = Backend(args.model)
    Handler.api_key = args.api_key
    auth = "auth=on" if args.api_key else "auth=off"
    print(f"[openai_server] ready: http://{args.host}:{args.port}/v1  model={args.model}  {auth}", flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            Handler.backend.eng.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
