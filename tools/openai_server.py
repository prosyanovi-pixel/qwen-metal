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
import os, sys, json, time, argparse, threading, contextlib, secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
    import repl  # noqa: E402  (Engine, токенизатор)

CTX = 2048

UI_HTML = r'''<!doctype html>
<html lang="ru" data-theme="dark"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>qwen-coder chat</title>
<style>
  :root{--bg:#0f1115;--fg:#e6e6e6;--panel:#171a21;--border:#262b36;--bubble:#1b1f27;--user:#1d4ed8;--muted:#9aa4b2;--chip:#242a36;}
  html[data-theme="light"]{--bg:#f7f8fa;--fg:#1a1a1a;--panel:#ffffff;--border:#e2e5ea;--bubble:#f0f2f5;--user:#2563eb;--muted:#6b7280;--chip:#e8ecf3;}
  *{box-sizing:border-box;}
  body{margin:0;font:15px/1.4 -apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg);}
  header{display:flex;gap:8px;align-items:center;padding:10px 14px;background:var(--panel);border-bottom:1px solid var(--border);flex-wrap:wrap;}
  header b{margin-right:6px;}
  select,input,button,textarea{font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:6px 8px;}
  button{cursor:pointer;background:var(--panel);border-color:var(--border);}
  #send{background:var(--user);border-color:var(--user);color:#fff;}
  button:disabled{opacity:.5;cursor:default;}
  #token{width:160px;}
  #status{margin-left:auto;color:var(--muted);font-size:13px;}
  #filesbar{display:none;gap:8px;flex-wrap:wrap;padding:8px 14px;background:var(--panel);border-bottom:1px solid var(--border);}
  .chip{background:var(--chip);border-radius:999px;padding:3px 10px;font-size:13px;}
  .chip a{color:var(--muted);text-decoration:none;margin-left:6px;}
  #log{height:calc(100vh - 220px);overflow:auto;padding:14px;display:flex;flex-direction:column;gap:10px;}
  .msg{display:flex;}
  .msg.user{justify-content:flex-end;}
  .bubble{max-width:min(820px,86%);padding:9px 12px;border-radius:12px;white-space:pre-wrap;word-wrap:break-word;}
  .user .bubble{background:var(--user);color:#fff;}
  .assistant .bubble{background:var(--bubble);border:1px solid var(--border);}
  footer{display:flex;gap:8px;padding:10px 14px;border-top:1px solid var(--border);background:var(--panel);}
  #input{flex:1;resize:none;height:46px;}
  .modal{position:fixed;inset:0;background:rgba(0,0,0,.5);display:none;align-items:center;justify-content:center;padding:16px;}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;max-width:560px;width:100%;}
  .card h3{margin:0 0 8px;}
  .row{display:flex;gap:8px;margin-top:10px;}
  .muted{color:var(--muted);font-size:13px;}
</style></head>
<body>
<header>
  <b>qwen-coder</b>
  <select id="model" title="модель (переключение при запросе)"></select>
  <input id="token" type="password" placeholder="API‑ключ (если включён)" autocomplete="off">
  <button id="theme">Тема</button>
  <button id="attach">Файл</button>
  <input id="file" type="file" multiple style="display:none">
  <button id="clear">Очистить</button>
  <button id="settingsbtn">Настройки</button>
  <span id="status"></span>
</header>
<div id="filesbar"></div>
<div id="log"></div>
<footer>
  <textarea id="input" placeholder="Вопрос… (Enter — отправить, Shift+Enter — перенос)"></textarea>
  <button id="send">Отправить</button>
</footer>
<div id="settings" class="modal">
  <div class="card">
    <h3>Настройки</h3>
    <p class="muted">Ключ нужен внешним клиентам (например, titan-crm). В браузере ключ не требуется.</p>
    <div class="row"><input id="apikey" readonly style="flex:1" placeholder="(API открыт — без ключа)"></div>
    <div class="row">
      <button id="genkey">Сгенерировать</button>
      <button id="copykey">Скопировать</button>
      <button id="clearkey">Отключить</button>
      <button id="closesettings">Закрыть</button>
    </div>
    <div id="setstatus" class="muted" style="margin-top:8px"></div>
  </div>
</div>
<script>
(function(){
  var messages=[], pending=[];
  var themeMode = localStorage.getItem('qc_theme') || 'auto';
  function $(id){return document.getElementById(id);}
  function applyTheme(){
    var m = themeMode==='auto' ? (matchMedia('(prefers-color-scheme: light)').matches?'light':'dark') : themeMode;
    document.documentElement.setAttribute('data-theme', m);
    $('theme').textContent = 'Тема: '+themeMode;
  }
  function renderFiles(){
    var box=$('filesbar'); box.innerHTML='';
    pending.forEach(function(f,i){
      var chip=document.createElement('span'); chip.className='chip'; chip.textContent=f.name+' ';
      var x=document.createElement('a'); x.href='#'; x.textContent='×';
      x.onclick=function(e){ e.preventDefault(); pending.splice(i,1); renderFiles(); };
      chip.appendChild(x); box.appendChild(chip);
    });
    box.style.display = pending.length ? 'flex' : 'none';
  }
  function refreshModels(){
    var token=$('token').value.trim();
    fetch('/v1/models',{headers: token?{Authorization:'Bearer '+token}:{}})
      .then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); })
      .then(function(j){
        var sel=$('model'); sel.innerHTML='';
        (j.data||[]).forEach(function(m){ var o=document.createElement('option'); o.value=m.id; o.textContent=m.id; sel.appendChild(o); });
        if(!sel.children.length){ var o=document.createElement('option'); o.textContent='(нет моделей)'; sel.appendChild(o); }
        var saved=localStorage.getItem('qc_model');
        if(saved){ for(var i=0;i<sel.options.length;i++){ if(sel.options[i].value===saved){ sel.selectedIndex=i; break; } } }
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
    var text=$('input').value.trim();
    if(!text && pending.length===0) return;
    var filesBlock='';
    pending.forEach(function(f){ filesBlock += '\n\n=== '+f.name+' ===\n'+'```\n'+f.text+'\n```\n'; });
    var names = pending.map(function(f){return f.name;});
    var display = text + (names.length ? '  [файлы: '+names.join(', ')+']' : '');
    var content = (filesBlock ? ('Файлы для обсуждения:'+filesBlock+'\n\n') : '') + text;
    $('input').value='';
    messages.push({role:'user',content:content}); addMsg('user',display);
    pending=[]; renderFiles();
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
              var line=lines[k]; if(line.indexOf('data: ')===0){
                var data=line.slice(6); if(data==='[DONE]'){ stop=true; break; }
                try{ var j=JSON.parse(data); var d=j.choices&&j.choices[0]&&j.choices[0].delta; if(d&&d.content){ acc+=d.content; bubble.textContent=acc; $('log').scrollTop=$('log').scrollHeight; } }catch(e){}
              }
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
    }).catch(function(e){ $('status').textContent = (e.message.indexOf('401')>=0) ? 'Ошибка 401: неверный/пустой API‑ключ' : ('Ошибка: '+e.message); })
      .finally(function(){ $('send').disabled=false; });
  }
  window.addEventListener('DOMContentLoaded', function(){
    $('token').value=localStorage.getItem('qc_token')||'';
    $('token').addEventListener('change', function(){ localStorage.setItem('qc_token',$('token').value.trim()); refreshModels(); });
    $('model').addEventListener('change', function(){ localStorage.setItem('qc_model',$('model').value); });
    $('theme').onclick=function(){ themeMode = themeMode==='auto'?'light':(themeMode==='light'?'dark':'auto'); localStorage.setItem('qc_theme',themeMode); applyTheme(); };
    $('attach').onclick=function(){ $('file').click(); };
    $('file').onchange=function(){
      var fs=$('file').files;
      for(var i=0;i<fs.length;i++){ (function(file){
        if(file.size>300000){ $('status').textContent='Файл слишком большой: '+file.name; return; }
        var r=new FileReader();
        r.onload=function(){ var t=String(r.result); if(t.indexOf('\u0000')>=0){ $('status').textContent='Похоже, бинарный файл: '+file.name; return; } pending.push({name:file.name,text:t}); renderFiles(); };
        r.readAsText(file);
      })(fs[i]); }
      $('file').value='';
    };
    $('send').onclick=send;
    $('clear').onclick=function(){ messages=[]; $('log').innerHTML=''; };
    $('input').addEventListener('keydown', function(e){ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send(); } });
    fetch('/health').then(function(r){ return r.json(); }).then(function(h){
      if(h.auth){ $('token').placeholder='API‑ключ (необязательно в браузере)'; }
    }).catch(function(){});
    function setSettingsMsg(t){ $('setstatus').textContent=t; }
    $('settingsbtn').onclick=function(){
      fetch('/api/settings').then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); })
        .then(function(j){ $('apikey').value=j.api_key||''; setSettingsMsg(j.auth?'Ключ активен':'Ключ не задан — внешний API открыт'); $('settings').style.display='flex'; })
        .catch(function(e){ alert('Настройки: '+e.message); });
    };
    $('closesettings').onclick=function(){ $('settings').style.display='none'; };
    $('genkey').onclick=function(){
      fetch('/api/settings/key',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'generate'})})
        .then(function(r){ return r.json().then(function(j){ return {ok:r.ok,j:j}; }); })
        .then(function(x){ if(!x.ok) throw new Error((x.j.error&&x.j.error.message)||'error'); $('apikey').value=x.j.api_key||''; setSettingsMsg('Новый ключ сгенерирован — укажите его в CRM/внешнем клиенте'); })
        .catch(function(e){ setSettingsMsg('Ошибка: '+e.message); });
    };
    $('copykey').onclick=function(){
      var v=$('apikey').value; if(!v){ setSettingsMsg('Ключа нет'); return; }
      function done(){ setSettingsMsg('Скопировано'); }
      if(navigator.clipboard&&navigator.clipboard.writeText){ navigator.clipboard.writeText(v).then(done).catch(function(){ $('apikey').select(); document.execCommand('copy'); done(); }); }
      else { $('apikey').select(); document.execCommand('copy'); done(); }
    };
    $('clearkey').onclick=function(){
      fetch('/api/settings/key',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'clear'})})
        .then(function(r){ return r.json(); })
        .then(function(){ $('apikey').value=''; setSettingsMsg('Ключ отключён — внешний API открыт'); })
        .catch(function(e){ setSettingsMsg('Ошибка: '+e.message); });
    };
    applyTheme(); renderFiles(); refreshModels();
  });
})();
</script>
</body></html>
'''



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
        self.lock = threading.Lock()
        self._load(model_id)

    def _load(self, model_id):
        reg = load_registry()
        meta = reg["models"][model_id]
        self.model_id = model_id
        self.label = meta.get("label", model_id)
        self.eng = repl.Engine(meta["manifest"], meta["bin"], CTX, meta.get("config"))

    def switch(self, model_id):
        """Переключить модель (в рамках блокировки). При ошибке — откат к прежней."""
        if not model_id or model_id == self.model_id:
            return
        try:
            reg = load_registry()
        except Exception:
            return
        if model_id not in (reg.get("models") or {}):
            return
        old = self.model_id
        try:
            self.eng.close()
        except Exception:
            pass
        try:
            self._load(model_id)
        except Exception as e:
            print(f"[openai_server] switch to {model_id} failed: {e}", file=sys.stderr, flush=True)
            try:
                self._load(old)
            except Exception:
                pass

    def ensure(self, model_id):
        with self.lock:
            self.switch(model_id)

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

    def complete(self, messages, max_tokens=256, temperature=0.0, top_p=1.0, stream_cb=None, model_id=None):
        ids = self.tokenize(messages)
        mt = max(1, min(int(max_tokens or 256), CTX - len(ids) - 1))
        topk = 0 if temperature <= 0 else 40
        with self.lock:
            if model_id:
                self.switch(model_id)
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
                                  "auth": bool(Handler.api_key), "ctx": CTX})
            return
        if path == "/api/settings":
            if not self._same_origin():
                self._send_json(403, {"error": {"message": "forbidden"}})
                return
            self._send_json(200, {"auth": bool(Handler.api_key), "api_key": Handler.api_key or ""})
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
                {"id": m, "object": "model", "created": int(time.time()), "owned_by": "local"}
                for m in ids
            ]}
            self._send_json(200, body)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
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
        if not self._authorized():
            self._send_json(401, {"error": {"message": "unauthorized"}})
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
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or 256
        temperature = req.get("temperature", 0.0) or 0.0
        top_p = req.get("top_p", 1.0) or 1.0
        stream = bool(req.get("stream"))
        ts = int(time.time())
        cid = f"chatcmpl-local-{ts}"

        if not stream:
            text, usage = self.backend.complete(messages, max_tokens, temperature, top_p, model_id=model)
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
                stream_cb=lambda d: chunk({"content": d}), model_id=model)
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
            Handler.backend.eng.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
