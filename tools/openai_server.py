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
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
    import repl  # noqa: E402  (Engine, токенизатор)
import json_constrain  # noqa: E402

CTX = 2048
KV_I8 = False

UI_HTML = r'''<!doctype html>
<html lang="ru" data-theme="dark"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>qwen-coder</title>
<style>
  :root{--bg:#0f1115;--fg:#e6e6e6;--panel:#171a21;--panel2:#12151b;--border:#262b36;--bubble:#1b1f27;--user:#1d4ed8;--muted:#9aa4b2;--chip:#242a36;--code:#0b0e13;}
  html[data-theme="light"]{--bg:#f7f8fa;--fg:#1a1a1a;--panel:#ffffff;--panel2:#f1f3f6;--border:#e2e5ea;--bubble:#f0f2f5;--user:#2563eb;--muted:#6b7280;--chip:#e8ecf3;--code:#f3f4f6;}
  *{box-sizing:border-box;}
  body{margin:0;display:flex;height:100vh;overflow:hidden;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;}
  button,select,input,textarea{font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:7px 9px;}
  button{cursor:pointer;background:var(--panel);}
  button.primary{background:var(--user);border-color:var(--user);color:#fff;}
  #send{height:48px;padding:0 16px;white-space:nowrap;}
  button:disabled{opacity:.5;cursor:default;}
  /* sidebar */
  #sidebar{width:260px;flex:0 0 260px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;}
  #brand{display:flex;align-items:center;justify-content:space-between;padding:14px 14px 10px;font-weight:600;}
  #newchat{margin:0 12px 8px;}
  #chatlist{flex:1;overflow:auto;padding:0 8px 8px;}
  .chatitem{display:flex;align-items:center;gap:6px;padding:9px 10px;border-radius:8px;cursor:pointer;color:var(--fg);margin-bottom:2px;}
  .chatitem:hover{background:var(--panel2);}
  .chatitem.active{background:var(--chip);}
  .chatitem .title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:14px;}
  .chatitem .del{opacity:0;color:var(--muted);border:0;background:transparent;padding:2px 6px;}
  .chatitem:hover .del{opacity:1;}
  #sidebar .foot{padding:8px 12px;border-top:1px solid var(--border);display:flex;gap:8px;}
  /* main */
  #main{flex:1;display:flex;flex-direction:column;min-width:0;}
  #topbar{display:flex;gap:8px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--border);background:var(--panel);}
  #topbar .spacer{flex:1;}
  #model{max-width:280px;}
  #log{flex:1;overflow:auto;}
  #loginner{max-width:860px;margin:0 auto;padding:22px 18px;display:flex;flex-direction:column;gap:16px;}
  .msg{display:flex;}
  .msg.user{justify-content:flex-end;}
  .bubble{max-width:100%;padding:11px 14px;border-radius:14px;word-wrap:break-word;}
  .user .bubble{background:var(--user);color:#fff;max-width:80%;}
  .assistant .bubble{background:var(--bubble);border:1px solid var(--border);width:100%;}
  .bubble pre{background:var(--code);border:1px solid var(--border);border-radius:10px;padding:10px 12px;overflow:auto;margin:8px 0;}
  .bubble code{background:var(--code);padding:1px 5px;border-radius:6px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;}
  .bubble pre code{padding:0;background:transparent;}
  .welcome{max-width:820px;margin:12vh auto 0;text-align:center;padding:0 18px;}
  .welcome h1{font-size:30px;margin:0 0 14px;}
  .sugg{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:14px;}
  .sugg button{background:var(--panel);border:1px solid var(--border);border-radius:999px;padding:8px 14px;font-size:14px;}
  /* footer */
  #filesbar{display:none;gap:8px;flex-wrap:wrap;padding:0 0 6px;}
  .chip{background:var(--chip);border-radius:999px;padding:3px 10px;font-size:13px;}
  .chip a{color:var(--muted);text-decoration:none;margin-left:6px;}
  footer{display:flex;gap:8px;align-items:flex-end;padding:10px 0 14px;}
  #input{flex:1;resize:none;height:48px;max-height:200px;padding:12px 12px;line-height:1.4;}
  #wrapfooter{max-width:860px;margin:0 auto;width:100%;padding:0 16px;box-sizing:border-box;}
  #status{color:var(--muted);font-size:12px;padding:0 0 6px;}
  /* modal */
  .modal{position:fixed;inset:0;background:rgba(0,0,0,.5);display:none;align-items:center;justify-content:center;padding:16px;z-index:10;}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px;max-width:560px;width:100%;}
  .card h3{margin:0 0 10px;}
  .row{display:flex;gap:8px;margin-top:10px;align-items:center;}
  .muted{color:var(--muted);font-size:13px;}
  @media (max-width:760px){ #sidebar{display:none;} }
  .iconbtn{display:inline-flex;align-items:center;justify-content:center;height:48px;padding:0 12px;}
  .banner{display:none;gap:8px;align-items:center;flex-wrap:wrap;background:rgba(245,158,11,.15);border:1px solid rgba(245,158,11,.5);border-radius:8px;padding:8px 10px;margin-bottom:6px;font-size:13px;}
  .banner button{padding:5px 10px;}
  .note .bubble{background:var(--panel2);border:1px dashed var(--border);color:var(--muted);white-space:pre-wrap;width:100%;}
</style></head>
<body>
<aside id="sidebar">
  <div id="brand"><span>qwen-coder</span></div>
  <button id="newchat">＋ Новый чат</button>
  <div id="chatlist"></div>
  <div class="foot">
    <button id="settingsbtn" style="flex:1">Настройки</button>
  </div>
</aside>

<main id="main">
  <div id="topbar">
    <select id="model" title="модель (переключение при запросе)"></select>
    <div class="spacer"></div>
  </div>
  <div id="log"><div id="loginner"></div></div>
  <div id="wrapfooter">
    <div id="filesbar"></div>
    <div id="ctxbanner" class="banner">
      <span>Контекст заполнен.</span>
      <button id="summbtn">Новый чат с резюме</button>
      <button id="forcebtn">Всё равно отправить</button>
    </div>
    <div id="status"></div>
    <div id="ctxinfo" class="muted" style="padding:0 0 6px"></div>
    <footer>
      <button id="attach" class="iconbtn" title="Прикрепить файл"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.5l-7.8 7.8a5.5 5.5 0 1 1-7.8-7.8l8.5-8.5a3.7 3.7 0 0 1 5.2 5.2l-8.5 8.5a1.8 1.8 0 1 1-2.6-2.6l7.8-7.8"/></svg></button>
      <input id="file" type="file" multiple style="display:none">
      <textarea id="input" placeholder="Сообщение… (Enter — отправить, Shift+Enter — перенос)"></textarea>
      <button id="send" class="primary">Отправить</button>
    </footer>
  </div>
</main>

<div id="settings" class="modal">
  <div class="card">
    <h3>Настройки</h3>
    <div class="row">
      <span class="muted" style="width:70px">Тема</span>
      <select id="themesel">
        <option value="auto">системная</option>
        <option value="light">светлая</option>
        <option value="dark">тёмная</option>
      </select>
    </div>
    <hr style="border:0;border-top:1px solid var(--border);margin:14px 0">
    <div class="muted">API‑ключ — для внешних клиентов (titan-crm, curl). В браузере не нужен.</div>
    <div class="row"><input id="apikey" readonly style="flex:1" placeholder="(API открыт — без ключа)"></div>
    <div class="row">
      <button id="genkey">Сгенерировать</button>
      <button id="copykey">Скопировать</button>
      <button id="clearkey">Отключить</button>
      <button id="closesettings" style="margin-left:auto">Закрыть</button>
    </div>
    <div id="setstatus" class="muted" style="margin-top:8px"></div>
  </div>
</div>

<script>
(function(){
  var LS_CHATS='qc_chats', LS_MODEL='qc_model', LS_THEME='qc_theme';
  var chats=[], currentId=null, pending=[], themeMode=localStorage.getItem(LS_THEME)||'auto', abortCtrl=null, ctxTokens=4096;
  function $(id){return document.getElementById(id);}
  function uid(){return Math.random().toString(36).slice(2,10);}
  function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
  function md(t){
    var parts=String(t).split('```'), out='';
    for(var i=0;i<parts.length;i++){
      if(i%2===1){
        var code=parts[i], lang='', nl=code.indexOf('\n');
        if(nl>=0){ lang=code.slice(0,nl).trim(); code=code.slice(nl+1); }
        out+='<pre><code>'+esc(code.replace(/\n$/,''))+'</code></pre>';
      } else {
        var seg=esc(parts[i]);
        seg=seg.replace(/`([^`]+)`/g,'<code>$1</code>');
        seg=seg.replace(/\n/g,'<br>');
        out+=seg;
      }
    }
    return out;
  }
  function applyTheme(){
    var m = themeMode==='auto' ? (matchMedia('(prefers-color-scheme: light)').matches?'light':'dark') : themeMode;
    document.documentElement.setAttribute('data-theme', m);
    $('themesel').value=themeMode;
  }
  function loadChats(){ try{ chats=JSON.parse(localStorage.getItem(LS_CHATS)||'[]'); }catch(e){ chats=[]; } if(!Array.isArray(chats)) chats=[]; }
  function saveChats(){
    try{ localStorage.setItem(LS_CHATS, JSON.stringify(chats)); }
    catch(e){ while(chats.length>1){ chats.pop(); try{ localStorage.setItem(LS_CHATS, JSON.stringify(chats)); break; }catch(_){} } }
  }
  function cur(){ for(var i=0;i<chats.length;i++){ if(chats[i].id===currentId) return chats[i]; } return null; }
  function newChat(){
    var c={id:uid(),title:'Новый чат',messages:[],updatedAt:Date.now()};
    chats.unshift(c); currentId=c.id; saveChats(); renderChatList(); renderMessages();
  }
  function selectChat(id){ currentId=id; renderChatList(); renderMessages(); }
  function delChat(id,e){ e.stopPropagation(); chats=chats.filter(function(c){return c.id!==id;}); if(currentId===id){ if(chats.length){ currentId=chats[0].id; } else { newChat(); return; } } saveChats(); renderChatList(); renderMessages(); }
  function renderChatList(){
    var box=$('chatlist'); box.innerHTML='';
    chats.forEach(function(c){
      var d=document.createElement('div'); d.className='chatitem'+(c.id===currentId?' active':'');
      var t=document.createElement('span'); t.className='title'; t.textContent=(c.full?'[полон] ':'')+(c.title||'Чат');
      var x=document.createElement('button'); x.className='del'; x.textContent='×';
      x.onclick=function(e){ delChat(c.id,e); };
      d.appendChild(t); d.appendChild(x);
      d.onclick=function(){ selectChat(c.id); };
      box.appendChild(d);
    });
  }
  function welcomeHtml(){
    return '<div class="welcome"><h1>Чем помочь?</h1>'
      + '<div class="sugg">'
      + '<button data-q="Напиши функцию на TypeScript для сортировки массива">Напиши функцию</button>'
      + '<button data-q="Объясни, что делает этот код">Объясни код</button>'
      + '<button data-q="Найди баг в функции и предложи исправление">Найди баг</button>'
      + '</div></div>';
  }
  function renderMessages(){
    var c=cur(); var box=$('loginner'); box.innerHTML='';
    if(!c || !c.messages.length){ box.innerHTML=welcomeHtml();
      Array.prototype.forEach.call(box.querySelectorAll('.sugg button'), function(b){ b.onclick=function(){ $('input').value=b.getAttribute('data-q'); $('input').focus(); }; });
      updateCtx(); return;
    }
    c.messages.forEach(function(m){
      if(m.role==='system'){ appendBubble('note', m.content||''); }
      else { appendBubble(m.role, m.role==='assistant'?md(m.content):(m.display||m.content)); }
    });
    $('log').scrollTop=$('log').scrollHeight; updateCtx();
  }
  function appendBubble(role, htmlOrText, isHtml){
    var d=document.createElement('div'); d.className='msg '+role;
    var b=document.createElement('div'); b.className='bubble';
    if(isHtml) b.innerHTML=htmlOrText; else b.textContent=htmlOrText;
    d.appendChild(b); $('loginner').appendChild(d); return b;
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
    fetch('/v1/models').then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); })
      .then(function(j){
        var sel=$('model'); sel.innerHTML='';
        (j.data||[]).forEach(function(m){ var o=document.createElement('option'); o.value=m.id; o.textContent=m.id; sel.appendChild(o); });
        if(!sel.children.length){ var o=document.createElement('option'); o.textContent='(нет моделей)'; sel.appendChild(o); }
        var saved=localStorage.getItem(LS_MODEL);
        if(saved){ for(var i=0;i<sel.options.length;i++){ if(sel.options[i].value===saved){ sel.selectedIndex=i; break; } } }
      })
      .catch(function(e){ $('status').textContent='Модели: '+e.message; });
  }
  function setStatus(t){ $('status').textContent=t||''; }
  function updateCtx(){
    var c=cur(); var box=$('ctxinfo'); var ban=$('ctxbanner'); if(!box) return;
    if(!c || !c.messages.length){ box.textContent='контекст: 0 / '+ctxTokens+' токенов'; box.style.color=''; if(ban) ban.style.display='none'; return; }
    fetch('/api/tokenize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:c.messages.map(function(m){return {role:m.role,content:m.content};})})})
      .then(function(r){ return r.json(); })
      .then(function(j){
        var used=j.effective||0, ctx=j.ctx||ctxTokens, maxn=512;
        var pct=Math.round(used*100/Math.max(1,ctx));
        var truncated=((j.raw||0)>used);
        var full=(used+maxn>ctx)||truncated;
        var cc=cur();
        if(cc && cc.full!==full){ cc.full=full; saveChats(); renderChatList(); }
        var s='контекст: '+used+' / '+ctx+' токенов ('+pct+'%)';
        if(truncated) s+=' — история обрезается';
        if(used+maxn>ctx) s+=' · мало места под ответ';
        box.textContent=s;
        box.style.color=(used+maxn>ctx)?'#ef4444':(pct>80?'#f59e0b':'');
        if(ban) ban.style.display = full ? 'flex' : 'none';
      }).catch(function(){});
  }
  function setSending(on){
    var btn=$('send');
    btn.textContent = on ? 'Стоп' : 'Отправить';
    btn.classList.toggle('primary', !on);
    if(on){ btn.onclick=function(){ if(abortCtrl){ abortCtrl.abort(); } }; }
    else { btn.onclick=send; }
  }
  function forkWithSummary(){
    var c=cur(); if(!c || !c.messages.length) return;
    setStatus('делаю резюме…'); setSending(true);
    fetch('/api/summarize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:$('model').value, messages:c.messages.map(function(m){return {role:m.role,content:m.content};})})})
      .then(function(r){ return r.json().then(function(j){ return {ok:r.ok,j:j}; }); })
      .then(function(x){
        if(!x.ok) throw new Error((x.j&&x.j.error&&x.j.error.message)||'summarize error');
        var summary=x.j.summary||'';
        c.full=true; c.updatedAt=Date.now();
        var nc={id:uid(), title:'Продолжение: '+(c.title||'чат'),
                messages:[{role:'system',content:'Резюме предыдущего диалога:\n'+summary}],
                summaryOf:c.id, updatedAt:Date.now()};
        chats.unshift(nc); currentId=nc.id; saveChats(); renderChatList(); renderMessages(); setStatus('');
      })
      .catch(function(e){ setStatus('резюме: '+e.message); })
      .finally(function(){ setSending(false); });
  }
  function send(){
    var c=cur(); if(!c) return;
    if(c.full){ $('ctxbanner').style.display='flex'; setStatus('чат заполнен — создайте новый с резюме или нажмите «Всё равно отправить»'); return; }
    var text=$('input').value.trim();
    if(!text && pending.length===0) return;
    var filesBlock='';
    pending.forEach(function(f){ filesBlock += '\n\n=== '+f.name+' ===\n'+'```\n'+f.text+'\n```\n'; });
    var names=pending.map(function(f){return f.name;});
    var display=text+(names.length?('  [файлы: '+names.join(', ')+']'):'');
    var content=(filesBlock?('Файлы для обсуждения:'+filesBlock+'\n\n'):'')+text;
    $('input').value=''; $('input').style.height='48px';
    c.messages.push({role:'user',content:content,display:display});
    if(!c.title || c.title==='Новый чат'){ c.title=(display||text||'Чат').slice(0,48); }
    c.updatedAt=Date.now();
    pending=[]; renderFiles(); saveChats(); renderChatList();
    if(c.messages.length===1) renderMessages(); else { appendBubble('user', display); }
    $('log').scrollTop=$('log').scrollHeight;
    updateCtx();
    var bubble=appendBubble('assistant','',false); var acc='';
    $('log').scrollTop=$('log').scrollHeight;
    var model=$('model').value;
    abortCtrl = (typeof AbortController!=='undefined') ? new AbortController() : null;
    setSending(true); setStatus('генерирую…');
    var payload={model:model,messages:c.messages.map(function(m){return {role:m.role,content:m.content};}),stream:true,temperature:0.2,max_tokens:512};
    fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:abortCtrl?abortCtrl.signal:undefined})
      .then(function(resp){
        if(!resp.ok) return resp.text().then(function(t){ throw new Error('HTTP '+resp.status+' '+t.slice(0,140)); });
        var reader=resp.body.getReader(); var dec=new TextDecoder(); var buf='';
        function pump(){
          return reader.read().then(function(r){
            if(r.done) return;
            buf+=dec.decode(r.value,{stream:true});
            var i, stop=false;
            while((i=buf.indexOf('\n\n'))>=0){
              var chunk=buf.slice(0,i); buf=buf.slice(i+2);
              var lines=chunk.split('\n');
              for(var k=0;k<lines.length;k++){
                var line=lines[k];
                if(line.indexOf('data: ')===0){
                  var data=line.slice(6);
                  if(data==='[DONE]'){ stop=true; break; }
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
      })
      .then(function(){
        bubble.innerHTML = md(acc);
        c.messages.push({role:'assistant',content:acc});
        c.updatedAt=Date.now(); saveChats(); setStatus(''); updateCtx();
      })
      .catch(function(e){
        if(e && (e.name==='AbortError')){ bubble.textContent=acc+'\n[остановлено]'; if(acc){ c.messages.push({role:'assistant',content:acc}); saveChats(); } setStatus('остановлено'); }
        else { bubble.textContent='Ошибка: '+e.message; setStatus('ошибка'); }
      })
      .finally(function(){ abortCtrl=null; setSending(false); $('log').scrollTop=$('log').scrollHeight; });
  }
  window.addEventListener('DOMContentLoaded', function(){
    loadChats();
    if(!chats.length){ newChat(); } else { currentId=chats[0].id; renderChatList(); renderMessages(); }
    applyTheme();
    fetch('/health').then(function(r){ return r.json(); }).then(function(h){ if(h && h.ctx){ ctxTokens=h.ctx; updateCtx(); } }).catch(function(){});
    $('model').addEventListener('change', function(){ localStorage.setItem(LS_MODEL,$('model').value); });
    $('themesel').addEventListener('change', function(){ themeMode=$('themesel').value; localStorage.setItem(LS_THEME,themeMode); applyTheme(); });
    $('newchat').onclick=newChat;
    $('attach').onclick=function(){ $('file').click(); };
    function addAttachment(file){
      if(file.size>20000000){ setStatus('Файл > 20 МБ: '+file.name); return; }
      setStatus('извлекаю текст: '+file.name);
      fetch('/api/extract?name='+encodeURIComponent(file.name), {method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file})
        .then(function(r){ return r.json().then(function(j){ return {ok:r.ok,j:j}; }); })
        .then(function(x){
          if(!x.ok){ setStatus((x.j&&x.j.error&&x.j.error.message)||'не удалось извлечь текст'); return; }
          var t=x.j.text||'';
          var budget=Math.min(16000, Math.max(2000, (ctxTokens||4096)*2));
          if(t.length>budget){ t=t.slice(0,budget)+'\n\n[... файл обрезан до '+budget+' символов; контекст '+ctxTokens+' токенов ...]'; }
          pending.push({name:file.name,text:t}); renderFiles(); setStatus('');
        })
        .catch(function(e){ setStatus('Ошибка загрузки: '+e.message); });
    }
    $('file').onchange=function(){
      var fs=$('file').files;
      for(var i=0;i<fs.length;i++){ addAttachment(fs[i]); }
      $('file').value='';
    };
    $('send').onclick=send;
    $('summbtn').onclick=forkWithSummary;
    $('forcebtn').onclick=function(){ var c=cur(); if(!c) return; c.full=false; saveChats(); renderChatList(); $('ctxbanner').style.display='none'; send(); };
    $('input').addEventListener('input', function(){ this.style.height='auto'; this.style.height=Math.min(200,this.scrollHeight)+'px'; });
    $('input').addEventListener('keydown', function(e){ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send(); } });
    // settings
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
    renderFiles(); refreshModels();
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


def extract_text(name, data):
    """Извлечь текст из загруженного файла: pdf (pypdf), docx (zip), иначе — текст."""
    ext = os.path.splitext(str(name))[1].lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception:
            raise ValueError("PDF: не установлен pypdf (pip install pypdf)")
        import io as _io
        try:
            reader = PdfReader(_io.BytesIO(data))
            parts = [ (pg.extract_text() or "") for pg in reader.pages ]
            return "\n".join(parts)
        except Exception as e:
            raise ValueError(f"PDF не читается: {e}")
    if ext == ".docx":
        import io as _io, zipfile, re as _re
        try:
            with zipfile.ZipFile(_io.BytesIO(data)) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            xml = _re.sub(r"</w:p>", "\n", xml)
            return _re.sub(r"<[^>]+>", "", xml)
        except Exception as e:
            raise ValueError(f"DOCX не читается: {e}")
    try:
        txt = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            txt = data.decode("latin-1")
        except Exception:
            raise ValueError("Бинарный файл (не текст)")
    if "\x00" in txt:
        raise ValueError("Бинарный файл (не текст)")
    return txt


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
    def __init__(self, model_id, kv_int8=False, spec=None, spec_draft=None, spec_k=4):
        self.lock = threading.Lock()
        self.kv_int8 = bool(kv_int8)
        self.spec = spec
        self.spec_draft = spec_draft
        self.spec_k = int(spec_k or 4)
        self._load(model_id)

    def _load(self, model_id):
        reg = load_registry()
        meta = reg["models"][model_id]
        self.model_id = model_id
        self.label = meta.get("label", model_id)
        repl.use_tokenizer(meta.get("tokenizer", repl.MID))
        tgt = repl.Engine(meta["manifest"], meta["bin"], CTX, meta.get("config"),
                          kv_int8=self.kv_int8)
        if self.spec:
            if not self.spec_draft:
                raise RuntimeError("--spec requires --draft <model-id>")
            dm = reg["models"][self.spec_draft]
            draft = repl.Engine(dm["manifest"], dm["bin"], CTX, dm.get("config"),
                                kv_int8=self.kv_int8)
            self.eng = repl.SpecEngine(tgt, draft, CTX, k=self.spec_k)
        else:
            self.eng = tgt

    def switch(self, model_id):
        """Переключить модель (в рамках блокировки). При ошибке — откат к прежней."""
        if not model_id or model_id == self.model_id:
            return
        self.cached_ids = []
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
        mt = max(1, min(int(max_tokens or 256), CTX - len(ids) - 1))
        topk = 0 if temperature <= 0 else 40
        with self.lock:
            if model_id:
                self.switch(model_id)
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

        if stream_cb is not None:
            text = ""
        usage = {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                 "total_tokens": len(ids) + len(out_ids)}
        return text, usage


TOOL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["name", "arguments"],
            },
        },
        "content": {"type": "string"},
    },
    "additionalProperties": False,
}


def tools_prompt(tools, tool_choice=None):
    specs = []
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        specs.append({"name": fn.get("name"), "description": fn.get("description", ""),
                      "parameters": fn.get("parameters", {"type": "object", "properties": {}})})
    forced = None
    if isinstance(tool_choice, dict):
        forced = (tool_choice.get("function") or {}).get("name")
    elif isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required"):
        forced = tool_choice
    lines = [
        "You can call tools. Respond with ONLY valid JSON, no markdown fences.",
        'To call tools: {"tool_calls":[{"name":"<tool>","arguments":{...}}]}',
        'If no tool is needed: {"content":"<answer>"}',
        "Available tools (JSON): " + json.dumps(specs, ensure_ascii=False),
    ]
    if forced:
        lines.append(f"You must call the tool named {forced!r}.")
    elif tool_choice == "required":
        lines.append("You must call at least one tool.")
    return "\n".join(lines)


def parse_tool_calls(obj, cid):
    """Возвращает (tool_calls, content) в формате OpenAI."""
    if not isinstance(obj, dict):
        return [], None
    raw = obj.get("tool_calls")
    if raw is None and "name" in obj and "arguments" in obj:
        raw = [obj]
    calls = []
    for i, c in enumerate(raw or []):
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments", {})
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        elif not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append({"id": f"call_{cid}_{i}", "type": "function",
                      "function": {"name": name, "arguments": args}})
    content = obj.get("content")
    return calls, content if isinstance(content, str) else None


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
                {"id": m, "object": "model", "created": int(time.time()),
                 "owned_by": "local", "context_length": CTX}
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
    args = ap.parse_args()
    global CTX, KV_I8
    CTX = args.ctx
    KV_I8 = bool(args.kv_int8)

    print(f"[openai_server] loading {args.model} (ctx={CTX}, kv_i8={'on' if KV_I8 else 'off'}"
          f"{', spec=' + args.draft if args.spec else ''}) ...", flush=True)
    Handler.backend = Backend(args.model, kv_int8=KV_I8, spec=args.spec,
                              spec_draft=args.draft, spec_k=args.spec_k)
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
