# OpenAI‑совместимый сервер

`tools/openai_server.py` — тонкий HTTP‑слой над движком. Реализует контракт, который
использует `titan-crm` (провайдер `custom`), и подходит для любого OpenAI‑совместимого клиента.

## Запуск
```bash
# локально, только 127.0.0.1, без авторизации
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096

# по сети с Bearer-токеном
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096 \
  --host 0.0.0.0 --api-key <TOKEN>
```
Флаги / env:
- `--model` (`QC_MODEL`) — id из `models/registry.json` (по умолчанию `qwen3b-int8`);
- `--port` (`QC_PORT`, 8787);
- `--ctx` — размер контекста (для 3B‑int8 рекомендуется **4096**);
- `--host` (`QC_HOST`, `127.0.0.1`; для сети — `0.0.0.0` или LAN/Tailscale IP);
- `--api-key` (`QC_API_KEY`) — если задан, требуется `Authorization: Bearer <key>`;
- `--kv-int8` (`QC_KV_INT8=1`) — int8‑кэш KV (экономия VRAM);
- `--spec` (`QC_SPEC=1`), `--draft` (`QC_DRAFT`, по умолчанию `qwen1.5b-int4`),
  `--spec-k` (`QC_SPEC_K`, 4) — speculative decoding (экспериментально; на текущих
  ядрах медленнее обычной генерации, по умолчанию выключен);
- `--idle-unload N` (`QC_IDLE_UNLOAD`) — выгрузить модель из VRAM после N секунд
  без запросов (0 = не выгружать). Модель загрузится лениво при следующем запросе.

## Эндпоинты
### `GET /v1/models`
```json
{"object":"list","data":[{"id":"qwen3b-int8","object":"model","created":1730000000,
 "owned_by":"local","context_length":4096}]}
```
`context_length` — размер контекста сервера (`--ctx`), одинаковый для всех доступных моделей процесса.

### `POST /v1/tokenize`
Bearer (или same-origin). Body `{"messages":[...]}` →
```json
{"model":"qwen3b-int8","tokens_raw":123,"tokens_effective":120,"ctx":4096,"limit":4088}
```
`tokens_raw` — полный размер, `tokens_effective` — сколько реально уйдёт после обрезки.
Удобно для индикатора контекста во внешних клиентах (CRM).
### `GET /api/status`
Same-origin или Bearer. Состояние движка:
```json
{"loaded":true,"model":"qwen3b-int8","label":"...","ctx":4096,
 "kv_i8":false,"spec":false,"idle_unload":0,"last_used":1730000000}
```

### `POST /api/unload`
Выгрузить модель и освободить VRAM (движок-процесс завершается). Ответ:
`{"unloaded":true,"loaded":false,...}`. Повторная выгрузка — `unloaded:false`.

### `POST /api/load`
Ленивая загрузка/переключение модели: body `{"model":"qwen3b-int8"}` (или `{}` —
текущая). Ответ — `status`. В веб-чате кнопки «Выгрузить/Загрузить» — в «Настройках».

### `POST /v1/chat/completions`
Тело (подмножество OpenAI): `model`, `messages`, `temperature`, `max_tokens`, `stream`,
`top_p`, `response_format`, `tools`, `tool_choice`.

- `response_format: {"type":"json_object"}` — ответ ограничивается синтаксически валидным JSON
  (constrained decoding по токенам).
- `response_format: {"type":"json_schema", "json_schema":{"schema":{...}}}` — то же + проверка
  базовой JSON Schema (type/required/properties/items/enum; при ошибке — ретраи).
- `tools` + `tool_choice` (`auto`/`required`/`none`/функция) — модель возвращает
  `message.tool_calls` и `finish_reason: "tool_calls"`. В стриминге tool‑calls отдаются
  одним чанком, `delta.content` — обычным потоком.

Non‑stream:
```json
{"id":"chatcmpl-local-...","object":"chat.completion","model":"qwen3b-int8",
 "choices":[{"index":0,"message":{"role":"assistant","content":"..."},"finish_reason":"stop"}],
 "usage":{"prompt_tokens":35,"completion_tokens":2,"total_tokens":37}}
```
Stream (SSE): чанки `chat.completion.chunk` с `delta.content`, финальный `usage`, затем `data: [DONE]`.
Tool‑calling в стриминге: один чанк с `delta.tool_calls` и `finish_reason: "tool_calls"`.

Пример tool‑calling:
```bash
curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer <TOKEN>" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3b-int4m","messages":[{"role":"user","content":"Weather in Paris?"}],
       "tools":[{"type":"function","function":{"name":"get_weather",
       "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
       "tool_choice":"auto","temperature":0}'
```

## Веб‑чат
Классический чат на `http://<host>:8787/` (`/ui`):
- слева — список чатов и «Новый чат» (история в localStorage), справа — диалог;
- **выбор модели** из `/v1/models` (сервер переключает модель при запросе; в памяти одна,
  ~1–2 с, KV сбрасывается);
- **прикрепление файлов** (кнопка-скрепка в строке ввода): PDF/DOCX/TXT/MD и текст —
  извлечение на сервере (`POST /api/extract`, `pypdf`/zip); загрузка ≤20 МБ; в контекст
  идёт бюджет `ctx×2` символов, лишнее обрезается; сканы PDF без текстового слоя → нужен OCR;
- стриминг, подсветка кода/`markdown`, тема **auto/light/dark**;
- **индикатор контекста** под полем ввода: `N / ctx` токенов; если история обрезается —
  пометка, при нехватке места под ответ — предупреждение;
- при заполнении контекста — **баннер**: «Новый чат с резюме» (текущий помечается `[полон]`,
  новый стартует с системного резюме через `/api/summarize`) или «Всё равно отправить»
  (сервер обрежет историю);
- **ключа на главной нет**. API‑ключ — в «Настройках»: генерация/копирование/отключение,
  хранится в `models/server.json` (0600, не в git). Ключ нужен **внешним** клиентам (CRM/curl).
В браузере ключ не нужен: same-origin (`Sec-Fetch-Site`/`Origin`) авторизуется автоматически.

## Настройки и ключи (API)
- `GET /api/settings` (same-origin) → `{"auth": bool, "api_key": "..."}`.
- `POST /api/extract?name=<file>` (same-origin) — извлечение текста из PDF/DOCX/TXT/MD
  (тело — байты файла, `application/octet-stream`); возвращает `{"name","text","chars"}`.
- `POST /api/tokenize` (same-origin), body `{"messages":[...]}` → `{"raw","effective","ctx","limit"}`
  (`raw` — полный размер, `effective` — сколько реально уйдёт после обрезки).
- `POST /api/summarize` (same-origin), body `{"messages":[...],"model":...}` → `{"summary","usage"}`
  (краткое резюме диалога для продолжения в новом чате).
- `POST /api/settings/key` (same-origin), body `{"action":"generate"}` → новый ключ и сохранение;
  `{"action":"set","key":"..."}` — задать свой (≥8 симв.); `{"action":"clear"}` — отключить ключ.
- Приоритет при старте: `--api-key`/`QC_API_KEY` (сохраняется в `models/server.json`) →
  сохранённый ключ → без ключа (открытый API).
- Ключ можно сгенерировать и в UI («Настройки»), и через API; после смены обновите `apiKey`
  в titan-crm.

## Пример (cURL)
```bash
TOKEN=...
curl http://<host>:8787/v1/models -H "Authorization: Bearer $TOKEN"
curl http://<host>:8787/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3b-int8","messages":[{"role":"user","content":"ping"}],"max_tokens":16}'
```

## Подключение из titan-crm
«Настройки → ИИ» → добавить модель:
- `provider = custom`
- `baseUrl = http://<host>:8787/v1`
- `apiKey = <TOKEN>` (непустой обязателен; иначе CRM уйдёт в mock)
- `model = qwen3b-int8`
- `timeoutMs = 300000`, `maxTokens = 384`, `temperature = 0.2`

**Важно:** если `baseUrl` не `127.0.0.1` (LAN/Tailscale IP), включите
`ai_internet_access = true` — иначе адаптер считает вызов «внешним» и отдаёт mock.

## Удалённый доступ
- **LAN**: `--host 0.0.0.0`, firewall разрешает только машину CRM; `baseUrl=http://<LAN-IP>:8787/v1`.
- **Tailscale** (рекомендуется для разных сетей): поднять на обеих машинах, `baseUrl=http://<tailscale-name>:8787/v1`.
- **SSH‑туннель** (без `--host`): на машине CRM `ssh -N -L 8787:127.0.0.1:8787 user@host`,
  `baseUrl=http://127.0.0.1:8787/v1` — это «локальный» адрес (работает и при `ai_internet_access=false`).

## Безопасность
- Не выставляйте `8787` в интернет без TLS‑прокси (Caddy/Nginx) и токена.
- Токен обязателен при `--host 0.0.0.0`.
- Веб‑чат на том же origin работает без ключа — значит доступ к странице ≈ доступ к API.
  Не публикуйте UI/порт в интернет без firewall/TLS; для LAN/Tailscale это приемлемо.
- Один GPU → запросы сериализуются мьютексом; для нескольких пользователей — очередь/таймауты.

## Ограничения
- Нет tool‑calling: чат/RAG работает по переданному контексту, CRM‑данные через инструменты не подтягиваются.
- Валидность JSON‑ответов (insights) не гарантирована — вызывающий код должен иметь fallback.
