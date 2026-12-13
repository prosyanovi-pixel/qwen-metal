# Интеграция с titan-crm

Движок qwen-coder отдаёт **OpenAI‑совместимый API**, поэтому titan-crm использует его как
обычного провайдера `custom`. Никаких правок кода CRM не требуется — только настройки модели.

## Топология
- **Mac (движок)**: `python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096 --host 0.0.0.0 --api-key <TOKEN>`
- **Linux (titan-crm)**: Postgres + backend + frontend.
- Связь: LAN / Tailscale / SSH‑туннель (см. `docs/DEPLOY.md`).

## Настройки в CRM («Настройки → ИИ»)
| Поле | Значение |
|---|---|
| provider | `custom` |
| baseUrl | `http://<mac>:8787/v1` |
| apiKey | `<TOKEN>` (обязателен непустой) |
| model | `qwen3b-int8` |
| timeoutMs | `300000` |
| maxTokens | `384` |
| temperature | `0.2` |

Кнопки «Проверить» (`/v1/chat/completions`, max_tokens=1) и «Загрузить модели» (`/v1/models`)
должны работать.

## Через SQL (тот же результат)
В схеме острова (`tenant_main`):
```sql
-- модель
INSERT INTO tenant_main.system_settings (setting_key, value, updated_at)
VALUES ('ai_models', '{"value":[{"id":"local-qwen","name":"Remote Qwen 3B",
  "provider":"custom","model":"qwen3b-int8","apiKey":"<TOKEN>",
  "baseUrl":"http://<mac>:8787/v1","isActive":true,
  "temperature":0.2,"maxTokens":384,"timeoutMs":300000}]}'::jsonb, now())
ON CONFLICT (setting_key) DO UPDATE SET value=EXCLUDED.value, updated_at=now();

-- разрешить вызовы на не-localhost адрес
INSERT INTO tenant_main.system_settings (setting_key, value, updated_at)
VALUES ('ai_internet_access', '{"value": true}'::jsonb, now())
ON CONFLICT (setting_key) DO UPDATE SET value=EXCLUDED.value, updated_at=now();
```

## RAG «По документам»
- Фрагменты кладутся в system‑промпт (tool‑calling для этого не нужен).
- Эмбеддинги — локальные (`Xenova/multilingual-e5-small`), настраиваются в RAG‑настройках острова.
- Индексация: `npm --prefix backend run rag:documents:enqueue` + `npm --prefix backend run rag:worker`.
- Важно: ctx движка должен покрывать фрагменты + историю (для 3B‑int8 — `--ctx 4096`).

## Частые проблемы
| Симптом | Причина / решение |
|---|---|
| «Загрузить модели» пусто | сервер слушает `127.0.0.1` → запустить `--host 0.0.0.0`; проверить firewall; проверить токен |
| «Проверить» падает 401 | не совпал `apiKey` в CRM и `--api-key`/`QC_API_KEY` на сервере |
| CRM отвечает mock‑ом | `ai_internet_access=false` при не‑localhost `baseUrl` → включить `true` |
| Пустой apiKey | CRM уходит в mock даже если сервер токен не требует — задайте любой непустой |
| Долгие ответы/таймаут | поднять `timeoutMs` (300000), уменьшить `maxTokens`, короче контекст |
| Ассистент не подтягивает данные CRM | у модели нет tool‑calling — работаем по переданному контексту |

## Безопасность
Токен обязателен при сетевом доступе; не выставляйте `8787` в интернет без TLS‑прокси.
Подробнее — `docs/OPENAI_SERVER.md` и `docs/DEPLOY.md`.
