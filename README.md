# qwen-coder — локальный инференс Qwen2.5-Coder на Metal

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Metal-blue)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
[![CI](https://github.com/prosyanovi-pixel/qwen-metal/actions/workflows/ci.yml/badge.svg)](https://github.com/prosyanovi-pixel/qwen-metal/actions/workflows/ci.yml)

Собственный Metal‑движок (Objective‑C++/C++) для генерации кода на локальной машине,
CLI `qc` и OpenAI‑совместимый HTTP‑сервер. Без облака и без PyTorch в рантайме
(только токенизатор для подготовки промпта).

- Движок: `src/engine.mm` (host) + `src/kernels.metal` (MSL‑ядра), fp16 / int8 / int4.
- CLI: `tools/qc.py` (реестр моделей, файлы в контекст, KV‑кэш).
- Сервер: `tools/openai_server.py` (`/v1/models`, `/v1/chat/completions`, SSE),
  общая логика — `tools/server_backend.py`, UI — `tools/webui.html`.
- Проверка качества: `tests/verify_model.py` (генерация → `tsc --strict` → поведение).

## Зачем этот проект
Локальный помощник по коду на Mac/Metal — без облака, с полным контролем над весами и квантованием.

**Что решает:**
- **Приватность и офлайн**: промпты, файлы и данные CRM не покидают машину.
- **Железо с малой памятью**: int4/int8 позволяют запускать 1.5B–3B на 4 ГБ VRAM с приемлемой скоростью.
- **Интеграция без правок**: OpenAI‑совместимый API → `titan-crm` (чат, RAG «По документам», инсайты).
- **Длинный контекст**: split‑K attention ускоряет ответы по документам (RAG).
- **Воспроизводимость и контроль**: свой экспорт весов, манифесты, бенчмарки, тесты полезности.
- **Обучение и эксперименты**: MSL/Metal, квантизация, тайлинг gemm.

**Чего не решает:**
- Не замена облачным моделям по качеству; 7B+ и MoE не влезают; нет tool‑calling.

**Кому:** разработчикам/командам на macOS, которым нужен приватный офлайн‑ассистент и/или on‑prem RAG в CRM.

## Возможности
- Квантизация: **fp16**, **int8** (per‑row), **int4** (групповая, G=64).
- Батчевый prefill (до `MAXP=512` токенов за проход, с чанкингом).
- **Split‑K attention** — параллелизм по KV для длинного контекста.
- **KV‑кэш int8** (`--kv-int8`) — вдвое меньше памяти под KV, помогает на 8K–16K.
- **Выгрузка модели из VRAM**: `POST /api/unload`, обратно — `POST /api/load`;
  авто‑выгрузка после простоя — `--idle-unload N`.
- **Prefix caching** — повторный prefill только для нового хвоста сообщения.
- **gemm 4×4** (32×32 тайл) — ускорение prefill для int8/int4; int4‑группа настраивается (`group`).
- CLI `qc`: выбор модели, `/add` файлов, интерактив и one‑shot.
- OpenAI‑совместимый сервер: локально и по сети, Bearer‑авторизация, стриминг.
- **Structured output**: `response_format` (`json_object`/`json_schema`) с constrained decoding.
- **Tool‑calling**: `tools`/`tool_choice` → `tool_calls` в формате OpenAI.
- **Qwen3** (4B): `q_norm`/`k_norm`, отсутствие bias у QKV, `head_dim != hidden/heads`.
- Совместим с `titan-crm` (provider `custom`, RAG «По документам»).

## Установка
```bash
./install.sh                         # venv + зависимости + сборка + симлинк qc
./install.sh --with-model Qwen/Qwen2.5-Coder-1.5B-Instruct --quant int4
./install.sh --with-model Qwen/Qwen2.5-Coder-3B-Instruct --quant int8 \
  --cfg config_3b.json --entry qwen3b-int8
```
`install.sh` создаёт `.venv`, ставит `requirements.txt`, собирает `bin/engine`,
(опционально) скачивает модель из HF, экспортирует в `models/` и добавляет запись в
`models/registry.json`. Веса в git не входят — они генерируются из HF safetensors.

## Makefile
```bash
make help
make install                 # install.sh (venv+deps+build+ссыллка qc)
make build                   # только сборка bin/engine
make serve MODEL=qwen3b-int8 CTX=4096 HOST=0.0.0.0 API_KEY=<token>
make qc MODEL=qwen1.5b-int4 ARGS='"напиши reverseString"'
make export MODEL_ID=Qwen/Qwen2.5-Coder-3B-Instruct QUANT=int8 CFG=config_3b.json TAG=int8_3b
make test                    # sanity движка (ARGMAX 358)
```

## Быстрый старт
```bash
./build.sh                                   # собрать bin/engine (clang++, Metal)
python3 tools/repl.py                        # REPL (int8 по умолчанию)
./qc -m qwen1.5b-int4 "напиши reverseString" # CLI, one-shot
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096   # HTTP :8787
```
Требования: macOS + Xcode CLT, Python 3.9+, `requirements.txt`.
Модели скачиваются в `models/hf` (`HF_HOME` задаётся в `tools/paths.py`), веса‑`.bin` — в `models/`.

## Структура
```
qwen-coder/
├── src/engine.mm        host: загрузка весов, forward, REPL
├── src/kernels.metal    Metal-ядра (встраиваются в build/kernels_msl.h)
├── bin/engine           собранный бинарник (не в git)
├── tools/               qc, server_backend, openai_server, webui, экспорт, REPL, JSON-constrain
├── models/              registry.json, config_*.json, manifest*.json (веса .bin — не в git)
├── tests/               verify_model.py, results/
├── docs/                ARCHITECTURE.md, OPENAI_SERVER.md, BENCHMARKS.md, DEPLOY.md, TITAN_CRM.md
├── examples/            launchd plist, Caddyfile
├── .github/workflows/   CI (build + syntax checks)
├── qc                   лаунчер CLI
├── build.sh             сборка движка
├── install.sh           установка (venv, deps, build, модель)
├── Makefile             make install/build/serve/export/test
└── requirements.txt
```

## Модели и квантизация
Реестр — `models/registry.json`. Экспорт из HF safetensors:
```bash
python3 tools/export_model.py   # 1.5B fp16 -> model_fp16.bin + manifest.json
python3 tools/export_int8.py    # int8 (по умолчанию 1.5B)
python3 tools/export_int4.py    # int4 (G=64; --group 32 для 3B/4B)
# произвольная модель:
python3 tools/export_int8.py --model-id Qwen/Qwen2.5-Coder-3B-Instruct --tag int8_3b
python3 tools/export_int4.py --model-id Qwen/Qwen2.5-Coder-3B-Instruct --tag int4_3b
```
| Модель | Размер | Заметка |
|---|---|---|
| qwen1.5b-int4 | 0.87 ГБ | быстрый локальный вариант |
| qwen1.5b-int8 / fp16 | 1.5 / 2.9 ГБ | точнее, медленнее |
| qwen3b-int8 | 3.09 ГБ | лучшее качество, влезает впритык |
| qwen3b-int4m | 2.41 ГБ | int4(G=32)+int8 mixed; quality ≈ int8, быстрее |
| qwen3b-int4 | 1.74 ГБ | быстрый, но качество int4 у 3B слабое |
| qwen3-4b-int4 | 2.51 ГБ | Qwen3‑4B, int4(G=32); сильнее 3B |

Поддержка архитектуры: **Qwen2.5** (SiLU MLP, GQA, RMSNorm, RoPE, bias у qkv),
`head_dim` обязан быть **128**. 7B+ не влезают (лимиты памяти ниже).

## Движок и оптимизации
- Генерация memory‑bound: `tok/s ≈ полоса / размер весов`; для длинного контекста важен attention.
- **Split‑K attention** (флаг `--splits N`, по умолчанию 16): gen на ctx≈1500 —
  3B‑int8 `4.8 → 33.6 tok/s` (~7×), 1.5B‑int4 `32.9 → 65.0` (~2×).
- **gemm4** (4×4 микротайл, по умолчанию; откат `--gemm2`): prefill 1500 tok —
  3B‑int8 `66.7 → 105.9 tok/s`, 1.5B‑int4 `136 → 210 tok/s` (~1.6×).
- Флаги движка: `--ctx`, `--man`, `--bin`, `--cfg`, `--repl`, `--batchprefill`,
  `--gen`, `--temp`, `--topk`, `--topp`, `--splits`, `--gemm2`, `--kv-int8`.
- Speculative decoding (`--spec`, `--draft`, `--spec-k`) реализован и корректен, но на
  текущих ядрах **медленнее** обычной генерации из-за стоимости батч‑prefill — по умолчанию выключен.
- Подробности — `docs/ARCHITECTURE.md`.

## OpenAI‑совместимый сервер
```bash
# локально (только 127.0.0.1, без авторизации)
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096
# по сети с токеном
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096 \
  --host 0.0.0.0 --api-key <TOKEN>
# авто-выгрузка после 10 минут без запросов (освобождает VRAM)
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096 --idle-unload 600
```
В `titan-crm` («Настройки → ИИ»): `provider=custom`,
`baseUrl=http://<host>:8787/v1`, `apiKey=<TOKEN>`, `model=qwen3b-int8`.
Встроенный **веб‑чат** в духе Ollama: слева список чатов, выбор модели, тема
(auto/light/dark), прикрепление файлов, стриминг и подсветка кода. История — в localStorage.
Ключа на главной нет: он генерируется в «Настройках» для CRM; в браузере не нужен (same-origin).
Файлы (иконка в строке ввода): **PDF/DOCX/TXT/MD** и текст — извлечение на сервере
(`pypdf`/zip), загрузка ≤20 МБ; в контекст попадает `ctx×2` символов, лишнее обрезается.
Сканы PDF без текстового слоя требуют OCR. Под полем ввода — **индикатор контекста**
(`N / ctx` токенов с предупреждением об обрезке). При заполнении контекста появляется
баннер: **«Новый чат с резюме»** (чат помечается `[полон]`, новый начинается с summary)
или «Всё равно отправить».
Если `baseUrl` не `127.0.0.1` — включите `ai_internet_access=true`.
Подробно (LAN/Tailscale/SSH, безопасность, cURL‑примеры) — `docs/OPENAI_SERVER.md`.
**Structured output / tools**: `response_format` (`json_object`, `json_schema`) ограничивает
генерацию валидным JSON на уровне выбора токенов; `tools`/`tool_choice` возвращают
`tool_calls` в формате OpenAI (в стриминге — одним чанком). Интеграция с titan-crm —
`docs/TITAN_CRM.md`; готовые примеры — `examples/`.

## CLI `qc`
```bash
./qc                                                   # интерактив
./qc -m qwen1.5b-int4 "напиши reverseString"           # one-shot
./qc -m qwen3b-int8 --file src/a.ts "что делает файл?"
```
Интерактив: `/model [id]`, `/add <path>`, `/files`, `/context`, `/reset`, `/compact`, `/help`, `/quit`.
Флаги: `--kv-int8` (int8 KV‑кэш), `--spec --draft qwen1.5b-int4` (experimental).
`/model` без аргументов — **меню выбора по номеру**; `./qc --select` — меню при старте.
Модель: `-m`, `$QC_MODEL` или `default` из реестра.

## Проверка «полезности»
```bash
python3 tests/verify_model.py --model qwen3b-int8 --attempts 2 --temp 0.4
```
Метод: генерация BST → `npx tsc --noEmit --strict` → поведенческий тест (node).
`useful = tsc OK И тест PASS`. Результаты — `tests/results/`.
Вывод: `qwen1.5b-int8/int4` и `qwen3b-int8` — useful; `qwen3b-int4` — нет (обрыв на сложном коде).

## Тесты
```bash
make test-unit              # быстрые unit-тесты (JSON-constrain, tools, extract)
make test-integration       # движок + HTTP-сервер (нужна qwen1.5b-int8)
make test                   # engine sanity + unit + integration
```
Интеграционные тесты автоматически пропускаются, если нет `bin/engine` или модели.

## Бенчмарки
Кратко (Radeon Pro 5300, 4 ГБ): gen ctx≈110 — 1.5B‑int4 ≈ 70 tok/s, 3B‑int8 ≈ 35;
на ctx≈1500 — 1.5B‑int4 ≈ 65, 3B‑int8 ≈ 33.6. Полные таблицы и методика — `docs/BENCHMARKS.md`.

## Ограничения
- Архитектура движка заточена под Qwen2.5; `head_dim=128`.
- Модели грузятся в **один `MTLBuffer`**; на Intel‑Mac лимит ≈3.2 ГБ, рабочий набор ≈4.28 ГБ.
- 7B+ невозможны; MoE (Qwen4‑35B‑A3B) не влезает.
- Сервер сериализует запросы (один GPU) — для 1–3 пользователей норм.

## Веса и лицензия
Веса (`models/*.bin`) и HF‑кэш (`models/hf/`) в репозиторий не входят — генерируются
экспортёрами. Модели Qwen2.5‑Coder — под **Apache‑2.0**. Код проекта — **MIT** (см. `LICENSE`).
