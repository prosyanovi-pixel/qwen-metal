# qwen-coder — локальный инференс Qwen2.5-Coder на Metal

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Metal-blue)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

Собственный Metal-движок (Objective-C++/C++) для генерации кода на локальной машине,
плюс CLI `qc` поверх него. Без облака, без PyTorch в рантайме (только токенизатор).

## Железо и рамки
- iMac 2020, `AMD Radeon Pro 5300`, 4 ГБ VRAM, Metal 3.
- Лимит одного буфера (`maxBufferLength`) ≈ **3.209 ГБ**; рабочий набор ≈ **4.278 ГБ**.
- Отсюда потолок: помещаются модели до ~3B (int8/int4). 7B+ не влезают.

## Структура
```
qwen-coder/
├── src/engine.mm        движок: MSL-ядра + host
├── bin/engine           собранный бинарник
├── tools/               qc (CLI), токенизация, экспорт, REPL, эталон
├── models/
│   ├── hf/              HF-кэш (safetensors + tokenizer)
│   ├── config_1.5b.json / config_3b.json    размерности моделей
│   ├── registry.json    реестр моделей для qc
│   ├── manifest*.json   манифесты (fp16 / int8 / int4)
│   └── model_*.bin      веса
├── tests/
│   ├── verify_model.py  генерация → tsc --strict → поведенческий тест
│   ├── results/         объективные вердикты по моделям
│   └── ab_results/      ранние A/B-прогоны
├── qc                   лаунчер CLI
└── build.sh
```

## Куда качаются модели
Всё в **`models/hf`** (`HF_HOME` задаётся в `tools/paths.py`). В `~/.cache` ничего.
Производные `.bin` — в `models/`.

## Сборка
```bash
./build.sh
```

## CLI `qc`
```bash
./qc                                                   # интерактив (модель по умолчанию)
./qc -m qwen1.5b-int4 "напиши reverseString"           # одноразово
./qc -m qwen3b-int8 --file src/a.ts "что делает файл?"
```
Интерактив: `/model [id]`, `/add <path>`, `/files`, `/context`, `/reset`, `/compact`, `/help`, `/quit`.
Модель: `-m`, `$QC_MODEL` или `default` из реестра.
```bash
ln -sf "$PWD/qc" /usr/local/bin/qc   # глобально
```

## Экспорт весов (при смене модели/квантизации)
```bash
python3 tools/export_model.py   # 1.5B fp16 -> model_fp16.bin + manifest.json
python3 tools/export_int8.py    # int8 (по умолчанию 1.5B)
python3 tools/export_int4.py    # int4 (по умолчанию 1.5B)
# произвольная модель:
python3 tools/export_int8.py --model-id Qwen/Qwen2.5-Coder-3B-Instruct --tag int8_3b
python3 tools/export_int4.py --model-id Qwen/Qwen2.5-Coder-3B-Instruct --tag int4_3b
```

## Бенчмарки (Radeon Pro 5300, контекст ~110 токенов)
| модель | размер | prefill tok/s | gen tok/s | полезность |
|---|---|---|---|---|
| qwen1.5b-int8 | 1.5 ГБ | ~123 | **~72** | ✅ useful |
| qwen1.5b-int4 | 0.87 ГБ | ~119 | **~69** | ✅ useful |
| qwen3b-int8 | 3.09 ГБ | ~59 | **~35** | ✅ useful |
| qwen3b-int4 | 1.74 ГБ | ~57 | **~40** | ❌ не проходит |

Короткий контекст (0.5–2 tok): 1.5B-int8 ≈ 77–82 tok/s, 3B-int4 ≈ 78 tok/s.

## Объективная проверка «полезности»
Метод (`tests/verify_model.py`): генерация класса BST → извлечение кода →
`npx tsc --noEmit --strict` → поведенческий тест на node
(`insert/search/delete/inOrderTraversal/height`, inorder `[2,3,4,5,6,7,8]`, delete(4) → `[2,3,5,6,7,8]`, height=3).
`useful = компилируется (tsc OK) И проходит поведенческий тест`.
```bash
python3 tests/verify_model.py --model qwen3b-int8 --attempts 2 --temp 0.4
```
Результаты (подробно — `tests/results/`):
- `qwen1.5b-int8`, `qwen1.5b-int4` — **useful** (полный код, компилируется, тест PASS).
- `qwen3b-int8` — **useful** (оба прогона PASS, ~35 tok/s).
- `qwen3b-int4` — **не полезен**: стабильно обрывает `inOrderTraversal` (G=64 слишком грубо для 3B).

## Выводы
- Для повседневных мелких/средних задач: **qwen1.5b-int4** (быстро, 0.87 ГБ) или **qwen3b-int8** (качественнее, 3.09 ГБ, ~35 tok/s).
- **3B-int4** использовать с осторожностью: быстрый, но на сложных задачах обрывается (проблема квантизации, не движка).
- 7B+ на этом железе невозможны (лимит буфера). Дальнейший рост качества — только смена GPU или CPU-оффлоад (медленно).

## Веса моделей
Веса (`models/*.bin`) и HF-кэш (`models/hf/`) **в репозиторий не входят** — это гигабайты.
Сгенерировать из исходных safetensors: `tools/export_model.py`, `tools/export_int8.py`,
`tools/export_int4.py` (см. выше). Сами модели Qwen2.5-Coder распространяются под **Apache-2.0**.

## Лицензия
Код проекта — **MIT** (см. `LICENSE`).
Модели и веса — под лицензией их авторов (Qwen2.5-Coder, Apache-2.0).

## Удалённый доступ (движок на одной машине, CRM на другой)
Сервер по умолчанию слушает `127.0.0.1`. Для доступа по сети:
```bash
python3 tools/openai_server.py --model qwen3b-int8 --ctx 4096 \
  --host 0.0.0.0 --api-key <TOKEN>
```
В titan-crm («Настройки → ИИ») добавить модель:
- `provider = custom`
- `baseUrl = http://<host>:8787/v1`
- `apiKey = <TOKEN>`
- `model = qwen3b-int8`

Важно:
- при `baseUrl` не `127.0.0.1` включите `ai_internet_access = true`, иначе CRM уйдёт в mock;
- не выставляйте порт в интернет: используйте LAN/Tailscale или SSH‑туннель;
- альтернатива без `--host`: `ssh -N -L 8787:127.0.0.1:8787 user@host`,
  тогда `baseUrl = http://127.0.0.1:8787/v1` (и это считается локальным).

## Ограничения реализации
- Архитектура движка: Qwen2.5 (SiLU MLP, GQA, RMSNorm, RoPE, bias у qkv). `head_dim` обязан быть 128.
- int4 — групповая симметричная квантизация G=64 (embed/lm_head/_proj).
- Модели грузятся в один `MTLBuffer` (ограничение 3.209 ГБ).
