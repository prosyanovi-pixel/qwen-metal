#!/usr/bin/env bash
# qwen-coder installer: зависимости, сборка движка, (опционально) модель.
#
#   ./install.sh                         # venv + deps + сборка + линк qc
#   ./install.sh --with-model Qwen/Qwen2.5-Coder-1.5B-Instruct --quant int4
#   ./install.sh --with-model Qwen/Qwen2.5-Coder-3B-Instruct  --quant int8 \
#                --cfg config_3b.json --entry qwen3b-int8
#
# Веса в git не входят — скрипт скачивает их из HF и экспортирует в models/.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="none"
QUANT="int4"
ENTRY=""
CFG=""
SKIP_DEPS=0
SKIP_BUILD=0
LINK_QC=1

usage() {
  cat <<'EOF'
Использование: ./install.sh [опции]

  --with-model <hf-id>   скачать и экспортировать модель (напр. Qwen/Qwen2.5-Coder-1.5B-Instruct)
  --quant <int4|int8>    квантизация для --with-model (по умолчанию int4)
  --entry <id>           id модели в registry.json (по умолчанию из имени + квант)
  --cfg <file>           config-файл (напр. config_3b.json) для реестра
  --skip-deps            не создавать venv и не ставить зависимости
  --skip-build           не собирать движок
  --no-link              не создавать симлинк qc в /usr/local/bin
  -h, --help             эта справка
EOF
}

fail() { echo "Ошибка: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --with-model) MODEL="${2:?}"; shift 2;;
    --quant) QUANT="${2:?}"; shift 2;;
    --entry) ENTRY="${2:?}"; shift 2;;
    --cfg) CFG="${2:?}"; shift 2;;
    --skip-deps) SKIP_DEPS=1; shift;;
    --skip-build) SKIP_BUILD=1; shift;;
    --no-link) LINK_QC=0; shift;;
    -h|--help) usage; exit 0;;
    *) fail "неизвестный аргумент: $1 (см. --help)";;
  esac
done

command -v python3 >/dev/null 2>&1 || fail "python3 не найден"
command -v clang++ >/dev/null 2>&1 || command -v xcrun >/dev/null 2>&1 || \
  fail "нужен clang++ (Xcode Command Line Tools)"

# 1) Python-зависимости
if [ "$SKIP_DEPS" = 0 ]; then
  echo "==> Python venv + зависимости"
  if [ ! -d .venv ]; then python3 -m venv .venv; fi
  # shellcheck disable=SC1091
  . .venv/bin/activate
  python -m pip install --upgrade pip >/dev/null
  pip install -r requirements.txt
fi

# 2) Сборка движка
if [ "$SKIP_BUILD" = 0 ]; then
  echo "==> Сборка движка"
  ./build.sh
fi

# 3) Опционально: модель + экспорт + реестр
if [ "$MODEL" != "none" ]; then
  echo "==> Модель: $MODEL ($QUANT)"
  case "$QUANT" in
    int4) SCRIPT="tools/export_int4.py";;
    int8) SCRIPT="tools/export_int8.py";;
    *) fail "--quant должен быть int4 или int8";;
  esac
  if [ -z "$ENTRY" ]; then
    BASE="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-')"
    BASE="${BASE%-}"
    ENTRY="${BASE}-${QUANT}"
  fi
  python "$SCRIPT" --model-id "$MODEL" --tag "$ENTRY"
  python3 - "$ENTRY" "manifest_${ENTRY}.json" "model_${ENTRY}.bin" "${CFG:-}" <<'PY'
import json, os, sys
entry, man, binf, cfg = sys.argv[1:5]
p = os.path.join('models', 'registry.json')
d = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {"default": entry, "models": {}}
d.setdefault('models', {})
item = {"label": entry, "manifest": man, "bin": binf}
if cfg:
    item["config"] = cfg
d['models'][entry] = item
d.setdefault('default', entry)
json.dump(d, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print(f"реестр: добавлено '{entry}' -> {man} / {binf}" + (f" (cfg={cfg})" if cfg else ""))
PY
fi

# 4) Симлинк qc
if [ "$LINK_QC" = 1 ]; then
  if [ -w /usr/local/bin ]; then
    ln -sf "$PWD/qc" /usr/local/bin/qc && echo "==> qc -> /usr/local/bin/qc"
  else
    echo "==> Добавьте в PATH: export PATH=\"$PWD:\$PATH\""
  fi
fi

echo
echo "Готово."
if [ "$MODEL" != "none" ]; then
  echo "  CLI:     ./qc -m ${ENTRY} \"напиши функцию\""
  echo "  Сервер:  python3 tools/openai_server.py --model ${ENTRY} --ctx 4096"
else
  echo "  Веса не скачивались. Пример:"
  echo "  ./install.sh --with-model Qwen/Qwen2.5-Coder-1.5B-Instruct --quant int4"
fi
