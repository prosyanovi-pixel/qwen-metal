#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/bin" "$ROOT/build"
# MSL-ядра лежат отдельно; встраиваем их в C++-заголовок на этапе сборки.
{
  printf 'static const char* MSL = R"MSL(\n'
  cat "$ROOT/src/kernels.metal"
  printf ')MSL";\n'
} > "$ROOT/build/kernels_msl.h"
clang++ -std=c++17 -O2 -fobjc-arc -x objective-c++ \
  -I"$ROOT/build" "$ROOT/src/engine.mm" -framework Foundation -framework Metal \
  -o "$ROOT/bin/engine"
echo "built $ROOT/bin/engine"
