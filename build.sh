#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/bin"
clang++ -std=c++17 -O2 -fobjc-arc -x objective-c++ \
  "$ROOT/src/engine.mm" -framework Foundation -framework Metal \
  -o "$ROOT/bin/engine"
echo "built $ROOT/bin/engine"
