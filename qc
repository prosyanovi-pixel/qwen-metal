#!/usr/bin/env bash
# Лаунчер qc: запускает tools/qc.py из корня проекта.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$DIR/tools/qc.py" "$@"
