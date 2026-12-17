#!/usr/bin/env bash
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
for python in "$root/.venv/bin/python" "$root/../mjlab/.venv/bin/python" python3; do
    if command -v "$python" >/dev/null; then
        exec "$python" "$root/script/play.py" "$@"
    fi
done
