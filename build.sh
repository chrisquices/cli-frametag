#!/bin/bash
set -eu
cd "$(dirname "$0")"
venv="$HOME/Library/Caches/cli-frametag/venv"
if [ ! -x "$venv/bin/python" ]; then
    python3.12 -m venv "$venv"
fi
"$venv/bin/python" -m pip install --disable-pip-version-check -r src/tools/requirements.txt
"$venv/bin/python" -B src/tools/fetch_fp16.py
exec "$venv/bin/python" -B src/tools/build.py
