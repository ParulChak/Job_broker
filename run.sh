#!/usr/bin/env bash
# Start the broker API + UI on http://localhost:8077
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
./.venv/bin/pip install -q -r requirements.txt
exec ./.venv/bin/python -m uvicorn broker.api:app --port "${PORT:-8077}"
