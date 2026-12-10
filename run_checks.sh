#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

python3 -m compileall -q vector_residency_validator tests validate.py run_acceptance.py
python3 -m unittest discover -s tests -v
python3 -m vector_residency_validator benchmark --profile standard --output artifacts/benchmark-standard.json >/dev/null
python3 validate.py acceptance
