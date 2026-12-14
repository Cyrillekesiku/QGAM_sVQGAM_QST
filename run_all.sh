#!/usr/bin/env bash
# Full pipeline of the study (about 16 hours on two CPU cores). Equivalent to: python pipeline.py run all --jobs 2
set -euo pipefail
cd "$(dirname "$0")"
python pipeline.py run all --jobs "${JOBS:-2}"
