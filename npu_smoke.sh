#!/usr/bin/env bash
# Run from a Linux host after loading CANN. No model or network required.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
out=$(mktemp -d "$PWD/runs/npu-smoke-XXXXXXXX")
echo "Evidence: $out"
python3 doctor.py --backend ascend | tee "$out/doctor.json"
python3 km.py add --backend ascend --replay examples/add.json --output "$out" | tee "$out/add.log"
python3 check_examples.py --backend ascend | tee "$out/examples.log"
python3 search.py reducesum --backend ascend --jobs 1 --budget 4 --repeats 10 --output "$out" | tee "$out/search.log"
dir=$(head -1 "$out/search.log")
python3 - "$dir" <<'PY'
import json,sys
from pathlib import Path
rows=json.loads((Path(sys.argv[1])/'state.json').read_text())['rows']
if rows[0]['stage']!='passed' or not any(r['stage']=='passed' and r['schedule']['blocks']>1 for r in rows):
    sys.exit('Need both a passing baseline and a passing multi-block schedule')
PY
python3 search.py reducesum --backend ascend --replay "$dir/best.json" --seed 123 --output "$out" | tee "$out/replay.log"
echo "Smoke passed. Archive $out and the examples directory listed in examples.log."
