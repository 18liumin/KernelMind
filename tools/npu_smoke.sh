#!/usr/bin/env bash
# Run from a Linux host after loading CANN. No model or network required.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
out=$(mktemp -d "$PWD/runs/npu-smoke-XXXXXXXX")
echo "Evidence: $out"
kernelmind doctor --backend ascend | tee "$out/doctor.json"
kernelmind generate add --backend ascend --replay tasks/add/baseline.json --output "$out" | tee "$out/add.log"
kernelmind check --backend ascend | tee "$out/examples.log"
kernelmind run reducesum --backend ascend --jobs 1 --budget 4 --repeats 10 --output "$out" | tee "$out/search.log"
dir=$(head -1 "$out/search.log")
python3 - "$dir" <<'PY'
import json,sys
from pathlib import Path
rows=json.loads((Path(sys.argv[1])/'state.json').read_text())['rows']
if rows[0]['stage']!='passed' or not any(r['stage']=='passed' and r['schedule']['blocks']>1 for r in rows):
    sys.exit('Need both a passing baseline and a passing multi-block schedule')
PY
kernelmind run reducesum --backend ascend --replay "$dir/best.json" --seed 123 --output "$out" | tee "$out/replay.log"
python3 tools/npu_evidence.py "$dir" "$(head -1 "$out/replay.log")" > "$out/timing.json"
echo "Smoke passed. Archive $out and the examples directory listed in examples.log."
