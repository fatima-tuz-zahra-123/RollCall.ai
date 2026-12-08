#!/usr/bin/env bash
# Full-pipeline benchmark ON THE JETSON: runs integration/rollcall.py on a recorded clip while
# tegrastats logs CPU / GPU / RAM / temperature every second. Fills the OEL section 7 tables.
#
#   source ~/venvs/rollcall/bin/activate
#   sudo nvpmodel -q                      # write the power mode down
#   bash embedded_sg6/bench_rollcall.sh --source ~/cr29.mp4 --start 2100 --duration 180 \
#        --weights module_sg1/weights/yolov12n-face.engine
#
# Output: runs/jetson_bench/{summary.json, attendance.csv, tegrastats.log, tegrastats_summary.json}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT="${OUT:-runs/jetson_bench}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"   # tegrastats --start runs from /, so it needs an absolute log path
rm -f "$OUT/tegrastats.log"
tegrastats --interval 1000 --logfile "$OUT/tegrastats.log" --start
trap 'tegrastats --stop >/dev/null 2>&1 || true' EXIT
nvpmodel -q 2>/dev/null | tee "$OUT/power_mode.txt" || true
python integration/rollcall.py --out "$OUT" "$@"
tegrastats --stop || true
python embedded_sg6/tegrastats_summary.py "$OUT/tegrastats.log" | tee "$OUT/tegrastats_summary.json"
