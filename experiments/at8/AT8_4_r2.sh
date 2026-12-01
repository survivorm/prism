#!/usr/bin/env bash
# AT8_4 r2 launcher (disk-only реанализ): --calib -> --reanalyze (по умолчанию оба)
# Запускать через ./run_one.sh at8_4r2 ./experiments/at8/AT8_4_r2.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
LOG=logs/AT8/AT8_4_r2_reanalyze.log
mkdir -p "$(dirname "$LOG")"
if [ "$#" -gt 0 ]; then
  exec .venv/bin/python -u experiments/at8/AT8_4_r2_reanalyze.py "$1"
fi
# R8: лог обнуляется ОДИН раз здесь, чтобы строки калибровки остались в общем логе
: > "$LOG"
# R9: имя run = ревизия + итерация прогона (trackio: повтор init с тем же именем — дубль)
export AT8_4_R2_RUN_TAG="${AT8_4_R2_RUN_TAG:-r2c}"
.venv/bin/python -u experiments/at8/AT8_4_r2_reanalyze.py --calib
exec .venv/bin/python -u experiments/at8/AT8_4_r2_reanalyze.py --reanalyze
