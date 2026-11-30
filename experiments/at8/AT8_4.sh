#!/usr/bin/env bash
# AT8_4 launcher: (нет арг) full | --smoke | --calib | --reanalysis
# Запускать через ./run_one.sh at8_4 ./experiments/at8/AT8_4.sh <arg>
# (flock + гейт памяти + OMP-треды).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python experiments/at8/AT8_4.py "$@"
