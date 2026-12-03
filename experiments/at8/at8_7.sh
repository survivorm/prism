#!/usr/bin/env bash
# at8_7 launcher (разведка «логика как аттрактор»): (нет арг) full | --smoke N --sample-k K
# Запускать через ./run_one.sh at8_7 ./experiments/at8/at8_7.sh <args>
# (flock + гейт памяти + OMP-треды + TRACKIO_DIR).
# 03.12 переименовано с at8_6: имя AT8_6 занято T8.4 = LoRA-лестницей (AUDIT R2 MAJOR-3).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python experiments/at8/at8_7_feas.py "$@"
