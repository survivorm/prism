#!/usr/bin/env bash
# at8_6 launcher (разведка «логика как аттрактор»): (нет арг) full | --smoke N --sample-k K
# Запускать через ./run_one.sh at8_6 ./experiments/at8/at8_6.sh <args>
# (flock + гейт памяти + OMP-треды + TRACKIO_DIR).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python experiments/at8/at8_6_feas.py "$@"
