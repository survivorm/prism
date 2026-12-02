#!/usr/bin/env bash
# AT8_5d launcher: (нет арг) full | --smoke | --selftest | --reanalyze
# Запускать через ./run_one.sh at8_5d ./experiments/at8/AT8_5d.sh <arg>
# (flock + гейт памяти + OMP-треды).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python experiments/at8/AT8_5d.py "$@"
