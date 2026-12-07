#!/usr/bin/env bash
# CPU-профиль r5-ядра: сколько стоит 1 док analyze на CPU (для оценки 512 доков).
# Изоляция: SB5_OUT/SB5_CKPT в /tmp (боевые results/E16s и GPU-resume не трогаются).
set -uo pipefail
mkdir -p /tmp/sb5_cpuprof
export SB5_OUT=/tmp/sb5_cpuprof SB5_CKPT=/tmp/sb5_cpuprof
export SB5_SESSION=cpuprof
python3 experiments/e16/e16s_sb5.py --analyze --n-docs 4
