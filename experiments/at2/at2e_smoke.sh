#!/usr/bin/env bash
# AT2e smoke-запуск (run_one.sh): AT2e_SMOKE=1 (регистр — как в AT2e.py)
# TZ r6.7 §6: OMP/MKL ≤ 8 (память); python3 = /opt/miniconda3 (trackio 0.45.1 +
# hf_hub 1.33 совместимы; .venv hf_hub 1.28 ломает import trackio — не использовать
# .venv для смока до починки).
export AT2e_SMOKE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export AT2E_R67_M1="${AT2E_R67_M1:-1}"  # r6.7: M1-усиление включено (TZ §6)
exec python3 /home/survivor/work/prism/experiments/at2/AT2e.py
