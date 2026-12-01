#!/usr/bin/env python3
"""Локальный прогон стадии S11 (lib + стадия, как Kaggle-ячейка; TZ §9.5 — только через run_one.sh).

Env-варианты (перед вызовом):
  S11_STAGE_NAME=s11|s11r2c   — имя стадии/артефакта (r2c-запуски: s11r2c)
  S11_R2C_MODE=8|full         — пул доков r2c (8 = TEXTS-реплика; full = R2C_DOCS[:n_model])
  S11_R2C_NMODEL=...          — n_model по моделям (дефолт 18/40/40 из пилота)
  PHI_BUDGET_S11=...          — бюджет стадии, с (локальный полный: 7200)
  PRISM_STAGE_MODELS=...      — подмена моделей (смоук: gpt2-124M=gpt2)
Артефакт: $PRISM_KAGGLE_ROOT/results/theory_phi/<stage>.json (по умолчанию /tmp/phi_s11_local).
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_local")
os.environ.setdefault("S11_STAGE_NAME", "s11")
os.environ.setdefault("S11_R2C_MODE", "8")

LIB = os.path.join(HERE, "phi_lib.py")
STAGE = os.path.join(HERE, "phi_s11_importance.py")

src = (open(LIB).read() + "\n\n# ---------------- стадия ----------------\n" + open(STAGE).read())
cell = "/tmp/phi_s11_cell.py"
open(cell, "w").write(src)
# провенанс: sha256 содержимого ячейки (внешнее ревью 30.11: "local" — декоративный)
sha16 = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
os.environ.setdefault("PHI_STAGE_SHA", os.environ.get("PHI_STAGE_SHA", sha16))
print(f"ячейка собрана: {cell} ({len(src.splitlines())} строк), "
      f"stage={os.environ.get('S11_STAGE_NAME')}, r2c_mode={os.environ.get('S11_R2C_MODE')}, "
      f"sha16={sha16}", flush=True)
sys.argv = [cell]
exec(compile(src, cell, "exec"), {"__name__": "__main__", "__file__": cell})
