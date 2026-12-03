"""E2E-тест --resume машины E16S SB2c: исполняем реальный main() с заглушкой ТОЛЬКО на run_point.

Зачем: обрыв ядра Kaggle не должен стоить всей части — артефакт пишется после каждой точки.
Проверяем сквозь настоящий main() (загрузка стора, preflight, чекпойнт, подхват, пропуск),
а не пересказ кода глазами (AGENTS.md п.2).

stage1 — «ядро умерло» после первой точки (заглушка бросает RuntimeError на N=32)
stage2 — «перезапуск с --resume»: N=16 обязан быть ПРОПУЩЕН и остаться в артефакте
check  — сверка: points {16,32}, resume.points_skipped==[16], отклонение resumed_run, sha провенанса

Запуск:  python3 experiments/e16/e16s_sb2c_resume_e2e.py stage1
         python3 experiments/e16/e16s_sb2c_resume_e2e.py stage2
         python3 experiments/e16/e16s_sb2c_resume_e2e.py check
Числа синтетические (mk_point): цель — управляющий поток; арифметика проверяется --self-check.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "e16"))

OUT = Path(os.environ.get("E2E_RESUME_OUT", "/tmp/e2e_resume.json"))
LOG2 = Path(os.environ.get("E2E_RESUME_LOG2", "/tmp/e2e_resume_stage2.log"))
BASE = {"EF": 0.17733875, "Q": 0.0, "ro_only": 0.886, "P": -45.8, "null": -12.14,
        "null_id": -12.10, "uni": -0.02, "zero_dense": -1.9019266360807228, "id_diag": 0.4,
        "zero_diag": 0.35, "id_dense": 0.30, "id_block": 0.65}
EFF = {"anchor_effect": (0.20, 0.02), "structure_effect": (0.35, 0.03)}


def run_stage(stage: str) -> int:
    import e16s_sb2c_relation as mod
    calls: list[int] = []

    def stub(N, store, E_F, E_Q, V_vocab, tr=None, group=None):
        calls.append(N)
        print(f"[stub] run_point(N={N}) вызван", flush=True)
        if stage == "stage1" and N == 32:
            raise RuntimeError("эмуляция обрыва ядра на N=32")
        pt = mod.mk_point(N, BASE, EFF, None)
        pt["t_s"] = 0.1
        return pt

    mod.run_point = stub
    argv = ["e16s_sb2c_relation.py", "--grid", "16,32", "--out", str(OUT)]
    if stage == "stage2":
        argv.append("--resume")
    sys.argv = argv
    try:
        rc = mod.main()
    except RuntimeError as e:
        print(f"[{stage}] обрыв: {e}", flush=True)
        rc = 1
    print(f"[{stage}] вызваны run_point: {calls}", flush=True)
    return rc


def check() -> int:
    a = json.loads(OUT.read_text(encoding="utf-8"))
    print("points в артефакте:", sorted(a["points"], key=int))
    print("resume:", json.dumps(a.get("resume"), ensure_ascii=False))
    print("отклонения:", [d["kind"] for d in a.get("run_deviations") or []])
    log2 = LOG2.read_text(encoding="utf-8", errors="replace") if LOG2.exists() else ""
    rv = a.get("resume") or {}
    checks = {
        "N=16 пропущен (лог)": "N=16: ПРОПУЩЕНО" in log2,
        "в артефакте и 16, и 32": sorted(a["points"], key=int) == ["16", "32"],
        "points_skipped==[16]": rv.get("points_skipped") == [16],
        "prev_sha256 записан": len(rv.get("prev_sha256") or "") == 64,
        "prev_script_sha записан": len(rv.get("prev_script_sha") or "") == 64,
        "отклонение resumed_run": any(d["kind"] == "resumed_run"
                                      for d in a.get("run_deviations") or []),
    }
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    ok = all(checks.values())
    print("E16S_SB2C_RESUME_E2E_OK" if ok else "E16S_SB2C_RESUME_E2E_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    os.environ.setdefault("TRACKIO_DIR", "/tmp/tr_e2e")
    sys.exit(check() if what == "check" else run_stage(what))
