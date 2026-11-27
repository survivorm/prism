"""E-39f: пересчёт доли upstream в PPL-ущербе по режимам (только из артефакта).

Зачем. Запись E-39f (strayed): число «72 %» жило только в тексте, а из `ppl`
артефакта выходит 71.1 %; кроме того вклад upstream знакопеременный (на g32
полный tied-PTQ даёт PPL лучше readout-only). Доли по κ (`share_upstream` в
`decomposition`) для трёх режимов помечены `shares_defined=false`, поэтому
PPL-доли нужны отдельным, явно определённым полем.

Определение (фиксируется здесь, чтобы не варьировалось задним числом):
    share = (PPL_full - PPL_readout) / (PPL_full - PPL_fp16)
т.е. какая часть полного ущерба, доведённого до PPL_full, «пришлась на upstream»
(embed-сторону). Знак отрицательный => upstream-канал УМЕНЬШИЛ ущерб.

Запуск: .venv/bin/python experiments/_audit_checks/exp39f_ppl_share_recalc.py
Выход:  results/exp39f_ppl_share_recalc.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

SRC = os.path.join(ROOT, "results/exp39f_full_tied.json")
OUT = os.path.join(ROOT, "results/exp39f_ppl_share_recalc.json")
SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()

# Ожидаемые значения из артефакта (сверка, а не источник): если артефакт поедет —
# падаем громко, а не пишем тихо другие числа.
EXPECT_PPL = {
    "fp16": 30.47526740838826,
    "readout_only_g128": 30.74978671608173,
    "full_tied_g128": 31.01245963785497,
    "readout_only_g32": 30.59765713620647,
    "full_tied_g32": 30.55902802636079,
    "readout_only_b3g128": 32.04509779027989,
    "full_tied_b3g128": 33.40406405758791,
    "readout_only_b2g128": 39.44698814367988,
    "full_tied_b2g128": 61.51331417382388,
}
MODES = ("g128", "g32", "b3g128", "b2g128")


def main():
    d = json.load(open(SRC))
    ppl = d["ppl"]
    for k, v in EXPECT_PPL.items():
        assert abs(ppl[k] - v) < 1e-9, (k, ppl[k], v)

    rows = {}
    for m in MODES:
        r, f, base = ppl[f"readout_only_{m}"], ppl[f"full_tied_{m}"], ppl["fp16"]
        assert abs(f - base) > 1e-6, (m, "полный ущерб нулевой — доля не определена")
        share = (f - r) / (f - base)
        rows[m] = {
            "ppl_fp16": base, "ppl_readout": r, "ppl_full_tied": f,
            "delta_readout": r - base, "delta_upstream": f - r, "delta_total": f - base,
            "ppl_upstream_share": share,
            "upstream_helps": bool(f < r),
            "kappa_share_upstream": d["decomposition"][m]["share_upstream"],
            "kappa_shares_defined": d["decomposition"][m]["shares_defined"],
        }

    # Якоря записи E-39f: 71.1 % (не 72 %), g32 — отрицательный вклад.
    assert abs(rows["b2g128"]["ppl_upstream_share"] - 0.711) < 1e-3, rows["b2g128"]
    assert rows["g32"]["upstream_helps"] is True, rows["g32"]
    assert abs(rows["g32"]["ppl_upstream_share"] - (-0.461)) < 2e-3, rows["g32"]
    assert abs(rows["g128"]["ppl_upstream_share"] - 0.489) < 2e-3, rows["g128"]

    out = {
        "experiment": "E-39f (пересчёт, strayed-2 D12)",
        "source": "results/exp39f_full_tied.json:ppl, decomposition",
        "definition": "share = (PPL_full_tied - PPL_readout_only) / (PPL_full_tied - PPL_fp16); "
                      "отрицательное значение => upstream-канал уменьшил ущерб",
        "rows": rows,
        "notes": [
            "доли по κ (decomposition.*.share_upstream) для g128/g32/b3g128 помечены "
            "shares_defined=false (|Δ_total| < DELTA_MIN=1e-3) — публиковать их как доли нельзя",
            "PPL-доли знакопеременны по режимам: upstream — не односторонний ущерб",
            "«72 %» из прежней редакции карточки не воспроизводится: из артефакта 71.1 % (b2g128)",
        ],
        "script_sha": SCRIPT_SHA,
    }
    dump_json_atomic(out, OUT)
    print(f"OK {OUT}")
    for m in MODES:
        x = rows[m]
        print(f"  {m:8s} share={x['ppl_upstream_share']:+.3f}  Δup={x['delta_upstream']:+.5f}  "
              f"upstream_helps={x['upstream_helps']}  kappa_share={x['kappa_share_upstream']:.3f} "
              f"(defined={x['kappa_shares_defined']})")


if __name__ == "__main__":
    main()
