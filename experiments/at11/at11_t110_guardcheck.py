"""Само-аудит AGENTS п.2 (T11.0): guard-ветки gate'ов на ТОЧНОМ фрагменте AT11_t110.py (не копия).

Вырезает текстовые фрагменты гейтов из скрипта, подставляет фейковый finish_early и проверяет,
что каждая ветка (anchor/S-anchor/null mismatch + SMOKE-bypass) срабатывает там, где должна.
Запуск: python3 experiments/at11/at11_t110_guardcheck.py  ->  GUARDS_OK
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = open(os.path.join(ROOT, "experiments", "at11", "AT11_t110.py"), encoding="utf-8").read()
lines = SRC.split("\n")

def frag(start_marker, end_marker):
    i = next(k for k, li in enumerate(lines) if start_marker in li)
    j = next(k for k, li in enumerate(lines[i:], start=i) if end_marker in li)
    return "def _w():\n" + "\n".join(lines[i:j + 1])

F_ANCH = frag("# ---------- HARD-ГЕЙТ якорей real_B", 'finish_early("s_anchor_mismatch"')
F_NULL = frag("    null_rows_B = {", 'finish_early("null_mismatch"')

PAIRS = [("1", "5"), ("5", "11"), ("11", "17"), ("17", "23")]
LAY = ["1", "5", "11", "17", "23"]
ANCH_B = {("1", "5"): 0.350, ("5", "11"): 0.518, ("11", "17"): 0.608, ("17", "23"): 0.548}
ANCH_S = {"1": -0.4366, "5": -0.3677, "11": -0.3263, "17": -0.3117, "23": -0.3455}
PIN_NULL_B = {("1", "5"): (0.0688, 0.1090), ("5", "11"): (0.0615, 0.1032),
              ("11", "17"): (0.1503, 0.2204), ("17", "23"): (0.0948, 0.1988)}
PIN_NULL_S = {"1": (-0.0030, -0.0052), "5": (-0.0061, -0.0109), "11": (-0.0063, -0.0099),
              "17": (-0.0053, -0.0105), "23": (-0.0031, -0.0080)}
ANCH_TOL, NULL_TOL = 1e-3, 0.01


def run_anch(real_B, real_S, smoke):
    ns = dict(PAIRS=PAIRS, LAY=LAY, ANCH_B=ANCH_B, ANCH_S=ANCH_S, ANCH_TOL=ANCH_TOL,
              real_B=real_B, real_S=real_S, SMOKE=smoke, art={"gates": {}},
              logline=lambda s: None, early=[])
    ns["finish_early"] = lambda st, rs: (ns["early"].append(st), 2)[1]
    exec(F_ANCH, ns)
    ns["_w"]()
    return ns["early"]


def run_null(NB, NS, smoke):
    ns = dict(PAIRS=PAIRS, LAY=LAY, PIN_NULL_B=PIN_NULL_B, PIN_NULL_S=PIN_NULL_S,
              NULL_TOL=NULL_TOL, SMOKE=smoke, art={"gates": {}, "nulls_construction": {}},
              logline=lambda s: None, early=[], NB=NB, NS=NS,
              PAIRS0=None, PIN_NULL_B2=None)
    # фрагмент ссылается на art["nulls_construction"], NB/NS, PIN_*, logline, finish_early
    ns["finish_early"] = lambda st, rs: (ns["early"].append(st), 2)[1]
    exec(F_NULL, ns)
    ns["_w"]()
    return ns["early"]


good_B = {p: ANCH_B[p] for p in PAIRS}
good_S = {L: ANCH_S[L] for L in LAY}
bad_B = dict(good_B)
bad_B[("5", "11")] += 1.4e-3
bad_S = dict(good_S)
bad_S["17"] += 1.1e-3
NB_ok = {p: {"crossdoc": PIN_NULL_B[p][0], "bigshift": PIN_NULL_B[p][1], "n_cd": 700, "n_sh": 720} for p in PAIRS}
NS_ok = {L: {"crossdoc": PIN_NULL_S[L][0], "bigshift": PIN_NULL_S[L][1], "n_cd": 700, "n_sh": 720} for L in LAY}
NB_bad = {p: dict(v) for p, v in NB_ok.items()}
NB_bad[("11", "17")]["bigshift"] += 0.0101
NS_bad = {L: dict(v) for L, v in NS_ok.items()}
NS_bad["23"]["crossdoc"] -= 0.0101

cases = [
    ("anchors ok", run_anch(good_B, good_S, False), []),
    ("B drifted", run_anch(bad_B, good_S, False), ["anchor_mismatch"]),
    ("S drifted", run_anch(good_B, bad_S, False), ["s_anchor_mismatch"]),
    ("both drifted", run_anch(bad_B, bad_S, False), ["anchor_mismatch"]),
    ("SMOKE bypass", run_anch(bad_B, bad_S, True), []),
    ("nulls ok", run_null(NB_ok, NS_ok, False), []),
    ("B-null drifted", run_null(NB_bad, NS_ok, False), ["null_mismatch"]),
    ("S-null drifted", run_null(NB_ok, NS_bad, False), ["null_mismatch"]),
    ("nulls SMOKE bypass", run_null(NB_bad, NS_bad, True), []),
]
bad = 0
for name, got, want in cases:
    ok = got == want
    bad += not ok
    print(f"{'OK ' if ok else 'FAIL'} {name}: got={got} want={want}")
print("GUARDS_OK" if bad == 0 else f"GUARDS_FAIL {bad}")
sys.exit(1 if bad else 0)
