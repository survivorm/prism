#!/usr/bin/env python3
"""Валидация машины AT8_5b ДО прогона (ТЗ §9): 7 design-сценариев + coverage + 3/4.

Гоняет НАСТОЯЩИЕ compute()/decide_A()/decide_B() AT8_5b на синтетических рядах.
Запуск: python experiments/at8/validate_at8_5b_machine.py
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import AT8_5b as B  # noqa: E402
from artifact_io import dump_json_atomic  # noqa: E402

D_COM = 96
D = D_COM + 1
N_DOCS = 32


def make(fn_T, fn_S=None, null_sd=0.01, n_docs=N_DOCS, seed=0, rz_const=1.0):
    rng = np.random.default_rng(seed)
    d = np.arange(D)
    dT = {n: [fn_T(n, d) + rng.normal(0, null_sd, D) for _ in range(n_docs)]
          for n in B.DOSES}
    dS = {n: [(fn_S(n, d) if fn_S else fn_T(n, d)) + rng.normal(0, null_sd, D)
              for _ in range(n_docs)] for n in B.DOSES}
    nN = {n: [rng.normal(0, null_sd, D) for _ in range(n_docs)]
          for n in B.DOSES}
    rz = np.asarray([np.full(D, rz_const) + rng.normal(0, null_sd, D)
                     for _ in range(n_docs)])
    return dT, dS, nN, rz


def run(fn_T, **kw):
    dT, dS, nN, rz = make(fn_T, **kw)
    res = B.compute(dT, dS, nN, rz, D_COM, N_DOCS)
    res["gate_fail"] = None
    return B.decide_A(res)[0], B.decide_B(res)[0], res


CASES = []


def case(name, expect):
    def deco(fn):
        CASES.append((name, expect, fn))
        return fn
    return deco


@case("persistent", "CE_PERSISTENT")
def _c1(n, d):
    return np.full(D, -0.5)


@case("localized_finite", "CE_LOCALIZED_FINITE")
def _c2(n, d):
    return np.where(d <= 20, -1.0, 0.0)


@case("decay_tail", "CE_DECAY_TAIL")
def _c3(n, d):
    return -1.0 * np.exp(-d / 12.0)


@case("null", "CE_NULL")
def _c4(n, d):
    return np.zeros(D)


@case("localized_stable", "CE_LOCALIZED_STABLE")
def _c5(n, d):
    return -1.0 * np.exp(-d / 3.0) - 0.5


@case("inconsistent_doses", "CE_INCONSISTENT_ACROSS_DOSES")
def _c6(n, d):
    if n == 2:
        return np.where(d <= 20, -1.0, 0.0)
    if n == 4:
        return np.full(D, -0.5)
    if n == 8:
        return -1.0 * np.exp(-d / 12.0)
    return np.zeros(D)


def synth_res(states_by_dose, pos_ok=True):
    res = dict(gate_fail=None, pos_control_pass=pos_ok, holm={}, est={},
               per_dose={})
    for n in B.DOSES:
        z1, z2, z3, shape, decay, dst, spec = states_by_dose[n]
        for est, zs in (("dT", (z1, z2, z3)), ("dS", (False, spec, False))):
            for z, st in zip(("Z1", "Z2", "Z3"), zs):
                k = f"{est}|n{n}|{z}"
                res["holm"][k] = 0.001 if st else 0.9
                res["est"][k] = dict(pass_abs=bool(st), med=-0.3 if st else 0.0,
                                     mean=-0.3 if st else 0.0,
                                     p=0.001 if st else 0.9, k=28, n=32)
        res["per_dose"][str(n)] = dict(
            flat=shape == "flat", down=shape == "down", up=shape == "up",
            seam_decay=decay, d_star=dst,
            tail_nonzero=bool(z3 and shape != "down"), rel_tail=None)
    return res


def coverage():
    shapes = ("flat", "down", "up")
    dstars = (None, 20, 60)
    total, unlabeled, stable, catchall = 0, 0, 0, 0
    seen = set()
    for zs in itertools.product((True, False), repeat=3):
        for shape in shapes:
            for decay in (True, False):
                for dst in dstars:
                    per = {n: (*zs, shape, decay, dst, False) for n in B.DOSES}
                    v, _ = B.decide_A_with(synth_res(per)) if hasattr(B, "decide_A_with") \
                        else B.decide_A(synth_res(per))
                    total += 1
                    seen.add(v)
                    if v is None:
                        unlabeled += 1
                    if v == "CE_INCONSISTENT_ACROSS_DOSES":
                        catchall += 1
                    if (zs[0] and zs[1] and zs[2] and shape == "flat"
                            and decay):
                        stable += 1
                        assert v == "CE_LOCALIZED_STABLE", f"B4: {v}"
    need = {"CE_LOCALIZED_STABLE", "CE_PERSISTENT", "CE_LOCALIZED_FINITE",
            "CE_DECAY_TAIL", "CE_NULL", "CE_INCONSISTENT_ACROSS_DOSES"}
    print(f"coverage: {total} конфигураций, без вердикта {unlabeled}, "
          f"catch-all {catchall}, ветвей {len(seen)}/6, stable {stable}")
    return unlabeled == 0 and need <= seen, seen


def three_of_four():
    per3 = {n: ((True, False, False, "flat", False, 20, False) if n != 16
                else (False, False, False, "flat", False, None, False))
            for n in B.DOSES}
    v3, _ = B.decide_A(synth_res(per3))
    per2 = {n: ((True, False, False, "flat", False, 20, False) if n in (2, 4)
                else (False, False, False, "flat", False, None, False))
            for n in B.DOSES}
    v2, _ = B.decide_A(synth_res(per2))
    print(f"3/4: {v3} | 2/4: {v2}")
    return v3 == "CE_LOCALIZED_FINITE" and v2 == "CE_INCONSISTENT_ACROSS_DOSES"


def specificity():
    # ΔS значима в Z2 при ≥3/4 доз и отрицательна → LOOP_SPECIFIC
    per = {n: (True, True, False, "flat", False, 20, n != 16) for n in B.DOSES}
    vb, _ = B.decide_B(synth_res(per))
    return vb == "LOOP_SPECIFIC"


def main():
    fails, records = [], []
    for name, expect, fn in CASES:
        got, gotB, res = run(fn)
        ok = got == expect
        print(f"{'PASS' if ok else 'FAIL'} {name}: A={got} B={gotB} "
              f"(expect A={expect})")
        records.append(dict(name=name, expect=expect, got=got, spec=gotB,
                            ok=ok, per_dose=res["per_dose"]))
        if not ok:
            fails.append((name, expect, got))
    dT, dS, nN, rz = make(lambda n, d: np.full(D, -0.5), rz_const=0.0)
    res = B.compute(dT, dS, nN, rz, D_COM, N_DOCS)
    res["gate_fail"] = None
    got = B.decide_A(res)[0]
    ok = got == "INSTRUMENT_DEFECT"
    print(f"{'PASS' if ok else 'FAIL'} instrument_defect_posctrl: A={got}")
    records.append(dict(name="instrument_defect_posctrl",
                        expect="INSTRUMENT_DEFECT", got=got, ok=ok))
    if not ok:
        fails.append(("instrument_defect_posctrl", "INSTRUMENT_DEFECT", got))
    cov_ok, seen = coverage()
    spec_ok = specificity()
    t34 = three_of_four()
    if not cov_ok:
        fails.append(("coverage", "0 unlabeled", "fail"))
    if not spec_ok:
        fails.append(("specificity", "LOOP_SPECIFIC", "fail"))
    if not t34:
        fails.append(("3of4_vs_2of4", "finite/catch-all", "fail"))
    dump_json_atomic(dict(machine=B.MACHINE, tail=dict(d_com=D_COM,
                                                      zones=B.ZONES),
                          cases=records,
                          coverage=dict(ok=cov_ok, verdicts=sorted(seen)),
                          specificity_ok=spec_ok, three_of_four_ok=t34),
                     B.CALIB)
    print(f"calibration → {os.path.relpath(B.CALIB, B.ROOT)}")
    if fails:
        print(f"FAILED: {fails}")
        return 1
    print(f"\nall {len(CASES) + 4} проверок машины AT8_5b: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
