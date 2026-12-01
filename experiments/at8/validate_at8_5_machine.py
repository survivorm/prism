#!/usr/bin/env python3
"""Валидация машины AT8_5 ДО прогона (ТЗ r2 §9).

1. 7 design-сценариев вердикта — на настоящих `compute()/decide()`.
2. `coverage` — перебор предикатов профилей: каждый профиль получает вердикт,
   ветвь `CE_LOCALIZED_STABLE` достижима и не поглощается `CE_PERSISTENT` (B4).
3. `3of4_vs_2of4` — пограничная агрегация по дозам (B5).
4. Пишет калибровочный артефакт `results/AT8/AT8_5_machine_calibration.json` (M9).

Запуск: python experiments/at8/validate_at8_5_machine.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import AT8_5 as M  # noqa: E402

N_DOCS = 16
D_COM = 96
D = D_COM + 1


def make(signal_fn, null_sd=0.01, n_docs=N_DOCS, seed=0, rz_const=1.0):
    rng = np.random.default_rng(seed)
    dz = {n: [signal_fn(n, np.arange(D)) + rng.normal(0, null_sd, D)
              for _ in range(n_docs)] for n in M.DOSES}
    dzB = {n: [signal_fn(n, np.arange(D)) + rng.normal(0, null_sd, D)
               for _ in range(n_docs)] for n in M.DOSES}
    nz = {n: [rng.normal(0, null_sd, D) for _ in range(n_docs)]
          for n in M.DOSES}
    rz = np.asarray([np.full(D, rz_const) + rng.normal(0, null_sd, D)
                     for _ in range(n_docs)])
    return dz, dzB, nz, rz


def run(signal_fn, **kw):
    dz, dzB, nz, rz = make(signal_fn, **kw)
    ralt = rz + 0.5   # старый контроль (rand−fillerA): отдельный ряд
    rcf = np.abs(rz) * 0.5
    res, _ = M.compute(dz, dzB, nz, rz, D_COM, N_DOCS, ralt, rcf)
    res["gate_fail"] = None
    v, why = M.decide(res)
    return v, why, res, dz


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
    return np.where(d <= 10, -1.0, 0.0)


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
        return np.where(d <= 10, -1.0, 0.0)
    if n == 4:
        return np.full(D, -0.5)
    if n == 8:
        return -1.0 * np.exp(-d / 12.0)
    return np.zeros(D)


def synth_res(states_by_dose, pos_ok=True):
    """res-объект с заданными предикатами по дозам (для coverage-теста)."""
    res = dict(gate_fail=None, pos_control_pass=pos_ok, holm={}, zones={},
               per_dose={})
    for n in M.DOSES:
        z1, z2, z3, shape, decay, dst = states_by_dose[n]
        for z, st in (("Z1", z1), ("Z2", z2), ("Z3", z3)):
            key = f"n{n}|{z}"
            res["holm"][key] = 0.001 if st else 0.9
            res["zones"][key] = dict(pass_abs=bool(st), mean=-0.5 if st else 0.0)
        res["per_dose"][str(n)] = dict(
            flat=shape == "flat", down=shape == "down", up=shape == "up",
            seam_decay=decay, d_star=dst,
            tail_nonzero=bool(z3 and shape != "down"),
            tail_absent=bool(not z3), rel_tail=None,
            dz1=-1.0 if z1 else 0.0, dz2=-0.6 if z2 else 0.0,
            dz3=-0.5 if z3 else 0.0)
    return res


def coverage():
    """Перебор 8 (z1,z2,z3) × 3 формы × 2 decay × 3 d* = 1152 профиля."""
    shapes = ("flat", "down", "up")
    dstars = (None, 10, 60)
    total = 0
    unlabeled = 0
    stable_hits = 0
    seen_verdicts = set()
    catchall = 0
    for zs in itertools.product((True, False), repeat=3):
        for shape in shapes:
            for decay in (True, False):
                for dst in dstars:
                    per = {n: (*zs, shape, decay, dst) for n in M.DOSES}
                    res = synth_res(per)
                    v, _ = M.decide(res)
                    seen_verdicts.add(v)
                    total += 1
                    if v == "CE_INCONSISTENT_ACROSS_DOSES":
                        catchall += 1
                    if v is None:
                        unlabeled += 1
                    if (zs[0] and zs[1] and zs[2] and shape == "flat"
                            and decay):
                        stable_hits += 1
                        assert v == "CE_LOCALIZED_STABLE", \
                            f"B4: stable-профиль дал {v}"
    need = {"CE_LOCALIZED_STABLE", "CE_PERSISTENT", "CE_LOCALIZED_FINITE",
            "CE_DECAY_TAIL", "CE_NULL", "CE_INCONSISTENT_ACROSS_DOSES"}
    print(f"coverage: {total} конфигураций профиля (×4 дозы), "
          f"без вердикта: {unlabeled}, catch-all: {catchall}, "
          f"ветвей встречено: {len(seen_verdicts)}/6, "
          f"stable-профилей: {stable_hits}")
    return unlabeled == 0 and need <= seen_verdicts, seen_verdicts


def three_of_four():
    """B5: 3/4 доз удовлетворяют ветви → вердикт; 2/4 → catch-all."""
    per3 = {n: ((True, False, False, "flat", False, 10) if n != 16
                else (False, False, False, "flat", False, None))
            for n in M.DOSES}
    v3, why3 = M.decide(synth_res(per3))
    per2 = {n: ((True, False, False, "flat", False, 10) if n in (2, 4)
                else (False, False, False, "flat", False, None))
            for n in M.DOSES}
    v2, why2 = M.decide(synth_res(per2))
    print(f"3/4: {v3} ({why3}) | 2/4: {v2} ({why2})")
    return (v3 == "CE_LOCALIZED_FINITE" and
            v2 == "CE_INCONSISTENT_ACROSS_DOSES")


def main():
    fails, records = [], []
    for name, expect, fn in CASES:
        got, why, res, dz = run(fn)
        ok = got == expect
        print(f"{'PASS' if ok else 'FAIL'} {name}: got={got} "
              f"(expect={expect}) — {why}")
        records.append(dict(name=name, expect=expect, got=got, ok=ok,
                            reason=why, per_dose=res["per_dose"]))
        if not ok:
            fails.append((name, expect, got))
    # instrument defect (позитивный контроль мёртв)
    dz, dzB, nz, rz = make(lambda n, d: np.full(D, -0.5), rz_const=0.0)
    ralt = rz.copy()
    rcf = rz.copy()
    res, _ = M.compute(dz, dzB, nz, rz, D_COM, N_DOCS, ralt, rcf)
    res["gate_fail"] = None
    got, why = M.decide(res)
    ok = got == "INSTRUMENT_DEFECT"
    print(f"{'PASS' if ok else 'FAIL'} instrument_defect_posctrl: got={got} — {why}")
    records.append(dict(name="instrument_defect_posctrl",
                        expect="INSTRUMENT_DEFECT", got=got, ok=ok,
                        reason=why))
    if not ok:
        fails.append(("instrument_defect_posctrl", "INSTRUMENT_DEFECT", got))
    cov_ok, seen = coverage()
    if not cov_ok:
        fails.append(("coverage", "0 unlabeled", "unlabeled>0"))
    t34 = three_of_four()
    if not t34:
        fails.append(("3of4_vs_2of4", "3/4 finite, 2/4 catch-all", "mismatch"))
    calib = dict(machine=M.MACHINE, tail=dict(d_com=D_COM, zones=M.ZONES),
                 cases=records, coverage=dict(ok=cov_ok,
                                              verdicts=sorted(seen)),
                 three_of_four_ok=t34)
    out = os.path.join(M.ROOT, "results", "AT8", "AT8_5_machine_calibration.json")
    from artifact_io import dump_json_atomic  # noqa: PLC0415
    dump_json_atomic(calib, out)
    print(f"calibration → {os.path.relpath(out, M.ROOT)}")
    if fails:
        print(f"FAILED: {fails}")
        return 1
    print(f"\nall {len(CASES) + 3} проверок машины: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
