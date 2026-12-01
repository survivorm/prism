#!/usr/bin/env python3
"""Валидация машины AT8_5b ДО прогона (ТЗ §9): 7 design-сценариев + coverage + 3/4.

Гоняет НАСТОЯЩИЕ compute()/decide_A()/decide_B() AT8_5b на синтетических рядах.
`instrument_defect_*` (РБ1/РБ2) исполняют `main()` на копии стора AT8_4 в tmp:
битый `ctrl` и битая геометрия (`D != T-cut-1`) обязаны становиться claim'
INSTRUMENT_DEFECT, а не трейсбеком, и reason не должен содержать "S2: S2:".

Запуск: python experiments/at8/validate_at8_5b_machine.py
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import tempfile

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


# ---------------------- РБ1/РБ2: claim вместо трейсбека ---------------------
_PATCHED = ("STORE", "OUT", "MANIFEST", "LOG", "init_trackio")


def _main_on_store(mutate, tmp):
    """Вызвать `main()` на копии стора AT8_4 с путями в tmp → (rc, claim, err).

    Оригинал стора только читается; `STORE_AT8_3` (сверка s3) остаётся настоящим.
    `init_trackio` заглушен, чтобы валидатор не писал в `.trackio`.
    """
    saved = {k: getattr(B, k) for k in _PATCHED}
    out = os.path.join(tmp, "claim.json")
    try:
        store = json.load(open(B.STORE))
        mutate(store)
        st = os.path.join(tmp, "store.json")
        with open(st, "w", encoding="utf-8") as f:
            json.dump(store, f)
        B.STORE, B.OUT, B.MANIFEST = st, out, os.path.join(tmp, "manifest.json")
        B.LOG = os.path.join(tmp, "run.log")
        B.init_trackio = lambda: None
        try:
            rc = B.main()
        except Exception as exc:                       # noqa: BLE001
            return None, None, f"{type(exc).__name__}: {exc}"
        claim = json.load(open(out)) if os.path.exists(out) else None
        return rc, claim, None
    finally:
        for k, v in saved.items():
            setattr(B, k, v)


def defect_builderror():
    """РБ1: BuildError уровня данных → claim INSTRUMENT_DEFECT, reason без "S2: S2:"."""
    tmp = tempfile.mkdtemp(prefix="at8_5b_defect_ctrl_")
    try:
        def mut(store):
            k = "chat_0|primary|ctrl|0"
            ce = store["conds_ce"][k]
            store["conds_ce"][k] = ce[:-1]
        rc, claim, err = _main_on_store(mut, tmp)
        reason = (claim or {}).get("verdict_reason") or ""
        ok = (err is None and rc == 1 and isinstance(claim, dict)
              and claim.get("verdict") == "INSTRUMENT_DEFECT"
              and "gate_fail" in (claim.get("gates") or {})
              and "S2" in reason and "S2: S2:" not in reason)
        print(f"{'PASS' if ok else 'FAIL'} instrument_defect_builderror: "
              f"rc={rc} claim={'yes' if claim else 'NO'} "
              f"verdict={(claim or {}).get('verdict')} "
              f"gates={sorted((claim or {}).get('gates') or {})} "
              f"reason={reason!r}" + (f" err={err}" if err else ""))
        return ok, dict(name="instrument_defect_builderror",
                        expect="INSTRUMENT_DEFECT без двойного S2", got=(
                            claim or {}).get("verdict"), ok=ok, rc=rc,
                        reason=reason, error=err)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def defect_geometry():
    """РБ2 (контракт 5b): D != T-cut-1 → probs → claim INSTRUMENT_DEFECT."""
    tmp = tempfile.mkdtemp(prefix="at8_5b_defect_geo_")
    try:
        def mut(store):
            for d in store["config"]["pool"]:
                if d["name"] == "chat_0":
                    d["D"] = 999
        rc, claim, err = _main_on_store(mut, tmp)
        reason = (claim or {}).get("verdict_reason") or ""
        ok = (err is None and rc == 1 and isinstance(claim, dict)
              and claim.get("verdict") == "INSTRUMENT_DEFECT"
              and "S2" in reason)
        print(f"{'PASS' if ok else 'FAIL'} instrument_defect_geometry: "
              f"rc={rc} verdict={(claim or {}).get('verdict')} "
              f"reason={reason!r}" + (f" err={err}" if err else ""))
        return ok, dict(name="instrument_defect_geometry",
                        expect="INSTRUMENT_DEFECT + S2 в reason", got=(
                            claim or {}).get("verdict"), ok=ok, rc=rc,
                        reason=reason, error=err)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


DEFECT_CASES = (defect_builderror, defect_geometry)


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
    defect_records = []
    for fn in DEFECT_CASES:           # РБ1/РБ2: claim вместо трейсбека
        ok, rec = fn()
        defect_records.append(rec)
        if not ok:
            fails.append((rec["name"], rec["expect"], rec.get("got")))
    dump_json_atomic(dict(machine=B.MACHINE, tail=dict(d_com=D_COM,
                                                      zones=B.ZONES),
                          cases=records,
                          coverage=dict(ok=cov_ok, verdicts=sorted(seen)),
                          specificity_ok=spec_ok, three_of_four_ok=t34,
                          defect_cases=defect_records),
                     B.CALIB)
    print(f"calibration → {os.path.relpath(B.CALIB, B.ROOT)}")
    if fails:
        print(f"FAILED: {fails}")
        return 1
    print(f"\nall {len(CASES) + 4 + len(DEFECT_CASES)} проверок машины AT8_5b: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
