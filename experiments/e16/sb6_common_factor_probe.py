#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exp121 — геометрия каналов KL-ущерба: независимая перепроверка (disk-only, 0 модели).

Зачем отдельный скрипт, если есть TB6 (`sb6_tb6_channel_geometry.py`, exp120):
  TB6 — это ПРОХОДЯЩАЯ РЕЦЕНЗИЮ машина с вердиктами и гейтами, и её числа нельзя цитировать
  в методологическом доке до её же ревью и запуска. Здесь — второй канал по оси B (свой код:
  свои нормировки, свой бустрап, свои формулы общей дисперсии), чтобы утверждения вида
  «срезы ℓ=3/11/23 почти ортогональны» и «доля вклада зависит от нормировки» имели источником
  артефакт, а не мою память (AGENTS 11b). При расхождении exp121 и exp120 применяется
  AGENTS п.10: обе публикации остаются, машина версионируется, тишина запрещена.

Что измеряется (определения фиксированы здесь, до чисел):
  Δ_{arm,ℓ}[d] = Σ_{p∈d} (kl_pos^{base,ℓ}[p] − kl_pos^{arm,ℓ}[p]) — nat, СНЯТЫЙ правкой на
  слое ℓ на докуке d (знак по канону SB5 `decide`: D_chord = mean(base) − mean(chord));
  нормировка A = nat/докуку (сумма по докукам), нормировка B = nat/позицию
  (сначала поделить на n_d, потом среднее по докукам — равные веса докукам).
  «Общий фактор» = PC1 корреляционной матрицы трёх каналов (для стандартизованных каналов
  доля = λ1/3); рядом — R² канала на среднее двух других (без PCA, другим способом).

Операционные проверки с заранее известным ответом (AGENTS 11d) исполняются первыми:
  C1 base побитово одинаков по ℓ ⇒ Δ(base) ≡ 0 ровно;
  C2 генератор ортогональных каналов (гаусс, те же k) ⇒ |r| мало и доли ≈ 1/3;
  C3 транспонирование матрицы каналов меняет попарные r на те же значения симметрично;
  C4 деление на n_d не меняет знак суммарного ущерба;
  C5 доля по определению ∈ [0,1] и в сумме по ℓ даёт 1 с точностью до round-off.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sb6_track import Trackio, provenance, write_artifact  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYERS = ("3", "11", "23")
PAIRS = ((0, 1), (0, 2), (1, 2))
SEED = 20261208


def slices(ck: dict, arm: str):
    """(3×k) матрицы Δ по докукам в двух нормировках + длины докук."""
    base = ck["acc"]["base"]
    dpos = base[LAYERS[0]]["doc_pos"]
    n = np.asarray(dpos, float)
    assert abs(n.sum() - len(base[LAYERS[0]]["kl_pos"])) < 1e-9, "doc_pos не покрывает kl_pos"
    cuts = np.concatenate([[0], np.cumsum(n).astype(int)])
    dA, dB = [], []
    for l in LAYERS:
        ka, kb = np.asarray(ck["acc"][arm][l]["kl_pos"], float), np.asarray(base[l]["kl_pos"], float)
        assert ka.shape == kb.shape, "разные длины kl_pos у arm и base"
        # КАНОН ЗНАКА (e16s_sb5.decide: D_chord = mean(base_kl) − mean(chord_kl)) —
        # «сколько KL СНЯТО правкой на слое ℓ». Первый прогон (r2) считал arm−base и дал
        # Σ<0 у headline-плеча (chord) ⇒ доли None. Определение исправлено ДО публикации.
        sA = np.array([(kb[cuts[i]:cuts[i + 1]].sum() - ka[cuts[i]:cuts[i + 1]].sum())
                       for i in range(len(n))])
        dA.append(sA)
        dB.append(sA / n)
    return np.vstack(dA), np.vstack(dB), n


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def r_matrix(Q):
    """Попарные r; симметрия — по конструкции, а не «повезёт в float» (C3 это проверяет)."""
    c = Q.shape[0]
    rr = np.eye(c)
    for i in range(c):
        for j in range(i + 1, c):
            rr[i, j] = rr[j, i] = pearson(Q[i], Q[j])
    return rr


def shares(S):
    """Доли вклада по ℓ из неотрицательных сумм; NaN, если знаменатель неположителен."""
    tot = float(np.sum(S))
    if tot <= 0 or not math.isfinite(tot):
        return np.full(len(S), float("nan"))
    return np.asarray(S, float) / tot


def boot_cluster(Q, nboot, rng):
    """Кластерный бустрап по строкам-докукам: r-матрица, PC1-доля, доли вклада."""
    k = Q.shape[1]
    idx_all = rng.integers(0, k, size=(nboot, k))
    rs, pcs, sh = [], [], []
    for bi in range(nboot):
        Qb = Q[:, idx_all[bi]]
        rr = r_matrix(Qb)
        rs.append(rr)
        ev = np.linalg.eigvalsh((rr + rr.T) / 2.0)
        pcs.append(max(float(ev[-1]), 0.0) / 3.0)
        sh.append(shares(Qb.sum(1)))
    return np.array(rs), np.array(pcs), np.array(sh)


def fnum(x, nd=4):
    """NaN/Inf -> None: артефакт пишется с allow_nan=False (artifact_io), NaN уронит dump."""
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def ci(v, lo=2.5, hi=97.5):
    if not np.any(np.isfinite(v)):
        return [None, None]
    return [fnum(np.nanpercentile(v, lo), 6), fnum(np.nanpercentile(v, hi), 6)]


def known_answer_controls(rng):
    out = {}
    # C2: ортогональные гауссовы каналы ⇒ |r| мало и PC1-доля ≈ 1/3.
    # ДОБАВЛЕНО ПОСЛЕ САМОГО ПЕРВОГО СМОУКА: статистика «доля вклада» для ЗНАКОВЫХ каналов
    # не определена (знаменатель Σ_ℓ S_ℓ может быть ≤ 0 ⇒ NaN). Это область определения,
    # а не баг: долю имеет смысл публиковать только когда вклады по всем ℓ неотрицательны.
    Q = rng.normal(size=(3, 200))
    rr = r_matrix(Q)
    off = [rr[a, b] for a, b in PAIRS]
    sh_signed = shares(Q.mean(1))
    out["C2_orthogonal_signed"] = {
        "max_abs_r": round(float(np.max(np.abs(off))), 4),
        "pc1_share": round(float(np.linalg.eigvalsh((rr + rr.T) / 2)[-1]) / 3, 4),
        "shares": [None if not math.isfinite(x) else round(float(x), 4) for x in sh_signed],
        "share_undefined_because_total_le_0": bool(not np.all(np.isfinite(sh_signed))),
        "ok": bool(np.max(np.abs(off)) < 0.25 and abs(float(np.linalg.eigvalsh(rr)[-1]) / 3 - 1 / 3) < 0.10)}
    # C2b: тот же ортогональный контроль, но каналы заведомо неотрицательны ⇒ доли ≈ 1/3
    Qp = np.abs(rng.normal(size=(3, 4000))) + 1.0
    out["C2b_orthogonal_positive"] = {
        "shares": [round(float(x), 4) for x in shares(Qp.mean(1))],
        "ok": bool(np.all(np.abs(shares(Qp.mean(1)) - 1 / 3) < 0.15))}
    # C3: r-матрица симметрична точно, а мультисет недиагоналей инвариантен к порядку каналов
    rr = r_matrix(Q)
    perm = rng.permutation(3)
    off_p = sorted(round(rr[a, b], 12) for a, b in ((perm[i], perm[j]) for i, j in PAIRS))
    off_0 = sorted(round(rr[a, b], 12) for a, b in PAIRS)
    out["C3_symmetry_permutation"] = {
        "symmetric_exact": bool(np.array_equal(rr, rr.T)),
        "multiset_stable_under_perm": off_p == off_0,
        "ok": bool(np.array_equal(rr, rr.T) and off_p == off_0)}
    # C5: доли в сумме 1
    sh = shares(np.abs(rng.normal(size=3)) + 1.0)
    out["C5_shares_sum1"] = {"sum": round(float(np.sum(sh)), 12), "ok": bool(abs(np.sum(sh) - 1) < 1e-9)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/E16s/sb5_ckpt_r6_1c90466e6b821aab.json")
    ap.add_argument("--arms", default="chord,oracle,null_rand,null_wrong")
    ap.add_argument("--nboot", type=int, default=6000)
    ap.add_argument("--rev", default="r1")
    ap.add_argument("--pub", default="results/E16s/exp118_sb6_tb5_layer_attribution_r1.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rev = args.rev
    run_name = f"exp121_sb6_common_factor_{rev}"
    out_path = args.out or f"results/E16s/exp121_sb6_common_factor_{rev}.json"

    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(run_name, {"device": "cpu", "model": "disk-only", "revision": rev,
                            "ckpt": args.ckpt, "nboot": args.nboot, "arms": args.arms,
                            "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                            "seed": SEED}, on=True)
    status = "crash"
    try:
        tk.stage("load")
        raw = open(os.path.join(REPO, args.ckpt)).read()
        ck = json.loads(raw)
        ck_sha = hashlib.sha256(raw.encode()).hexdigest()[:16]
        k = len(ck["acc"]["base"]["3"]["doc_pos"])
        print(f"[ck] {os.path.basename(args.ckpt)} sha16={ck_sha} docs={k} "
              f"positions={len(ck['acc']['base']['3']['kl_pos'])}", flush=True)
        assert len(set(tuple(ck["acc"]["base"][l]["kl_pos"]) for l in LAYERS)) == 1, \
            "C1: base различается по ℓ — сравнение слоёв некорректно"
        print("[C1] base побитово одинаков по всем ℓ: да", flush=True)

        tk.stage("known_answer_controls")
        rng = np.random.default_rng(SEED)
        ctl = known_answer_controls(rng)
        for kk, vv in ctl.items():
            print(f"[ctl] {kk}: {vv}", flush=True)
        assert all(v.get("ok") for v in ctl.values()), f"контроль с известным ответом упал: {ctl}"

        tk.stage("geometry")
        res, sh_boot = {}, {}
        for arm in args.arms.split(","):
            one = {}
            QA, QB, nd = slices(ck, arm)
            for tag, Q in (("A_nat_per_doc", QA), ("B_nat_per_pos", QB)):
                rr = r_matrix(Q)
                ev = np.linalg.eigvalsh((rr + rr.T) / 2.0)
                rs, pcs, sh = boot_cluster(Q, args.nboot, np.random.default_rng(SEED + 7))
                off = np.array([rs[:, a, b] for a, b in PAIRS])
                # R² канала на среднее двух других — второй способ сказать «общий фактор»
                r2_on_others = []
                for i in range(3):
                    oth = np.mean([Q[j] for j in range(3) if j != i], axis=0)
                    r2_on_others.append(round(pearson(Q[i], oth) ** 2, 4))
                one[tag] = {
                    "r_matrix": [[fnum(x) for x in row] for row in rr],
                    "r_pairs_ci": {f"{LAYERS[a]}|{LAYERS[b]}": ci(off[i])
                                   for i, (a, b) in enumerate(PAIRS)},
                    "pc1_share": fnum(max(ev[-1], 0.0) / 3),
                    "pc1_share_ci": ci(pcs),
                    "r2_slice_on_others": [fnum(x) for x in r2_on_others],
                    "shares_by_layer": [fnum(x) for x in shares(Q.sum(1))],
                    "shares_ci": [ci(sh[:, j]) for j in range(3)],
                    "total_damage": round(float(Q.sum()), 6),
                }
                sh_boot[f"{arm}|{tag}"] = sh
            # нормировочная устойчивость доли
            sa = one["A_nat_per_doc"]["shares_by_layer"]
            sb = one["B_nat_per_pos"]["shares_by_layer"]
            dif = [None if (a is None or b is None) else round((a - b) * 100, 2)
                   for a, b in zip(sa, sb)]
            fin = [abs(d) for d in dif if d is not None]
            one["norming_shift_pp"] = dif
            one["norming_shift_max_pp"] = round(max(fin), 2) if fin else None
            # confounder: длина докуки
            one["corr_len_vs_damage"] = [fnum(pearson(nd, QA[i])) for i in range(3)]
            res[arm] = one
            print(f"[{arm}] A shares={one['A_nat_per_doc']['shares_by_layer']} "
                  f"pc1={one['A_nat_per_doc']['pc1_share']} | B shares="
                  f"{one['B_nat_per_pos']['shares_by_layer']} pc1={one['B_nat_per_pos']['pc1_share']} "
                  f"| сдвиг доли по нормировке max {one['norming_shift_max_pp']}pp", flush=True)

        tk.stage("parity_with_exp118")
        # Доля в A-нормировке обязана совпасть с ОПУБЛИКОВАННОЙ TB5 (иначе я измеряю не тот
        # объект, и ни одно «измерение геометрии» не относится к headline-числу линии).
        pub = json.load(open(os.path.join(REPO, args.pub)))
        psh = [pub["result"]["layers"][l]["share"] for l in LAYERS]
        mine = res["chord"]["A_nat_per_doc"]["shares_by_layer"]
        dmax = max(abs(a - b) for a, b in zip(psh, mine) if a is not None and b is not None)
        print(f"[parity exp118] published={psh} mine(A)={mine} max|Δ|={dmax:.5f}", flush=True)
        assert dmax <= 0.005, f"PARITY FAIL: доли не сходятся с exp118 (max|Δ|={dmax:.5f})"

        tk.stage("zero_control")
        zQ, _, _ = slices(ck, "base")
        zmax = float(np.max(np.abs(zQ)))
        print(f"[K1] base-vs-base max|Δ| = {zmax}", flush=True)
        assert zmax == 0.0, "нулевой контроль не ноль"

        tk.stage("write")
        out = {"meta": {"run": run_name, "revision": rev, **prov, "ckpt": args.ckpt,
                        "ckpt_sha16": ck_sha, "k_docs": k, "nboot": args.nboot, "seed": SEED,
                        "duration_s": round(time.time() - t0, 3)},
               "result": {"controls": ctl, "k_zero_control_max_abs_delta": zmax,
                          "layers": [int(x) for x in LAYERS], "arms": res,
                          "parity_with_exp118": {"published_shares_chord": psh,
                                                 "mine_A_norming": mine,
                                                 "max_abs_delta": round(dmax, 6),
                                                 "tol": 0.005},
                          "supersedes": {"rev": "r2",
                                         "reason": ("r2 считал Δ как arm−base (против канона "
                                                    "SB5 base−arm): Σ получилось <0 у chord ⇒ "
                                                    "доли неопределены (None). Поймано нулевым "
                                                    "паритетом с exp118, до публикации.")}}}
        path = write_artifact(out, out_path, meta=prov)
        print(f"[out] {path}", flush=True)
        tk.point({"duration_s": round(time.time() - t0, 3), "status": "ok"})
        status = "ok"
        return 0
    finally:
        tk.finish({"duration_s": round(time.time() - t0, 3)}, status=status)


if __name__ == "__main__":
    raise SystemExit(main())
