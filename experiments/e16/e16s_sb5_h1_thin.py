#!/usr/bin/env python3
"""H1/H2-нулевой замер: где живёт сигнал — в ТОЛСТЫХ или ТОНКИХ направлениях.

Блокирующий вопрос (внешнее ревью №2 §1–§2, TZ_E16S_SB5I §3.5): если функционально значимое
лежит в полосе, которая не оценивается НИ ПРИ КАКОМ λ, то выбор «метода интерполяции / работы с
выбросами» — выбор шума, и SB5I обязана давать NOT_TESTABLE с next_step, а не метод.

Оцениваемая величина (объявляется ДО данных):
  X = h_Q (fit-строки), Y = h_F (мишень), A: Y ≈ X·A, D=1024, n=30 748, 8 grouped-фолдов по докам.
  Координаты — собственные направления ПОЛНОЙ граммы G = XᵗX, упорядочены ПО ВОЗРАСТАНИЮ g_j
  (j=0 — самое тонкое). Одна и та же база на всех фолдах, иначе доли несопоставимы.

  sig_j = g_j = u_jᵗ G u_j                        held-out СИГНАЛ (тождественно = спектр; это
                                                  НЕ независимая величина, а контрольная
                                                  тождественность разбиения фолдов — assert)
  err_j = Σ_folds ‖E_folds·u_j‖², E = Y−X·A_{−fold}   held-out ОШИБКА (остатки вне обучающих строк)
  R²_j  = 1 − err_j / sig_j                       локальный R²: ≤0 ⇒ направление НЕ оценивается
                                                  (модель не лучше «предскажи ноль»), λ там бессилен

Почему это разрешающий замер, а не «ещё одна доля энергии»: «тонкие несут X % энергии» само по
себе не решает ничего (сигнал там есть всегда — это же граммовые веса). Решает связка СИГнал/ОШИБКА
по одним и тем же направлениям: R²_j ≤ 0 на полосе с существенным sig_j ⇒ никакой λ и никакой
метод интерполяции там не помогут, нужен другой эстиманд/другие данные.

Правило решения (фиксируется до прогонов):
  (a) R²_j > 0 везде, ошибка сосредоточена в толстых  → тонкая полоса — шум в отчёте; объём выбора
      сужается до «не испортить топ»; SB5I продолжается, но тонкая полоса снимается с метрик;
  (b) R²_j ≤ 0 на полосе с sig-долей ≥ 1 %            → по этой полосе NOT_TESTABLE (UNANSWERABLE
      c next_step: больше доков / другой эстиманд / другой срез), сравнение методов по ней запрещено;
  (c) R²_j > 0, но ошибка в тонких доминирует         → полоса оцениваема, λ и полоса реальны:
      выбор метода имеет содержание.

Профиль строится при трёх λ (не при одном), чтобы вывод не зависел от точки сетки; глобальный
R² сверяется с r²_loo канонического chord_fit (провенанс: та же величина, другим способом).

Вердиктов нет: это нулевой замер разрешимости. Запуск:
  ./run_one.sh sb5_h1_thin "python3 experiments/e16/e16s_sb5_h1_thin.py"
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M            # noqa: E402  (Trackio, kfold, doc_slices)
import prism_map as PM                # noqa: E402  (канон: fold_grams, _solve, _lam_abs)
from artifact_io import dump_json_atomic  # noqa: E402

STORE = os.environ.get("SB5_STORE", "/data/e16s_sb3a/sb3a_layers.pt")
OUT = ROOT / "results/E16s/sb5_h1_thin.json"
LAYERS = (3, 11, 23)          # A_TRIO (e16s_sb5): входы full-attention блоков
K_FOLDS = 8
LAMS = (1e-2, 1e-1, 1.0)      # профиль при нескольких λ, не при одном
Q_LIST = (0.5, 0.8, 0.95, 0.99)
CHUNK = 4096                  # строк в чанке: без него (X∘E)@V материализует гигабайты
MARKER = "SB5_H1_THIN_DONE"
REVISION = "r1"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def band_edges(n_dir: int, q_list: tuple[float, ...]) -> dict:
    """Границы полос по ДОЛЕ НАПРАВЛЕНИЙ (не по доле энергии).

    Полоса тоньше q = направления 0..k−1, где k = round(q·D), g отсортировано ВОЗРАСТАЮЩЕ
    (j=0 — самое тонкое). Толстая полоса «толще q» = k..D−1.

    Почему не по доле энергии (это была отдельная ошибка, не опечатка): на нашем спектре
    981 из 1024 направлений дают 50 % веса, т.е. «топ-направления, покрывающие q энергии» при
    q=0.95 — это практически весь спектр, полоса вырождается, и сравнение «толстые vs тонкие»
    теряет смысл. Доля энергии при этом остаётся ГЛАВНЫМ ОТЧЁТОМ (sig_share/err_share в
    summarize), просто она не определяет границу.

    Четыре предыдущие версии путали head/tail, «первое <»/«первое ≥» и m/D−m; вывод —
    определение ниже тривиально и проверяется self-check'ом.
    """
    assert n_dir > 0
    out = {}
    for q in q_list:
        assert 0.0 < float(q) < 1.0, f"q={q} вне (0,1)"
        out[f"q{q}"] = max(1, min(n_dir - 1, int(round(float(q) * n_dir))))
    ks = [out[f"q{q}"] for q in q_list]
    assert ks == sorted(ks), f"границы не монотонны по q: {list(zip(q_list, ks))}"
    for q, k in out.items():
        assert 0 < k < n_dir, f"q={q}: граница {k} вне (0,{n_dir})"
    return out



def per_direction(hF, hQ, folds, lam_rel: float) -> dict:
    """(sig, err, R², энергия Δ) по направлениям полной граммы; fit — train-строки, метрика — test."""
    fg = [PM.fold_grams(hF, hQ, f["test"]) for f in folds]
    G, B = sum(f["G"] for f in fg), sum(f["B"] for f in fg)
    D = G.shape[0]
    g, V = torch.linalg.eigh(G)                      # возрастающие; V[:, j] = u_j
    g = g.clamp_min(0.0)
    I = torch.eye(D, dtype=torch.float64)

    sig = torch.zeros(D, dtype=torch.float64)
    err = torch.zeros(D, dtype=torch.float64)          # против baseline «карта = I» (канон prior=I)
    err0 = torch.zeros(D, dtype=torch.float64)         # против baseline «предскажи ноль»
    dmap = torch.zeros(D, dtype=torch.float64)         # ‖(A−I)ᵗ u_j‖² — куда карта ЛОЖИТ энергию
    sse_true = 0.0                                     # Σ‖E‖²_F независимо от разбиения по j
    fro_sig, fro_sig0 = 0.0, 0.0
    for f in folds:
        A = PM._solve(G - f["G"], (B - f["B"]) - (G - f["G"]), lam_rel) + I
        dmap += (V.T @ (A - I)).pow(2).sum(0)
        te = f["test"]
        for s_i in range(0, len(te), CHUNK):
            idx = te[s_i:s_i + CHUNK]
            X = hQ[idx].double()
            Y = hF[idx].double()
            # ОСТАТОК ФИТА = Y − X·A. (Здесь была смысловая ошибка: считалось Y − X·Δ = Y − X,
            # т.е. разница двух карт, а не ошибка фита. Следствие: err ≡ sig и R² ≡ 0 при любой
            # цели — метрика была глуха ко всему. Поймано гейтом test_e16s_sb5_h1_thin.py
            # («идеальная карта ⇒ err = 0»), а не чтением: глазами формула выглядела верной,
            # потому что «Y − X − X·Δ = Y − X·A» действительно тождество, а в коде стояло
            # «Y − X·Δ».)
            E = Y - X @ A
            EV = E @ V
            YV = Y @ V
            err += EV.pow(2).sum(0)                    # Σ_r (e_r·u_j)² — энергия остатка в u_j
            err0 += YV.pow(2).sum(0)                   # baseline «ноль»: энергия самой мишени
            sig += (X @ V).pow(2).sum(0)               # = g_j (тождественно, см. гейт ниже)
            sse_true += float((E ** 2).sum())
            fro_sig += float((X ** 2).sum())
            fro_sig0 += float((Y ** 2).sum())
            del X, Y, E, EV, YV
    # ГЕЙТЫ (молча неверная метрика дороже краша):
    #  1) Σ_j err_j = Σ‖E‖²_F  (ортонормированность V + разбиение строк)
    rel_sse = abs(float(err.sum()) - sse_true) / max(sse_true, 1e-30)
    assert rel_sse < 1e-9, f"Σ_j err_j ≠ ‖E‖²_F: {float(err.sum()):.6e} vs {sse_true:.6e} ({rel_sse:.2e})"
    #  2) Σ_j sig_j = ‖X‖²_F  и Σ_j err0_j = ‖Y‖²_F
    rel_fro = abs(float(sig.sum()) - fro_sig) / max(fro_sig, 1e-30)
    assert rel_fro < 1e-9, f"Σ_j sig_j ≠ ‖X‖²_F: {float(sig.sum()):.6e} vs {fro_sig:.6e}"
    rel_0 = abs(float(err0.sum()) - fro_sig0) / max(fro_sig0, 1e-30)
    assert rel_0 < 1e-9, f"Σ_j err0_j ≠ ‖Y‖²_F: {float(err0.sum()):.6e} vs {fro_sig0:.6e}"
    #  3) тождественность разбиения: Σ_folds uᵗG_test u = uᵗG u = g
    rel = float((sig - g).norm() / g.norm())
    assert rel < 1e-8, f"разбиение фолдов не сходится с полной граммой: ‖sig−g‖/‖g‖={rel:.3e}"
    r2 = 1.0 - err / sig.clamp_min(1e-30)
    return {"g": g, "sig": sig, "err": err, "err0": err0, "r2": r2, "dmap": dmap,
            "sig_identity_rel": rel, "sse_identity_rel": rel_sse,
            "baseline": "R²_j = 1 − Σ_r(e_r·u_j)²/Σ_r(x_r·u_j)², e = Y − X·A_{−fold}; "
                        "err0 = энергия Y (baseline «ноль»)",
            "lam_abs": float(PM._lam_abs(G, lam_rel))}


def summarize(d: dict) -> tuple[dict, dict]:
    g, sig, err, r2, dmap = d["g"], d["sig"], d["err"], d["r2"], d["dmap"]
    err0 = d["err0"]
    r2_0 = 1.0 - err / err0.clamp_min(1e-30)           # против baseline «предскажи ноль»
    sig_share_ref = err0 / max(float(err0.sum()), 1e-30)
    D = len(g)
    tot_sig, tot_err = float(sig.sum()), float(err.sum())
    p = g.clamp_min(1e-30) / g.sum()
    edges = band_edges(D, Q_LIST)          # полосы по ДОЛЕ НАПРАВЛЕНИЙ
    # 0/0 оформляется ЯВНО: направление с sig_j ≈ 0 не оценивается вообще (данных нет) —
    # его нельзя ни назвать «плохим», ни утонуть в NaN; оно считается отдельным счётчиком.
    tol_sig = float(sig.max()) * 1e-12
    err0_tot = max(float(err0.sum()), 1e-30)

    def band(lo: int, hi: int) -> dict:
        if hi <= lo:
            return {"dir_range": [lo, hi], "n_dir": 0, "n_estimable": 0, "n_unestimable": 0,
                    "sig_share": 0.0, "err_share": 0.0, "target_share": 0.0,
                    "median_R2": None, "frac_R2_le_0": None, "median_R2_vs0": None,
                    "n_nonfinite": 0, "band_R2": None}
        est = sig[lo:hi] > tol_sig
        n_est = int(est.sum())
        r2e, r2e0 = r2[lo:hi][est], r2_0[lo:hi][est]
        band_sig = float(sig[lo:hi].sum())
        fin = torch.isfinite(r2e)                    # ±inf возможны при sig_j→tol с err_j>0
        return {
            "dir_range": [lo, hi], "n_dir": hi - lo,
            "n_estimable": n_est, "n_unestimable": (hi - lo) - n_est,
            "sig_share": band_sig / tot_sig if tot_sig > 0 else 0.0,
            "err_share": float(err[lo:hi].sum() / tot_err) if tot_err > 0 else 0.0,
            "target_share": float(sig_share_ref[lo:hi].sum()),
            "median_R2": float(r2e[fin].median()) if bool(fin.any()) else None,
            "frac_R2_le_0": float((r2e[fin] <= 0.0).double().mean()) if bool(fin.any()) else None,
            "n_nonfinite": int((~fin).sum()),
            "median_R2_vs0": float(r2e0[torch.isfinite(r2e0)].median())
            if bool(torch.isfinite(r2e0).any()) else None,
            "band_R2": (1.0 - float(err[lo:hi].sum()) / band_sig) if band_sig > 0 else None,
        }

    bands, prev = {}, D
    for q in Q_LIST:                       # кольца: от самых толстых к более тонким
        lo = edges[f"q{q}"]
        bands[f"ring_q{q}"] = band(lo, prev)
        prev = lo
    bands[f"thin_below_q{Q_LIST[-1]}"] = {
        **band(0, prev),
        "dmap_share": float(dmap[:prev].sum() / dmap.sum()) if float(dmap.sum()) > 0 else 0.0,
    }
    o_err = torch.argsort(err, descending=True)
    top = 32
    out = {
        "lam_abs": d["lam_abs"], "sig_identity_rel": d["sig_identity_rel"],
        "eff_rank_entropy": float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum())),
        "PR_g": float(g.sum() ** 2 / (g ** 2).sum()),
        "R2_global": float(1.0 - tot_err / tot_sig) if tot_sig > 0 else float("nan"),
        "R2_global_vs0": float(1.0 - tot_err / err0_tot),
        "bands": bands,
        "err_top32_share": float(err[o_err[:top]].sum() / tot_err) if tot_err > 0 else float("nan"),
        "err_top32_are_top32_g": int(sum(1 for k in o_err[:top].tolist()
                                         if k >= D - top)),
    }
    return out, edges


def main() -> int:
    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tr = M.Trackio(f"exp113_e16s_sb5_h1_thin_{REVISION}", {
        "device": "cpu", "model": "Qwen3.5-0.8B", "log": "logs/E16s/e16s_sb5_h1_thin_r1.log",
        "revision": REVISION, "script_sha": script_sha, "seed": 0, "store": STORE,
        "md5": sha256(STORE)[:16], "layers": list(LAYERS), "k_folds": K_FOLDS,
        "lams": list(LAMS), "started_at": datetime.now().isoformat(),
    })
    try:
        st = torch.load(STORE, map_location="cpu", mmap=True)
        assert tuple(st["h_F"].shape[:2]) == (25, 30748), tuple(st["h_F"].shape)
        assert float(st["h_F"].shape[2]) == 1024.0
        folds = M.kfold(M.doc_slices(st["T_d"]), K_FOLDS)
        rep = {"kind": "diagnostic_no_verdict", "store": STORE, "store_sha256": sha256(STORE),
               "script_sha": script_sha, "revision": REVISION, "layers": list(LAYERS),
               "k_folds": K_FOLDS, "lams": list(LAMS), "q_list": list(Q_LIST),
               "rule": "TZ_E16S_SB5I §3.5 H1/H2, доки §3.5(a)-(c)", "per_layer": {}}
        for l in LAYERS:
            tr.stage(f"layer{l}")
            hF, hQ = st["h_F"][l], st["h_Q"][l]
            for lam in LAMS:
                t = time.time()
                d = per_direction(hF, hQ, folds, lam)
                s, edges = summarize(d)
                rep["per_layer"][f"L{l}_lam{lam}"] = s
                th, tn = s["bands"]["ring_q0.95"], s["bands"][f"thin_below_q{Q_LIST[-1]}"]
                print(f"L{l} λ_rel={lam:<5} λ_abs={s['lam_abs']:.3e} R²glob={s['R2_global']:.4f} "
                      f"eff.rank={s['eff_rank_entropy']:.1f} PR={s['PR_g']:.1f} "
                      f"toжд.sig={s['sig_identity_rel']:.1e} | толстые(q.95..1): "
                      f"sig={th['sig_share']:.3f} err={th['err_share']:.3f} "
                      f"medR²={th['median_R2']:.3f} | тонкие(<q.95): sig={tn['sig_share']:.3f} "
                      f"err={tn['err_share']:.3f} medR²={tn['median_R2']:.3f} "
                      f"R²≤0:{tn['frac_R2_le_0']:.2f} Δ-энергия={tn['dmap_share']:.3f} "
                      f"| err_top32_share={s['err_top32_share']:.3f} "
                      f"({time.time()-t:.0f}s)", flush=True)
        rep["duration_s"] = round(time.time() - t0, 1)
        rep["finished_at"] = datetime.now().isoformat()
        rep["status"] = "ok"
        dump_json_atomic(rep, OUT)
        tr.finish({"status": "ok", "out": str(OUT)})
        print(f"ARTIFACT {OUT} sha={sha256(str(OUT))[:16]} t={rep['duration_s']}s")
        print(MARKER, flush=True)
        return 0
    except BaseException as e:                      # noqa: BLE001 — trackio обязан узнать о краше
        tr.finish({"status": "crash", "error": f"{type(e).__name__}: {e}"})
        raise


if __name__ == "__main__":
    sys.exit(main())
