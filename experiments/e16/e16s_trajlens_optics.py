# -*- coding: utf-8 -*-
"""ОПТИКА-3 — прибор после внешнего ревью R1 (все три файла) и поправки оператора.

Что исправлено относительно оптики-2 (/tmp/tlj_optics2.py, sha 0f6a971ca53b…) по пунктам
диспозиции docs/dynamic/SB8_LENS_REVIEWS_DISPOSITION_R1.md:

  1. ДВОЙНАЯ НОРМА ВЕРХНЕГО СЛОЯ СНЯТА (normdock B). capture_outputs(tie_last_hidden_states=True)
     ⇒ hs[24] = выход финальной нормы, вход final_norm в кортеж не попадает; значит для hs[L]
     потребитель — input_layernorm блока L, и только он. Прежний текст «вход final_norm — hs[24]»
     ОТЗЫВАЕТСЯ (он противоречил нашим же комментариям e16s_qp_inj3.py:148, e16s_replay.py:401).
  2. ТРАЕКТОРНЫЕ МЕТРИКИ ИСКЛЮЧЕНЫ из α-калибровки и из счёта «сколько метрик видит»: смесь для
     них не определена, и в оптике-2 их cal.t был тождественно равен t4 (mixv оставался нулём).
  3. ПОЛ (фоновый уровень) считается ДЛЯ КАЖДОГО ПЛЕЧА своим even/odd расщеплением сидов, а не
     только для FP: если Q4 шумит сильнее FP, знаменатель на FP оптимистичен.
  4. ПОЛЕ Переименовано: floor_ratio = (средний эффект)/(уровень фона). Это НЕ SNR и не «шум vs
     эффект»: мощность парного теста — это t, фон отвечает на другой вопрос («видно ли без
     парной привязки»).
  5. ratio_sig = null при |mean Q8| < 2·se (деление на почти нулевой базис давало 257.0).
  6. НОВЫЙ КАНАЛ D_dose — проекция на ось дозы, у которой НУЛЬ ТОЧНЫЙ, а не статистический:
         w = Σ_i (μ_i(Q4) − μ_i(Q8))  (ось оценивается по двум дозам в пространстве метрики)
         D_i(arm) = (μ_i(arm) − μ_i(FP)) · w
     При arm ≡ FP это 0 ТОЖДЕСТВЕННО (вычитать нечего), поэтому «пол» канала не нужен вовсе, а
     отношение D(Q4)/D(Q8) сравнимо с отношением доз напрямую — это и есть честный тест
     «дозиметр ли прибор», которого в оптике-2 не было (там был только суб-линейный отклик меры).
  7. Лесенка чувствительности ДВИНУТА ВНИЗ: α ∈ {0.01, 0.02, 0.05, 0.10, 0.25}. Семантика
     alpha_ok — SANITY-ЧЕК («видит ли прибор правку такого размера»), а не критерий выбора
     прибора; приборы ранжирует контраст доз. (Поправка оператора 15.12; в оптике-2 я судил
     sanity-чек его различающей силой — формулировка отозвана в диспозиции §0.)

Единица наблюдения — промпт; сиды внутри промпта не независимы. Пик памяти: три бандла
float32 по ~(256·32·5·1024) = 0.17 ГБ каждый + представления ⇒ оценка 3.5 ГБ, гейт по avail.
"""
import hashlib
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/survivor/work/prism/experiments/e16")
sys.path.insert(0, "/home/survivor/work/prism/tools")
from artifact_io import dump_json_atomic  # noqa: E402
from e16s_trajlens_metrics import (BUNDLE_DIR, bures_w2, chamfer,  # noqa: E402
                                   maxT_wild, mmd_lin, paired,
                                   to_rms_sphere, to_sphere)

ROOT = Path("/home/survivor/work/prism")
K, H = 8, 32
LAYERS = (4, 12, 23)
SAVED = (4, 8, 12, 18, 23)              # слой -> индекс в Saving-оси бандла
ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.25)
DOSE = {"Q8": 0.0068474983054317975, "Q4": 0.12412362151857569}
DOSE_RATIO = DOSE["Q4"] / DOSE["Q8"]
WU_K = 64
SPACES = ("sph", "rms")
DIST = ("dmean", "mmd_lin", "chamfer", "bures")
PEAK_GB = 3.5
MIN_AVAIL = 10.0
OUT = str(ROOT / "results/E16s/sb8_trajlens_optics3.json")
T0 = time.time()


def _log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def d_mean(A, B):
    return float(((np.asarray(A).mean(0) - np.asarray(B).mean(0)) ** 2).sum())


def qwen_rmsnorm(X, gamma, eps=1e-6):
    g = np.asarray(gamma, dtype=np.float64)
    assert g.min() > 0.0, f"γ_eff=1+w обязан быть >0, min={g.min():+.4f}"
    return to_rms_sphere(X, g, eps=eps)


def prep(X, gamma, vh):
    """Представления метрических пространств. ВАЖНО: γ = ТОЛЬКО input_layernorm блока-потребителя
    (двойная норма с final_norm снята — п.1 шапки)."""
    out = {"sph": to_sphere(X), "rms": qwen_rmsnorm(X, gamma)}
    if vh is not None:
        out["wu64"] = out["rms"] @ vh.T
    return out


def dists(pa, pb, spaces):
    o = {}
    for sp in spaces:
        A, B = pa[sp], pb[sp]
        o[f"{sp}_dmean"] = d_mean(A, B)
        o[f"{sp}_mmd_lin"] = mmd_lin(A, B)
        o[f"{sp}_chamfer"] = chamfer(A, B, cap=256)
        o[f"{sp}_bures"] = bures_w2(A, B)
    return o


def mix(pt, pf, alpha, spaces):
    """mix = (1-α)·плечо + α·эталон; α — доля чистого FP, т.е. «насколько отремонтировали»."""
    return {sp: (1.0 - alpha) * pt[sp] + alpha * pf[sp] for sp in spaces}


def load_gammas(layers, k_wu):
    """γ и базис — из ОДНОГО источника: /data/tlj_bundles/tlj_basis.npz (его построил
    e16s_trajlens_basis.py, гейты: ортонормировальность 1.17e-15, премисса G=WᵗW 2.09e-07).

    Чтение чекпоинта здесь НЕ нужно (первая версия звала safetensors и упала на имени файла:
    чекпоинт лежит в model.safetensors-00001-of-00001.safetensors). Второй источник истины
    для тех же векторов — это лишний канал расхождения, п.9.
    """
    gz = np.load("/data/tlj_bundles/tlj_basis.npz")
    need = [f"in_ln_{L}" for L in layers] + ["w_u_vh"]
    miss = [k for k in need if k not in gz.files]
    assert not miss, f"в tlj_basis.npz нет ключей {miss} — перепустите e16s_trajlens_basis.py"
    gam = {L: 1.0 + np.asarray(gz[f"in_ln_{L}"], dtype=np.float64) for L in layers}
    vh = np.asarray(gz["w_u_vh"], dtype=np.float64)[:k_wu]
    return gam, vh, gz


def clouds(bundle, gam, vh_by_layer):
    """(n_prompts, ...) представления: облако = (seed, t>=1) одного промпта в одном слое."""
    h = np.asarray(bundle["h"], dtype=np.float64)          # (rows, H, n_saved, d)
    n_rows, Hh, n_sv, d = h.shape
    n_p = n_rows // K
    assert Hh == H and n_sv == len(SAVED), (h.shape, SAVED)
    out = {}
    for L in LAYERS:
        li = SAVED.index(L)
        g = gam[L]
        vh = vh_by_layer.get(L)
        per = []
        for pi in range(n_p):
            blk = h[pi * K:(pi + 1) * K, 1:, li, :]        # t=0 выброшен (он идентичен по сидам)
            per.append([prep(blk[si], g, vh) for si in range(K)])
        out[L] = per
    return out, n_p


def means_of(pts, spaces):
    """Центр масс облака промпта в каждом пространстве — ПО ВСЕМ ТОЧКАМ (сиды × t).

    Первая версия звала np.mean(список_по_сидам, axis=0) и получала (H-1, d): усреднение
    шло по сидам, а временна ось оставалась — канал D_dose тогда падал с mismatch форм
    (поймано ДО чисел, на первом же обращении). Здесь те же точки, что видит dists:
    сначала склейка prep_cloud, потом среднее по строкам.
    """
    cld = prep_cloud(pts, spaces)
    return {sp: cld[sp].mean(axis=0) for sp in spaces}


def split_floor(pts, spaces):
    """Фон ПЛЕЧА: even/odd расщепление сидов внутри промпта, в тех же пространствах."""
    ev = [pts[s] for s in range(0, K, 2)]
    od = [pts[s] for s in range(1, K, 2)]
    return dists(prep_cloud(ev, spaces), prep_cloud(od, spaces), spaces)


def prep_cloud(halves, spaces):
    """Слить половины в одно облако (каждая половина — список сидов по dict-представлениям)."""
    return {sp: np.concatenate([p[sp] for p in halves], axis=0) for sp in spaces}


# ------------------------------------------------------------- гейты известного ответа
def gates():
    """Падает ДО данных. Только тождества и сконструированные ответы (п.11d)."""
    rng = np.random.default_rng(20261215)
    g = {}
    # G1: α-тождество для чистого средне-смещения: d_mean(FP, mix(α)) = (1-α)²·d_mean(FP, Q4)
    A = rng.normal(size=(60, 24))
    B = A + rng.normal(scale=0.4, size=(60, 24)) + 0.7
    d0 = d_mean(A, B)
    rel = max(abs(d_mean(A, (1 - a) * B + a * A) - (1 - a) ** 2 * d0) / max(d0, 1e-30)
              for a in ALPHAS)
    g["G1_alpha_identity_dmean"] = {"rel_max": rel, "pass": rel < 1e-10}
    assert rel < 1e-10, f"G1 α-тождество не сошлось: rel={rel:.2e}"

    # G2: нетождественность канала D_dose — дозиметрический известный ответ.
    # Конструкция: μ_FP=0, μ_Q8 = s·v, μ_Q4 = 18.13·s·v при ОДИНАКОВОЙ ковариации; шум сидов
    # добавлен. Тогда D(Q4)/D(Q8) обязан быть ≈ 18.13, а D(FP) ≡ 0 ТОЧНО.
    n, dd = 40, 16
    v = rng.normal(size=dd)
    v /= np.linalg.norm(v)
    s = 0.35
    mu8 = s * v
    mu4 = DOSE_RATIO * mu8
    P8 = rng.normal(size=(n, dd)) * 0.25 + mu8
    P4 = rng.normal(size=(n, dd)) * 0.25 + mu4
    PF = rng.normal(size=(n, dd)) * 0.25
    w = (P4.mean(0) - P8.mean(0))
    w /= max(np.linalg.norm(w), 1e-30)
    D4 = (P4.mean(0) - PF.mean(0)) @ w
    D8 = (P8.mean(0) - PF.mean(0)) @ w
    Dself = (PF.mean(0) - PF.mean(0)) @ w
    ratio = D4 / D8
    g["G2_dose_channel_recovers_dose"] = {"dose_ratio": DOSE_RATIO, "measured": float(ratio),
                                          "rel_err": abs(ratio - DOSE_RATIO) / DOSE_RATIO,
                                          "D_self": float(Dself)}
    assert abs(ratio - DOSE_RATIO) / DOSE_RATIO < 0.05, f"G2 канал не восстановил дозу: {ratio:.3f}"
    assert Dself == 0.0, "G2 самоконтроль канала не нулевой"

    # G3: пол плеча обязан быть ~0 на одинаковых данных и расти при сдвиге (не пустой гейт)
    X = rng.normal(size=(120, 8))
    f0 = d_mean(X[:60], X[60:])
    f1 = d_mean(X[:60] + 1.0, X[60:])
    g["G3_floor_scale"] = {"floor_same_law": float(f0), "floor_shifted": float(f1),
                           "ratio": float(f1 / max(f0, 1e-30))}
    assert f1 > 20 * max(f0, 1e-30), "G3 фон не различает сдвиг — гейт пустой"

    # G4: max-T поправленные p обязаны лежать в (0,1] и быть монотонны по t
    Dm = rng.normal(size=(30, 4))
    Dm[:, 0] += 2.0
    p = maxT_wild(Dm, B_boot=600)
    g["G4_maxT_sane"] = {"p": [float(x) for x in p], "pass": bool(p.shape == (4,) and (p > 0).all()
                              and (p <= 1.0).all() and p[0] == p.min())}
    assert g["G4_maxT_sane"]["pass"], f"G4 max-T ведёт себя странно: {p}"
    bad = [k for k, vv in g.items() if not vv.get("pass", True)]
    assert not bad, f"GATES FAILED: {bad}"
    _log(f"гейты известного ответа: {len(g)}/{len(g)} зелёные")
    return g


def avail_gb():
    """MemAvailable из /proc (без psutil: он на стенде не обязан быть, а молчать гейт не вправе)."""
    for line in open("/proc/meminfo", encoding="ascii"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    raise RuntimeError("MemAvailable не найден в /proc/meminfo")


def main():
    av = avail_gb()
    assert av > PEAK_GB + MIN_AVAIL, f"avail={av:.1f}G мало для пика ~{PEAK_GB:.1f}G (п.13)"
    g = gates()
    gam, vh64, sd = load_gammas(LAYERS, WU_K)
    _log(f"γ из tlj_basis.npz (=1+w; построен из чекпоинта базисом): {[(L, float(gam[L].mean()), float(gam[L].min())) for L in LAYERS]} "
         f"(γ=1+w, двойная норма снята)")
    z = {a: np.load(BUNDLE_DIR / f"tlj_disc_{a}.npz") for a in ("FP", "Q8", "Q4")}
    # гейт порядка строк: t=0 обязан совпадать по СИДАМ одного промпта (детерминированный prefill),
    # а на t=1 сиды обязаны уже разойтись (иначе «расщепление по сидам» — пустая операция)
    h0 = z["FP"]["h"]
    n_p0 = h0.shape[0] // K
    hs = h0.reshape(n_p0, K, h0.shape[1], h0.shape[2], h0.shape[3])
    d_pre = float(np.abs(hs[:, :, 0] - hs[:, :1, 0]).max())
    d_st1 = float(np.abs(hs[:, :, 1] - hs[:, :1, 1]).max())
    _log(f"гейт порядка строк: max|Δh| по сидам на t=0 = {d_pre:.3e} (ожидаем 0), "
         f"на t=1 = {d_st1:.3e} (ожидаем >0)")
    assert d_pre < 1e-5 and d_st1 > 1e-3, (
        f"гейт порядка строк не прошёл: t0={d_pre:.2e} (нужно <1e-5), t1={d_st1:.2e} (нужно >1e-3)")

    rep = {}
    for a in ("FP", "Q8", "Q4"):
        rep[a], n_p = clouds(z[a], gam, {LAYERS[-1]: vh64})
        _log(f"{a}: {n_p} промптов × {len(LAYERS)} слоёв")
    keys = [f"{sp}_{m}" for sp in SPACES for m in DIST] + ["wu64_" + m for m in DIST]
    DIFF = {}                     # (layer, metric) -> попопные разности Q4−Q8 для max-T по семье
    FAM = []                      # порядок столбцов семьи (общий для всех слоёв)
    rows, dose_rows, cal_counts = [], [], {al: 0 for al in ALPHAS}
    cal_total = 0
    for L in LAYERS:
        sp_here = SPACES + (("wu64",) if L == LAYERS[-1] else ())
        keys_here = [k for k in keys if k.split("_")[0] in sp_here]
        # ось дозы w по каждому пространству — по ПОПРОМПТНЫМ средним (потом проекция)
        mu = {a: [means_of(rep[a][L][i], sp_here) for i in range(n_p)] for a in ("FP", "Q8", "Q4")}
        wax = {}
        for sp in sp_here:
            wv = np.mean([mu["Q4"][i][sp] - mu["Q8"][i][sp] for i in range(n_p)], axis=0)
            wax[sp] = wv / max(float(np.linalg.norm(wv)), 1e-30)
        # D_dose по промптам
        Dd = {a: np.array([[float((mu[a][i][sp] - mu["FP"][i][sp]) @ wax[sp]) for sp in sp_here]
                           for i in range(n_p)]) for a in ("Q8", "Q4")}
        for j, sp in enumerate(sp_here):
            dif = Dd["Q4"][:, j] - Dd["Q8"][:, j]
            t48 = paired(dif)["t"]
            s4, s8 = Dd["Q4"][:, j].mean(), Dd["Q8"][:, j].mean()
            se4 = Dd["Q4"][:, j].std(ddof=1) / math.sqrt(n_p)
            stD8 = paired(Dd["Q8"][:, j])
            dose_rows.append({"layer": L, "space": sp, "D_Q4": float(s4), "D_Q8": float(s8),
                              "t_D_Q8": stD8["t"], "se_D_Q8": stD8["se"],
                              "ratio": float(s4 / s8) if abs(s8) > 1e-12 else None,
                              "ratio_vs_dose": float((s4 / s8) / DOSE_RATIO) if abs(s8) > 1e-12 else None,
                              "t48": float(t48), "se_Q4": float(se4),
                              "rel_prec_Q4": float(se4 / abs(s4)) if abs(s4) > 1e-12 else None})
        V = {a: {k: np.zeros(n_p) for k in keys_here} for a in ("FP", "Q8", "Q4")}
        F = {a: {k: np.zeros(n_p) for k in keys_here} for a in ("FP", "Q8", "Q4")}
        # α-лесенка: СТОЛЬКО же ключей, сколько дистанционных метрик (траекторных здесь нет
        # вовсе — для них смесь не определена, и в оптике-2 их cal был тождественно t4)
        CAL = {al: {k: np.zeros(n_p) for k in keys_here} for al in ALPHAS}
        for i in range(n_p):
            cFP = prep_cloud(rep["FP"][L][i], sp_here)
            di = dists(prep_cloud(rep["Q8"][L][i], sp_here), cFP, sp_here)
            di4 = dists(prep_cloud(rep["Q4"][L][i], sp_here), cFP, sp_here)
            for a, src in (("Q8", di), ("Q4", di4)):
                for k in keys_here:
                    V[a][k][i] = src[k]
            for a in ("FP", "Q8", "Q4"):
                fl = split_floor(rep[a][L][i], sp_here)
                for k in keys_here:
                    F[a][k][i] = fl[k]
            # смеси строятся ИЗ УЖЕ ГОТОВЫХ представлений плеча и эталона (не из бандла заново)
            p4 = prep_cloud(rep["Q4"][L][i], sp_here)
            for al in ALPHAS:
                da = dists(mix(p4, cFP, al, sp_here), cFP, sp_here)
                for k in keys_here:
                    CAL[al][k][i] = di4[k] - da[k]
        for k in keys_here:
            DIFF[(L, k)] = V["Q4"][k] - V["Q8"][k]
            FAM.append((L, k))
        for k in keys_here:
            st8, st4 = paired(V["Q8"][k]), paired(V["Q4"][k])
            st48 = paired(V["Q4"][k] - V["Q8"][k])
            se8 = float(V["Q8"][k].std(ddof=1) / math.sqrt(n_p))
            floors = {a: float(np.mean(F[a][k])) for a in ("FP", "Q8", "Q4")}
            fl_max = max(floors.values())
            rows.append({"layer": L, "metric": k,
                         "t8": st8["t"], "t4": st4["t"], "t48": st48["t"],
                         "dz48": st48["t"] / math.sqrt(n_p),
                         "mean8": float(V["Q8"][k].mean()), "mean4": float(V["Q4"][k].mean()),
                         "se8": se8, "floor": floors, "floor_max": fl_max,
                         "floor_ratio": (float(V["Q4"][k].mean() - V["Q8"][k].mean()) / fl_max
                                         if fl_max > 1e-30 else None),
                         "ratio_sig": (float(abs(V["Q4"][k].mean()) / abs(V["Q8"][k].mean()))
                                       if abs(V["Q8"][k].mean()) > 2 * se8 else None)})
        cal_total += len(keys_here)
        for al in ALPHAS:
            cnt = 0
            for k in keys_here:
                gain = CAL[al][k]
                st_g = paired(gain)
                tt, mg = st_g["t"], st_g["mean"]
                npos = int((gain > 0).sum())
                # КРИТЕРИЙ ЧУВСТВИТЕЛЬНОСТИ — АБСОЛЮТНЫЙ, а не t: попарный t масштабнно-
                # инвариантен (замер 15.12: 28/28 метрик проходили «t>3» при α вплоть до 0.01,
                # потому что при α→0 разброс прироста уменьшается вместе с самим приростом).
                # Прибор «видит правку размера α» только если средний прирост превосходит
                # СОБСТВЕННЫЙ фоновый уровень плеча (тот же масштаб, та же единица).
                fl_k = float(np.mean(F["Q4"][k]))
                sens = mg / fl_k if fl_k > 1e-30 else float("nan")
                ok = bool(sens > 1.0 and npos >= 0.75 * n_p)
                cnt += ok
                for r in rows:
                    if r["layer"] == L and r["metric"] == k:
                        r.setdefault("cal", {})[f"a{al}"] = {"t": float(tt), "mean_gain": float(mg),
                                                             "floor_Q4": fl_k, "sens_abs": float(sens),
                                                             "n_pos": npos, "sanity_ok": ok}
            cal_counts[al] += cnt
    # max-T (Westfall–Young) по ВСЕЙ семье слой×метрика на контрасте доз
    # B=4000 дало p=1/(B+1) у ВСЕХ 28 метрик (замер: 28/28 на полу) — это нижняя граница
    # оценщика, а не число. B=40000 стоит секунды (векторизовано внутри maxT_wild) и
    # опускает пол до 2.5e-05; совпадение с полом по-прежнему честно помечается.
    B_BOOT = 40000
    Dmat = np.column_stack([DIFF[key] for key in FAM])
    pmax = maxT_wild(Dmat, B_boot=B_BOOT)
    for (L, k), pv in zip(FAM, pmax):
        for r in rows:
            if r["layer"] == L and r["metric"] == k:
                r["p_maxT"] = float(pv)
                r["p_at_floor"] = bool(abs(float(pv) - 1.0 / (B_BOOT + 1)) < 1e-12)
    _log(f"max-T по семье из {len(FAM)} метрик (B={B_BOOT}): доля на полу оценщика "
         f"{sum(1 for r in rows if r.get('p_at_floor')) / len(rows):.2f}")
    rows.sort(key=lambda r: -abs(r["t48"]))
    art = {"kind": "sb8_trajlens_optics3", "N": int(n_p), "layers": list(LAYERS),
           "spaces": list(SPACES) + ["wu64(top)"], "alphas": list(ALPHAS),
           "dose_ratio": DOSE_RATIO, "gates": g, "rows": rows, "dose_rows": dose_rows,
           "sanity_counts": {str(k): v for k, v in cal_counts.items()},
           "sanity_total": cal_total,
           "note": ("alpha_ok = АБСОЛЮТНЫЙ sanity-чек «средний прирост > фонового уровня плеча» "
                    "(прежний t>3 не годится: t масштабнно-инвариантен). Приборы ранжирует "
                    "контраст доз dz48/t48; количественную дозу проверяет канал D_dose"),
           # путь относительный от корня — иначе G7 даёт P2_SCRIPT_OUTSIDE_REPO
           "meta": {"script": str(Path(__file__).resolve().relative_to(ROOT)),
                    "script_sha": hashlib.sha256((ROOT / str(Path(__file__).resolve().relative_to(ROOT))).read_bytes()).hexdigest(),
                    "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                                 capture_output=True, text=True).stdout.strip() or None},
           "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3)}
    dump_json_atomic(art, OUT)
    print(f"\n{'слой':>4} {'метрика':>16} {'t48':>7} {'dz':>6} {'floor_ratio':>11} {'|Q4|/|Q8|':>9}")
    for r in rows[:10]:
        fr = f"{r['floor_ratio']:.2f}" if r["floor_ratio"] is not None else "  –"
        rs = f"{r['ratio_sig']:.2f}" if r["ratio_sig"] is not None else "  –"
        print(f"{r['layer']:>4} {r['metric']:>16} {r['t48']:>7.2f} {r['dz48']:>6.2f} {fr:>11} {rs:>9}")
    print("\nD_dose (точное ноль под H0; ratio_vs_dose=1.00 значит дозиметр):")
    for r in dose_rows:
        rv = f"{r['ratio_vs_dose']:.3f}" if r["ratio_vs_dose"] is not None else "  –"
        print(f"  L{r['layer']:>2} {r['space']:>5}: D_Q4={r['D_Q4']:.4f} D_Q8={r['D_Q8']:.4f} "
              f"D_Q4/D_Q8={r['ratio'] if r['ratio'] else float('nan'):.2f} "
              f"(норма на отношение доз={rv}) t48={r['t48']:.2f}")
    print("\nsanity (видит правку): " + ", ".join(f"α={a}: {cal_counts[a]}/{cal_total}"
                                                  for a in ALPHAS))
    print(f"записано {OUT}; elapsed={time.time()-T0:.0f} с")
    print("OPTICS3_DONE")


if __name__ == "__main__":
    main()
