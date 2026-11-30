"""E-39m K1 — GPTQ per-носительная калибровка (Kaggle T4, ранбук-позиция 4).

Вопрос (ранбук E-39m-остаток): «съедается ли» порядок урона носителей (ΔPPL после PTQ)
при per-носительной калибровке GPTQ? E-39m (общая калибровка от базовой модели) дал
4 бит g128: base +0.92 % < flat +1.46 % < cheat +2.69 % — flat_neutral (конъюнкция
GATE=0.5pp не выполнена), но flat/cheat квантовались Гессианом базовой модели —
заведомо не-оптимальным для себя. Per-носительная калибровка — контроль:
  порядок base < flat < cheat сохранён  -> flat_neutral_confirmed
  flat <= base                           -> calib_eats_effect
  иначе                                  -> order_disrupted
Вердикт-правило ПРЕ-РЕГ (TZ_KAGGLE_K1 §1): фиксировано до вида чисел, не правится.

Дизайн:
  Носители: base (оригинальный W_lm), floor_pearson, cheat (из фазы train E-39m,
  self-reference `e-39m-flat-carrier-vs-ptq`). floor_pairwise НЕ входит (PPL 1090 —
  сломанный носитель, вне scope ранбука).
  Калибровка: ТО ЖЕ C4 skip 8192, 128 док × 128 ток (вербатим calib_activations), но
  активации снимаются ПОСЛЕ подстановки W носителя в tied-матрицу (ранбук: «X снимается
  после загрузки носителя»).
  Режимы: g128_b4 (4 бит) — основной (режим E-39m), g128_b3 (3 бит) — рядом.
  PPL: C4 holdout skip 4096, 32×128, парный bootstrap (дословно E-39m).
  delta_vs_common: ΔPPL пер-носительный − ΔPPL общая (константы из store
  `results/exp39m/exp39m_flat_ptq_quant.json`, provenance — sha256 store в artifact).

STOP-гейты (TZ §1.1): якоря κ' E-39d — base 0.015923 (±3e-4), floor_pearson 0.009324
(±1e-4), cheat 0.004436 (±1e-4); несходится → VOID (носители сломаны). Носителей нет в
self-reference → VOID (не тренировать заново — вне K1-бюджета).

Запуск: локально `--phase smoke` (проверка трубки), на Kaggle `--phase all`
(~1–1.5 ч T4, TZ §5).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import torch

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
for _p in ("/kaggle/input/prism-exp-code",
           "/kaggle/input/datasets/voroninmichael/prism-exp-code",
           "/kaggle/input/prism-exp-code/prism",
           "/kaggle/input/datasets/voroninmichael/prism-exp-code/prism"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# exp39m_flat_ptq инлайнится в ядро до этого файла (build_kernel --extra-local),
# поэтому отсюда — `from ... import` (в ядре строка стирается, имена — глобалы).
from exp39m_flat_ptq import (              # noqa: E402
    build_context, _load_carrier, calib_activations, ppl_docs_of, ppl_from,
    kappa_of, _rel_pct, _boot_ci, REGIMES, C4_CAL_SKIP, N_CAL, S_CAL,
    DAMP_FRAC, DEV, PPL_DOCS, PPL_BASE_ANCHOR, OUT_DIR,
)
import exp39d_l23_training as d39          # noqa: E402
from exp39f_full_tied import _quantize_gptq  # noqa: E402

# --- якоря и константы (источники: store E-39m rec-значения; TZ K1 §1.1) ---
ANCHORS = {
    "base": (0.015923, 3e-4),
    "floor_pearson": (0.009324, 1e-4),
    "cheat": (0.004436, 1e-4),
}
CARRIERS_K1 = ("base", "floor_pearson", "cheat")   # floor_pairwise вне scope (PPL 1090)
# ΔPPL (inc_pct) ОБЩЕЙ калибровки из store results/exp39m/exp39m_flat_ptq_quant.json
# (закоммичен, sha256 = STORE_SHA; числа — carriers.*.regimes.*.inc_pct, сверено json.load'ом
# при подготовке TZ)
STORE_SHA = "dc7d5b7f1ef0f75fee464e3c8c68ac59289a7ed924db6db354f2d7e31fea800a"
COMMON_INC = {
    "g128_b4": {"base": 0.9244, "floor_pearson": 1.4577, "cheat": 2.6921},
    "g128_b3": {"base": 7.4844, "floor_pearson": 7.3811, "cheat": 7.0448},
}


def _find_carrier(name: str) -> str | None:
    """Файл носителя: локальный OUT_DIR или kernel-source mount (Kaggle self-ref).

    Прецедент E-38e: выход ядра e-39m смонтирован в /kaggle/input как kernel_source;
    локально — results/exp39m_carrier_<name>.pt.
    """
    local = os.path.join(OUT_DIR, f"exp39m_carrier_{name}.pt")
    if os.path.exists(local):
        return local
    hits = glob.glob(f"/kaggle/input/**/exp39m_carrier_{name}.pt", recursive=True)
    return hits[0] if hits else None


def _load_carrier_k1(ctx, name: str):
    """Как `_load_carrier` (распаковка blob), но путь — `_find_carrier` (mount-aware)."""
    p = _find_carrier(name)
    if p is None:
        return None
    blob = torch.load(p, map_location="cpu", weights_only=False)
    W_rows = blob["W_rows"].to(DEV)
    W = ctx["W_lm"].clone()
    W[ctx["tok_ids"]] = W_rows
    nll = blob.get("nll_fp")
    ntok = blob.get("ntok")
    nll_fp = None if nll is None else np.asarray(nll, np.float64)
    nt_fp = None if (nll is None or ntok is None) else np.asarray(ntok, np.int64)
    return W, W_rows, blob["rec"], nll_fp, nt_fp, p


def calib_activations_with_W(ctx, W: torch.Tensor, tag: str) -> torch.Tensor:
    """Hessian-активации с подстановкой W в tied-матрицу (per-носительная калибровка).

    Вербатим `calib_activations` (C4 skip 8192, 128 док × 128 ток, пост-norm
    last_hidden_state), но forward идёт с W носителя (emb + lm_head — одна память).
    Для W = базового W_lm совпадает с общей калибровкой E-39m.
    """
    from transformers import AutoTokenizer
    model = ctx["model"]
    tok = AutoTokenizer.from_pretrained(d39.MODEL)
    ids, attn = d39._c4_docs(N_CAL, S_CAL, tok, skip=C4_CAL_SKIP)
    ids, attn = ids.to(DEV), attn.to(DEV)
    emb = model.get_input_embeddings().weight
    lm_head = model.lm_head.weight
    saved = emb.data.clone()
    assert torch.equal(saved, lm_head.data), "tied-матрица уже разделена — протокол сломан"
    emb.data.copy_(W.to(emb.dtype))
    lm_head.data.copy_(W.to(lm_head.dtype))
    caps = []
    text = model.model
    try:
        with torch.no_grad():
            for c0 in range(0, N_CAL, 8):
                c1 = min(c0 + 8, N_CAL)
                o = text(input_ids=ids[c0:c1], attention_mask=attn[c0:c1])
                caps.append(o.last_hidden_state[attn[c0:c1] > 0].float())
                del o
                print(f"  calib({tag}) {c1}/{N_CAL}", flush=True)
    finally:
        emb.data.copy_(saved)
        lm_head.data.copy_(saved)
        assert torch.equal(emb.data, ctx["W_lm"].to(emb.dtype)), "restore не сработал"
    X = torch.cat(caps, dim=0)
    del caps
    return X


def _order_verdict(inc: dict) -> tuple[str, dict]:
    """Пре-рег-вердикт (TZ §1.2) по ΔPPL (inc_pct) г128_b4.

    inc — {носитель: inc_pct}. Порядок base < flat < cheat (все различия > 0) →
    flat_neutral_confirmed; flat <= base → calib_eats_effect; иначе order_disrupted.
    """
    b, f, c = inc["base"], inc["floor_pearson"], inc["cheat"]
    if b < f < c:
        v = "flat_neutral_confirmed"
    elif f <= b:
        v = "calib_eats_effect"
    else:
        v = "order_disrupted"
    return v, {"base": b, "floor_pearson": f, "cheat": c,
               "flat_minus_base_pp": f - b, "cheat_minus_flat_pp": c - f}


def run_per_carrier(ctx, out_path: str) -> dict:
    t0 = time.time()
    print(f"[pcc] STARTED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')}", flush=True)

    # --- sanity (STOP-гейт TZ §1.1) ---
    base_rows = ctx["W_lm"][ctx["tok_ids"]].clone()
    k_base = kappa_of(ctx, base_rows)
    nll_base, ntok = ppl_docs_of(ctx, None)
    ppl_base = ppl_from(nll_base, ntok)
    sanity = {"base": {"kappa": k_base,
                       "anchor": ANCHORS["base"][0], "tol": ANCHORS["base"][1],
                       "pass": bool(abs(k_base - ANCHORS["base"][0]) < ANCHORS["base"][1]),
                       "ppl_base": ppl_base}}
    assert sanity["base"]["pass"], f"база ≠ якорю E-39d: κ'={k_base:.6f}"
    assert abs(ppl_from(nll_base, ntok, first=d39.N_DOCS_PPL) - PPL_BASE_ANCHOR) < 0.02, \
        f"PPL-шкала ≠ E-39d: {ppl_from(nll_base, ntok, first=d39.N_DOCS_PPL):.4f}"
    print(f"[pcc] база: κ'={k_base:.6f} PPL={ppl_base:.4f} (якорь OK)", flush=True)

    items = {"base": (ctx["W_lm"].clone(), base_rows,
                      {"kappa": k_base, "corr_f": 1.0}, nll_base, ntok,
                      "<base W_lm>")}
    for name in ("floor_pearson", "cheat"):
        got = _load_carrier_k1(ctx, name)
        if got is None:
            out = {"experiment": "E-39m K1 per-carrier GPTQ calibration",
                   "verdict": "VOID", "reason": f"носитель {name} не найден (локально или в self-reference)",
                   "sanity": sanity, "params": {"device": DEV},
                   "provenance": {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                  "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                  "status": "void_no_carrier",
                                  "store_sha256": STORE_SHA}}
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2, allow_nan=False)
            print(f"[pcc] VOID: нет носителя {name}", flush=True)
            return out
        W, W_rows, rec, nll_fp, nt_fp, path = got
        if nll_fp is None:                      # носитель из старой версии фазы train
            nll_fp, nt_fp = ppl_docs_of(ctx, W)
        assert np.array_equal(nt_fp, ntok), f"{name}: holdout не совпадает с базовым"
        k_fp = float(rec["kappa"])
        anchor, tol = ANCHORS[name]
        pass_a = bool(abs(k_fp - anchor) < tol)
        sanity[name] = {"kappa": k_fp, "anchor": anchor, "tol": tol, "pass": pass_a,
                        "corr_f": rec.get("corr_f"),
                        "ppl_fp": ppl_from(nll_fp, ntok), "path": path}
        assert pass_a, f"носитель {name} ≠ якорю E-39d: κ'={k_fp:.6f} (якорь {anchor})"
        items[name] = (W, W_rows, rec, nll_fp, nt_fp, path)
        print(f"[pcc] носитель {name}: κ'={k_fp:.6f} (якорь {anchor} OK) {path}", flush=True)

    # --- per-носительная калибровка + GPTQ + PPL ---
    res, nllq = {}, {}
    for name in CARRIERS_K1:
        W, W_rows, rec0, nll_fp, _nt, _p = items[name]
        k_fp = float(rec0["kappa"])
        tq = time.time()
        X_c = calib_activations_with_W(ctx, W, name)
        calib_wall = time.time() - tq
        print(f"[pcc] {name}: X {tuple(X_c.shape)} за {calib_wall:.0f}с", flush=True)
        res[name] = {"kappa_fp": k_fp, "corr_f": rec0.get("corr_f"),
                     "ppl_fp": ppl_from(nll_fp, ntok),
                     "calib_wall_sec": calib_wall,
                     "regimes": {}}
        nllq[name] = {"fp": nll_fp}
        for rname, (bits, group) in REGIMES.items():
            tq = time.time()
            W_q = _quantize_gptq(W, X_c, bits, group, DAMP_FRAC, torch.device(DEV))
            k_q = kappa_of(ctx, W_q[ctx["tok_ids"]].clone())
            nll, _ = ppl_docs_of(ctx, W_q)
            nllq[name][rname] = nll
            r = res[name]["regimes"][rname] = {
                "bits": bits, "group": group, "kappa_q": k_q,
                "kappa_rel_shift": k_q / k_fp - 1,
                "ppl_q": ppl_from(nll, ntok),
                "inc_pct": _rel_pct(nll - nll_fp, ntok),
                "inc_ci95": _boot_ci(
                    lambda i, a=nll, b=nll_fp: _rel_pct(a - b, ntok, i), ntok.size),
                "delta_vs_common_pct": _rel_pct(nll - nll_fp, ntok) - COMMON_INC[rname][name],
                "gptq_wall_sec": time.time() - tq}
            del W_q
            print(f"  [{name:14s} {rname}] κ {k_fp:.6f}→{k_q:.6f}  "
                  f"PPL→{r['ppl_q']:.4f}  inc {r['inc_pct']:+.2f}%  "
                  f"(общая: {COMMON_INC[rname][name]:+.2f}%, Δ {r['delta_vs_common_pct']:+.2f}%)",
                  flush=True)
        items[name] = None

    # --- вердикт (пре-рег TZ §1) ---
    inc_b4 = {n: res[n]["regimes"]["g128_b4"]["inc_pct"] for n in CARRIERS_K1}
    verdict, order = _order_verdict(inc_b4)
    out = {
        "experiment": "E-39m K1 per-carrier GPTQ calibration (TZ_KAGGLE_K1 v1.0)",
        "verdict": verdict,
        "verdict_rule": ("пре-рег TZ §1: порядок ΔPPL(4бит g128, per-карриер): "
                         "base<flat<cheat → flat_neutral_confirmed; flat<=base → "
                         "calib_eats_effect; иначе order_disrupted. Sanity (κ' якоря "
                         "E-39d) — STOP-гейт до вердикта."),
        "sanity": sanity,
        "order_b4": order,
        "order_b3": {n: res[n]["regimes"]["g128_b3"]["inc_pct"] for n in CARRIERS_K1},
        "carriers": res,
        "protocol": {
            "calibration": (f"C4 train skip {C4_CAL_SKIP}, {N_CAL}×{S_CAL}, "
                            "активации ПОСЛЕ подстановки W носителя (per-носительная)"),
            "regimes": {k: {"bits": v[0], "group": v[1]} for k, v in REGIMES.items()},
            "ppl_holdout": f"C4 skip {d39.C4_SKIP}, {PPL_DOCS}×{d39.S_LEN} (парный "
                           "bootstrap, шкала E-39d)",
            "scope": "вся tied-матрица W_lm (readout + embeddings, как E-39m/E-39f)",
            "carriers": list(CARRIERS_K1),
            "device": DEV},
        "common_calibration_reference": {
            "source": "results/exp39m/exp39m_flat_ptq_quant.json",
            "store_sha256": STORE_SHA,
            "inc_pct": COMMON_INC},
        "wall_sec": time.time() - t0,
    }
    out["provenance"] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_s": round(time.time() - t0, 1),
        "status": "ok",
        "store_sha256": STORE_SHA,
        "log_md5": None, "log_md5_note": "лог — Kaggle-вывод; md5 считается при выгрузке",
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"[pcc] FINISHED_AT={time.strftime('%Y-%m-%dT%H:%M:%S%z')} STATUS: ok", flush=True)
    print(f"[pcc] VERDICT: {verdict}  order_b4: "
          f"base {inc_b4['base']:+.2f} / flat {inc_b4['floor_pearson']:+.2f} / "
          f"cheat {inc_b4['cheat']:+.2f}", flush=True)
    print(f"output: {out_path} wall {out['wall_sec']:.0f}s", flush=True)
    return out


def phase_smoke(out_path: str) -> dict:
    """Дешёвая проверка трубки: контекст + носители + якоря (без GPTQ-часов)."""
    ctx = build_context()
    base_rows = ctx["W_lm"][ctx["tok_ids"]].clone()
    k_base = kappa_of(ctx, base_rows)
    ok = abs(k_base - ANCHORS["base"][0]) < ANCHORS["base"][1]
    names = []
    for name in ("floor_pearson", "cheat"):
        got = _load_carrier_k1(ctx, name)
        if got is None:
            names.append(f"{name}: MISSING")
            continue
        _W, _Wr, rec, nll_fp, _nt, path = got
        names.append(f"{name}: κ'={float(rec['kappa']):.6f} "
                     f"pass={abs(float(rec['kappa']) - ANCHORS[name][0]) < ANCHORS[name][1]} "
                     f"({path})")
    out = {"experiment": "E-39m K1 smoke", "base_kappa": k_base, "base_pass": ok,
           "carriers": names, "device": DEV}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    return out


def main(results_dir: str | None = None, phase: str = "all") -> dict:
    # results_dir — Kaggle-рантайм (driver-клетка); локально — OUT_DIR (REPO/results).
    # Модульный OUT_DIR НЕ трогаем: _find_carrier работает с импортированным значением
    # (локальный путь) + fallback на /kaggle/input — модульный атрибут не нужен.
    base = results_dir if results_dir else OUT_DIR
    os.makedirs(base, exist_ok=True)
    paths = {"smoke": os.path.join(base, "exp39m_pcc_smoke.json"),
             "all": os.path.join(base, "exp39m_per_carrier_calib.json")}
    if phase == "smoke":
        return phase_smoke(paths["smoke"])
    ctx = build_context()
    return run_per_carrier(ctx, paths["all"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "all"], default="all")
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args()
    main(results_dir=a.results_dir, phase=a.phase)
