#!/usr/bin/env python3
"""E16s SB4 (r2) — нелинейный перенос: ridge + ограниченная поэлементная коррекция.

Спека: docs/TZ_E16S_SB4.md (r2, CHD→PASS после R1/R2). Машина:
- L0: ŷ = 0 (контроль масштаба);
- L1: LOO-ridge ‖A−I‖²-прайор, цель H_F, input h_Q — ФУНКЦИИ SB3a
  (S.fold_grams / S.loo_select / M.solve_ridge — импорт, не копия; ТЗ §3);
- L2: ŷ = A_k x + g_k(x), g_k — общий по элементам MLP 1→32→32→1 (tanh, bias,
  fp32, Adam lr=1e-3, E=60, full-batch, seed=0, wd ∈ {0, 1e-2}), фит на
  residual r = H_F − A_k x (ТЗ §3).
Метки (ТЗ §5): SB4_NL_YES ⇔ nl_effect > max(2·nl_se, 0.05); иначе SB4_NL_NO.
Носитель: стор SB3a /data/e16s_sb3a/sb3a_layers.pt (l=24), диск-онли, 0 форвардов.

Режимы:
  --self-check   ТЗ §10: синтетика (a)–(e) + E-чувствительность; STOP-гейты.
  --analyze      прогон: гейты, L1 (G-consistency), preflight, L2-сетка,
                 G-determinism, диагностики, артефакт.
  --all          self-check → analyze.

Возврат: 0 ok / 2 invalid (STOP-гейт) / 3 interrupted (бюджет) / 4 нет стора.
Логи: logs/E16s/e16s_sb4_mlp_r2.log (канон; run_one пишет в /tmp с RUN_RC).
Маркер: E16S_SB4_DONE — последняя строка лога и stdout при rc=0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M  # noqa: E402  машина r3: kfold/doc_slices/solve_ridge/Trackio
import e16s_sb3a_layers as S  # noqa: E402  L1-машина (ТЗ §3: импорт, не копия)
from artifact_io import dump_json_atomic  # noqa: E402

# --- константы (ТЗ r2) ---
STORE = Path("/data/e16s_sb3a/sb3a_layers.pt")
SB3A_ART = ROOT / "results/E16s/sb3a_layers.json"
PIN = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
TZ = ROOT / "docs/TZ_E16S_SB4.md"
OUT_DIR = ROOT / "results/E16s"
OUT_NAME = "sb4_mlp.json"
LOG_REL = "logs/E16s/e16s_sb4_mlp_r2.log"  # ТЗ r5: r1-лог consumed r4-раном (STOP 04.12)
MARKER = "E16S_SB4_DONE"
REV = "r2"  # ТЗ r5: trackio-ран exp112_e16s_sb4_mlp_r2_analyze (r1 занят r4-раном;
            # trackio 0.45.1 при повторном init с тем же именем — дубль)
# exp112 занято run-1 (STOP G-budget-preflight, 12.12); после правки meta-провенанса
# скрипт меняет sha ⇒ новый run-name (trackio 0.45.1: повторный init с тем же
# именем = два sha под одним именем)
TRACKIO_RUN = "exp114_e16s_sb4_mlp_r2"  # exp113 занято run-2 (STOP preflight)
# и run-3 (краш сериализации); после фикса скрипт меняет sha ⇒ новый
# run-name (trackio 0.45.1: повторный init с тем же именем = два sha под
# одним именем, AGENTS.md G7)

SEED = 0
TORCH_THREADS = 12
D = 1024
K_FOLDS = 8
N_POS_EXPECT = 30748
N_DOCS_EXPECT = 512
T_D_ANCHOR = [64, 64, 42, 64, 64, 64, 50, 64]  # поле SB1 (как SB3a)

EPOCHS = 60            # ТЗ §1/§3: E=60 (плато; 3.1× гейта)
WDS = (0.0, 1e-2)      # ТЗ §3: 2 ячейки, объявлены до данных
LR = 1e-3              # ТЗ §3 (калибровка на синтетике 04.12)
HID = 32               # ТЗ §3: 1→32→32→1

T_BUDGET = 5.5 * 3600.0        # ТЗ r4 §4/§7: итоговый бюджет (--analyze-ран)
T_PREFLIGHT_STOP = 5.0 * 3600.0  # ТЗ r4 §4 G-budget: preflight-потолок
T_NOISE = 0.03        # ТЗ r3 §4 G-noise (a)/(b): nl_effect_syn > 0.03
T_NOISE_REAL_FRAC = 0.25   # ТЗ r5 §4 G-noise-real: Δnl ≥ 0.25·var_inj_ratio
T_NOISE_REAL_FLOOR = 0.0005  # ТЗ r5 §4: пол гейта (числовой шум фитов ~1e-9)
INJECT_COEF = 0.1     # ТЗ r3 §4 G-noise-real: δ = 0.1·rms(r_train)
SYN_SCALE_B = 4.02    # ТЗ r3 §2/§4(b): per-element rms реального среза (H_Q[24])
TH_DET = 1e-6          # ТЗ §4 G-determinism: |ΔSSE| < 1e-6·SSE
TH_CONS = 1e-9         # ТЗ §4 G-consistency: rel vs артефакт SB3a
TH_R2_SYN = (0.9, 0.999)  # ТЗ §10(a)
TH_L2L1 = 1.5          # ТЗ §10(e): SSE_L2(wd=1e-2) ≤ 1.5·SSE_L1 (синтетика)

# синтетика G-noise (ТЗ §4/§10, как в калибровке 04.12)
SYN_N = 4096
SYN_FOLD = 512
SYN_NL_COEF = 0.3
SYN_TANH_COEF = 0.5
SYN_NOISE = 0.05

CHUNK = 1_000_000      # ТЗ §7: чанки пар для g-фита (память: [CH,32]×2 fp32 < 1 ГБ)

# E-чувствительность (ТЗ §6 diagnostics): 1 фолд, wd=0
E_SENS = (60, 80, 100, 150)

_LOGF = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOGF is not None:
        _LOGF.write(line + "\n")
        _LOGF.flush()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rss() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def malloc_trim() -> None:
    try:
        __import__("ctypes").CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def cfg_extra() -> dict:
    return {
        "device": "cpu", "model": "Qwen3.5-0.8B (стор SB3a, диск-онли)",
        "log": LOG_REL, "revision": REV,
        "script_sha": sha256_file(Path(__file__)), "seed": SEED,
        "threads": TORCH_THREADS, "started_at": datetime.now().isoformat(),
        "md5": md5_file(ROOT / LOG_REL) if (ROOT / LOG_REL).exists() else None,
        "store_sha256": sha256_file(STORE) if STORE.exists() else None,
        "tz_sha256": sha256_file(TZ) if TZ.exists() else None,
    }


# ---------------------------------------------------------------- L1-машина (ТЗ §3)
def l1_machine(hF: torch.Tensor, hQ: torch.Tensor, T_d: list[int]):
    """L1 = машина SB3a: test-граммы фолдов → полный Грамм → loo_select.

    Возврат: (res, A_k, folds), где res — {grid, best, sse_loo, sst, ...}
    (S.loo_select), A_k[k] — LOO-карта (I + (G−G_k+λI)⁻¹(B−B_k−(G−G_k))·... —
    точно строки S.loo_select: W = solve_ridge(gtr, btr−gtr, λ); A = W + I).
    """
    folds = M.kfold(M.doc_slices(T_d), K_FOLDS)
    fg = [S.fold_grams(hF, hQ, f["test"]) for f in folds]
    G = torch.stack([f["G"] for f in fg]).sum(0)
    B = torch.stack([f["B"] for f in fg]).sum(0)
    res = S.loo_select(G, B, fg)
    A_k = []
    for f in fg:
        gtr = G - f["G"]
        btr = B - f["B"]
        W = M.solve_ridge(gtr, btr - gtr, res["best"])
        A_k.append(W + torch.eye(D, dtype=torch.float64))
    return res, A_k, folds


# ---------------------------------------------------------------- L2: поэлементный g (ТЗ §3)
def build_g() -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(1, HID, bias=True), torch.nn.Tanh(),
        torch.nn.Linear(HID, HID, bias=True), torch.nn.Tanh(),
        torch.nn.Linear(HID, 1, bias=True),
    )


def fit_g(X1: torch.Tensor, r1: torch.Tensor, wd: float,
          epochs: int = EPOCHS, seed: int = SEED) -> torch.nn.Sequential:
    """Фит g: min Σ(g(x) − r)² + wd·‖θ‖². X1, r1 — [n,1] fp32.

    Чанковый full-batch-эквивалент: градиент чанка масштабируется (C/n),
    сумма по чанкам = градиент полного среднего (порядок чанков фиксирован →
    детерминизм; один Adam-step на эпоху). Машинный путь общий для self-check
    и analyze (одна и та же функция — чек-лист п.1)."""
    torch.manual_seed(seed)
    g = build_g()
    opt = torch.optim.Adam(g.parameters(), lr=LR, weight_decay=wd)
    n = X1.shape[0]
    for _ in range(epochs):
        opt.zero_grad()
        for i0 in range(0, n, CHUNK):
            C = min(CHUNK, n - i0)
            loss = ((g(X1[i0:i0 + C]) - r1[i0:i0 + C]) ** 2).mean() * (C / n)
            loss.backward()
        opt.step()
    return g


def fold_sigma(hQ_tr: torch.Tensor) -> float:
    """ТЗ r3 §3: σ_k — скалярный rms h_Q на train-позициях фолда (все элементы).

    rms = sqrt(mean(x²)) = ‖x‖₂/√n (04.12: было ‖x‖₂.√/√n — лишний sqrt —
    источник ошибочного «0.860» в ранней версии ТЗ)."""
    return float(hQ_tr.norm() / math.sqrt(hQ_tr.numel()))


def g_predict(g: torch.nn.Sequential, X: torch.Tensor) -> torch.Tensor:
    """g по элементам: X [n, d] → [n, d] (общий скалярный MLP по парам)."""
    with torch.no_grad():
        return g(X.reshape(-1, 1)).reshape(X.shape)


def l2_fold_sse(A_k: torch.Tensor, hF_tr: torch.Tensor, hQ_tr: torch.Tensor,
                hF_te: torch.Tensor, hQ_te: torch.Tensor,
                wd: float, epochs: int = EPOCHS,
                return_model: bool = False):
    """SSE_L2 для фолда (ТЗ r3 §3): fit g на residual (train) со стандартизацией
    x/σ_k, оценка (test). fp32, прямая. Возврат: sse или (sse, g, sigma)."""
    Ak = A_k.float()
    res_tr = hF_tr - hQ_tr @ Ak
    sigma = fold_sigma(hQ_tr)
    X1 = (hQ_tr / sigma).reshape(-1, 1)
    r1 = res_tr.reshape(-1, 1)
    g = fit_g(X1, r1, wd, epochs)
    res_te = hF_te - hQ_te @ Ak
    sse = float(((res_te - g_predict(g, hQ_te / sigma)) ** 2).sum())
    if return_model:
        return sse, g, sigma
    return sse


def g_stats(g: torch.nn.Sequential, hQ_te: torch.Tensor, res_te: torch.Tensor,
            sigma: float) -> dict:
    """ТЗ r3 §6: диагностика режима g на тест-фолде (pre-activation + var)."""
    with torch.no_grad():
        Xs = hQ_te / sigma
        u = g[0](Xs.reshape(-1, 1))          # pre-activation первого слоя
        out = g(Xs.reshape(-1, 1))
    v_r = float(res_te.var())
    return {"mean_abs_u": float(u.abs().mean()), "std_u": float(u.std()),
            "var_g_over_var_r": float(out.var()) / max(v_r, 1e-30),
            "var_r_test": v_r}


def g_noise_real(A_0: torch.Tensor, hF_tr: torch.Tensor, hQ_tr: torch.Tensor,
                 hF_te: torch.Tensor, hQ_te: torch.Tensor) -> dict:
    """ТЗ r5 §4 G-noise-real: спаренный позитивный контроль (фолд 0).

    r5 (фикс дефекта r4): r4-абсолютный порог 0.03 недостижим по построению —
    внедрённый эффект содержит var_inj_ratio = 0.00286 дисперсии (замер, фолд 0),
    т.е. порог = 10.5× теоретического максимума: гейт требовал РЕАЛЬНЫЙ эффект
    ≥2.7% (циркулярность: NO ⇒ контроль «провален» ⇒ invalid ⇒ UNKNOWN_POWER).
    r5: Δnl = nl_inj − nl_base (nl_base — тот же фит, что L2 wd=0 фолд 0);
    гейт: Δnl ≥ max(0.25·var_inj_ratio, 0.0005). Калибровка (замеры 04.12,
    фолд 0, детерминизм): δ=0.1/E60: base=0.000177, inj=0.001413, Δnl=0.001236;
    δ=0.5/E60: inj=0.0595 (88% доступной дисперсии) — прибор чувствителен к
    классу; E60/E150: Δnl плоско (0.001236/0.001205) — E не лимитирует.
    Возврат: base-фит (model/sigma/sse) переиспользуется в L2 (wd=0, фолд 0)."""
    Ak = A_0.float()
    r_tr = hF_tr - hQ_tr @ Ak
    r_te = hF_te - hQ_te @ Ak
    sigma = fold_sigma(hQ_tr)
    delta = INJECT_COEF * float(r_tr.norm() / math.sqrt(r_tr.numel()))
    X1 = (hQ_tr / sigma).reshape(-1, 1)
    # base: тот же фит, что L2 wd=0 фолд 0 (детерминизм → SSE совпадает бит-в-бит)
    g_base = fit_g(X1, r_tr.reshape(-1, 1), 0.0, EPOCHS)
    sse_base = float(((r_te - g_predict(g_base, hQ_te / sigma)) ** 2).sum())
    nl_base = 1.0 - sse_base / float((r_te ** 2).sum())
    # inj: r* = r + δ·tanh(h_Q/σ)
    rstar_tr = r_tr + delta * torch.tanh(hQ_tr / sigma)
    rstar_te = r_te + delta * torch.tanh(hQ_te / sigma)
    g_inj = fit_g(X1, rstar_tr.reshape(-1, 1), 0.0, EPOCHS)
    sse_inj = float(((rstar_te - g_predict(g_inj, hQ_te / sigma)) ** 2).sum())
    nl_inj = 1.0 - sse_inj / float((rstar_te ** 2).sum())
    var_inj_ratio = float((delta * torch.tanh(hQ_te / sigma)).pow(2).sum()) \
        / float((rstar_te ** 2).sum())
    dnl = nl_inj - nl_base
    thr = max(T_NOISE_REAL_FRAC * var_inj_ratio, T_NOISE_REAL_FLOOR)
    return {"nl_base": nl_base, "nl_injected": nl_inj, "dnl": dnl,
            "var_inj_ratio": var_inj_ratio, "gate_thr": thr,
            "sigma": sigma, "delta": delta, "ok": dnl >= thr,
            "l2_fold0": (sse_base, g_base, sigma)}


# ---------------------------------------------------------------- self-check (ТЗ r3 §10)
def _syn_data(scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Синтетика G-noise (ТЗ r3 §4): y = x + 0.3·tanh(0.5x) + 0.05·scale·ε.
    scale=1.0 — ветка (a); scale=4.02 — ветка (b, scale-matched, §4(b))."""
    torch.manual_seed(SEED)
    x = scale * torch.randn(SYN_N, D, dtype=torch.float32)
    y = x + SYN_NL_COEF * torch.tanh(SYN_TANH_COEF * x) \
        + SYN_NOISE * scale * torch.randn(SYN_N, D, dtype=torch.float32)
    docs = [torch.arange(i * SYN_FOLD, (i + 1) * SYN_FOLD) for i in range(K_FOLDS)]
    folds = M.kfold(docs, K_FOLDS)
    return y, x, folds


def _syn_l1(y, x, folds):
    fg = [S.fold_grams(y, x, f["test"]) for f in folds]
    G = torch.stack([f["G"] for f in fg]).sum(0)
    B = torch.stack([f["B"] for f in fg]).sum(0)
    res = S.loo_select(G, B, fg)
    A_k = []
    for f in fg:
        gtr = G - f["G"]
        btr = B - f["B"]
        W = M.solve_ridge(gtr, btr - gtr, res["best"])
        A_k.append(W + torch.eye(D, dtype=torch.float64))
    return res, A_k


def self_check(tr) -> int:
    """ТЗ r3 §10 (a)–(g). Возврат: 0 ok / 2 fail."""
    torch.set_num_threads(TORCH_THREADS)
    if tr is not None:
        tr.stage("self_check")
    log("stage self_check")
    fails: list[str] = []

    # (a) L1-априори на ветке (a)
    y_a, x_a, folds_a = _syn_data(1.0)
    res_a, A_k_a = _syn_l1(y_a, x_a, folds_a)
    r2_syn = max(v for v in res_a["grid"].values() if v is not None)
    log(f"SC L1: r2_loo_syn = {r2_syn:.4f} (best λ_rel = {res_a['best']:g})")
    if not (TH_R2_SYN[0] <= r2_syn <= TH_R2_SYN[1]):
        fails.append(f"a: r2_loo_syn {r2_syn:.4f} вне {TH_R2_SYN}")
    sse1_a = [float(v) for v in res_a["sse_loo"]]

    # (e) L0-идентичность: SSE_0 = ‖y‖²
    sse0 = float((y_a ** 2).sum())
    sse0_check = float(((y_a - 0.0) ** 2).sum())
    if abs(sse0 - sse0_check) / sse0 > 1e-9:
        fails.append(f"e: L0-идентичность {abs(sse0 - sse0_check):.2e}")
    log(f"SC L0: SSE_0 = {sse0:.3e} (идентичность ok)")

    # (b)/(c) G-noise: две ветки, обе > 0.03 (pooled)
    nl_syn = {}
    for tag, scale in (("a", 1.0), ("b", SYN_SCALE_B)):
        if tag == "a":
            y, x, folds = y_a, x_a, folds_a
            res, A_k, sse1 = res_a, A_k_a, sse1_a
        else:
            y, x, folds = _syn_data(SYN_SCALE_B)
            res, A_k = _syn_l1(y, x, folds)
            sse1 = [float(v) for v in res["sse_loo"]]
        sse2 = [l2_fold_sse(A_k[k], y[folds[k]["train"]], x[folds[k]["train"]],
                            y[folds[k]["test"]], x[folds[k]["test"]], WDS[0])
                for k in range(K_FOLDS)]
        nl = 1.0 - sum(sse2) / sum(sse1)
        nl_syn[tag] = nl
        log(f"SC G-noise ({tag}, scale={scale:g}): nl_effect_syn = {nl:.4f} (гейт > {T_NOISE})")
        if nl <= T_NOISE:
            fails.append(f"b/c: G-noise ({tag}) nl_effect_syn {nl:.4f} ≤ {T_NOISE}")

    # (d) детерминизм: повторный fit g (wd=0) на фолд 0 ветки (a)
    sse_rep = l2_fold_sse(A_k_a[0], y_a[folds_a[0]["train"]], x_a[folds_a[0]["train"]],
                          y_a[folds_a[0]["test"]], x_a[folds_a[0]["test"]], WDS[0])
    sse_first = l2_fold_sse(A_k_a[0], y_a[folds_a[0]["train"]], x_a[folds_a[0]["train"]],
                            y_a[folds_a[0]["test"]], x_a[folds_a[0]["test"]], WDS[0])
    det = abs(sse_rep - sse_first) / sse_first
    log(f"SC детерминизм: |ΔSSE|/SSE = {det:.2e} (порог {TH_DET})")
    if det >= TH_DET:
        fails.append(f"d: детерминизм {det:.2e} ≥ {TH_DET}")

    # (f) wd=1e-2: SSE_L2 ≤ 1.5·SSE_L1 (ветка a)
    sse2_b = [l2_fold_sse(A_k_a[k], y_a[folds_a[k]["train"]], x_a[folds_a[k]["train"]],
                          y_a[folds_a[k]["test"]], x_a[folds_a[k]["test"]], WDS[1])
              for k in range(K_FOLDS)]
    ratio_b = sum(sse2_b) / sum(sse1_a)
    log(f"SC L2 (wd={WDS[1]:g}): SSE_L2/SSE_L1 = {ratio_b:.4f} (порог ≤ {TH_L2L1})")
    if ratio_b > TH_L2L1:
        fails.append(f"f: SSE_L2(wd={WDS[1]:g})/SSE_L1 = {ratio_b:.4f} > {TH_L2L1}")

    # (g) E-чувствительность (ТЗ §6 diagnostics): 1 фолд, ветка (a), wd=0
    e_sens = {}
    for E in E_SENS:
        t0 = time.time()
        sse_e = l2_fold_sse(A_k_a[0], y_a[folds_a[0]["train"]], x_a[folds_a[0]["train"]],
                            y_a[folds_a[0]["test"]], x_a[folds_a[0]["test"]], WDS[0], epochs=E)
        e_sens[f"E{E}"] = {
            "nl_effect_fold0": 1.0 - sse_e / sse1_a[0],
            "t_s": round(time.time() - t0, 1),
        }
    log(f"SC E-чувствительность (фолд 0, wd=0): "
        + " | ".join(f"E{k}={v['nl_effect_fold0']:.4f}" for k, v in e_sens.items()))

    if fails:
        log("self-check FAIL: " + "; ".join(fails))
        return 2
    log("self-check: PASS (a)–(g, G-noise a+b)")
    # публикация (служебный JSON для провенанса self-check)
    payload = {
        "r2_loo_syn": r2_syn, "best_lam_syn": res_a["best"],
        "nl_effect_syn_a": nl_syn["a"], "nl_effect_syn_b": nl_syn["b"],
        "det_fold0": det, "sse_l2_wd1e2_ratio": ratio_b,
        "e_sensitivity_fold0": e_sens,
        "syn": {"n": SYN_N, "fold": SYN_FOLD, "nl_coef": SYN_NL_COEF,
                "tanh_coef": SYN_TANH_COEF, "noise": SYN_NOISE, "seed": SEED,
                "scale_a": 1.0, "scale_b": SYN_SCALE_B,
                "note": "b: x ~ N(0, 4.02²), шум 0.05·4.02·ε (ТЗ r3 §4(b))"},
    }
    dump_json_atomic(payload, OUT_DIR / "sb4_selfcheck_r1.json")
    return 0


# ---------------------------------------------------------------- analyze (ТЗ §2–§6)
def analyze(tr, started_override: str | None = None) -> int:
    devs: list[str] = []
    torch.set_num_threads(TORCH_THREADS)
    started = started_override or datetime.now().isoformat()

    if not (STORE.exists() and SB3A_ART.exists()):
        log(f"analyze: нет стора/артефакта ({STORE})")
        tr.finish({"status": "crash"})
        return 4

    store = torch.load(STORE, map_location="cpu", weights_only=True)
    hF = store["h_F"][24].float()   # [30748, 1024] fp32 (fp16→fp32 точно)
    hQ = store["h_Q"][24].float()
    T_d = [int(t) for t in store["T_d"]]
    doc_sha = [str(s) for s in store["doc_sha"]]
    n_pos = int(hF.shape[0])

    # --- G-pin (ТЗ §4)
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
    exp_sha8 = S.doc_sha_list(texts[:8])
    g_pin = {
        "T_d_8": T_d[:8], "doc_sha_8": doc_sha[:8],
        "expected_doc_sha_8": exp_sha8, "n_pos": n_pos, "n_docs": len(T_d),
        "pin_sha256": sha256_file(PIN),
        "ok": (T_d[:8] == T_D_ANCHOR and doc_sha[:8] == exp_sha8
               and n_pos == N_POS_EXPECT and len(T_d) == N_DOCS_EXPECT),
    }
    log(f"G-pin: ok={g_pin['ok']} (T_d[:8], doc_sha[:8], n_pos={n_pos}, n_docs={len(T_d)})")
    if not g_pin["ok"]:
        devs.append("G-pin")

    # --- L1 + G-consistency (ТЗ §4)
    tr.stage("L1_consistency")
    log("stage L1_consistency")
    res, A_k, folds = l1_machine(hF, hQ, T_d)

    # --- G-folds (ТЗ r3 §4): явный guard
    fold_pos = [int(f["test"].numel()) for f in folds]
    inter = sum(int(torch.isin(folds[i]["test"], folds[j]["test"]).sum())
                for i in range(len(folds)) for j in range(i + 1, len(folds)))
    g_folds = {"fold_pos": fold_pos, "min_pos": min(fold_pos),
               "sum_pos": sum(fold_pos), "n_folds": len(folds),
               "pairwise_intersections": inter,
               "ok": (min(fold_pos) >= 2000 and sum(fold_pos) == n_pos
                     and len(folds) == K_FOLDS and inter == 0)}
    log(f"G-folds: min={min(fold_pos)}, sum={sum(fold_pos)} → ok={g_folds['ok']}")
    if not g_folds["ok"]:
        devs.append("G-folds")

    sse1 = [float(v) for v in res["sse_loo"]]
    lam_best = float(res["best"])
    art = json.loads(SB3A_ART.read_text(encoding="utf-8"))
    sse1_art = [float(v) for v in art["layers"]["24"]["sse_loo_by_fold"]]
    lam_art = float(art["layers"]["24"]["lam_rel"])
    rel_diff = [abs(a - b) / b for a, b in zip(sse1, sse1_art)]
    g_cons = {
        "sse_loo": sse1, "sse_loo_artifact": sse1_art,
        "rel_diff_max": max(rel_diff), "lam_rel": lam_best, "lam_rel_artifact": lam_art,
        "ok": (max(rel_diff) < TH_CONS and lam_best == lam_art),
    }
    log(f"G-consistency: rel_diff_max = {max(rel_diff):.2e} (порог {TH_CONS}); "
        f"λ* = {lam_best:g} (артефакт: {lam_art:g}) → ok={g_cons['ok']}")
    if not g_cons["ok"]:
        devs.append("G-consistency")

    # --- L0 (ТЗ §3/§10d): SSE_0 = ‖H_F‖²
    sse0_by_fold = [float((hF[f["test"]] ** 2).sum()) for f in folds]

    # --- preflight (ТЗ r3 §4 G-budget): замер 1 эпохи на фолде 0 (машинный путь fit_g)
    tr.stage("preflight")
    log("stage preflight")
    f0 = folds[0]
    Ak0 = A_k[0].float()
    res_tr0 = hF[f0["train"]] - hQ[f0["train"]] @ Ak0
    sigma0 = fold_sigma(hQ[f0["train"]])
    X1_0 = (hQ[f0["train"]] / sigma0).reshape(-1, 1)
    r1_0 = res_tr0.reshape(-1, 1)
    t0 = time.time()
    _ = fit_g(X1_0, r1_0, WDS[0], epochs=1)
    t_1e = time.time() - t0
    # ТЗ r5 §4/§7: t_est = 1020·t_1e + 120 (L1): 1020 = 960 (L2: 8×2×60, из них
    # 60 переиспользованы из G-noise-real base) + 120 (G-noise-real: base + inj);
    # всё по measured t_1e (консервативно: GNR замерен быстрее L2).
    # t_1e ≈ 15.25 s (замер 04.12 r4-ран) → t_est ≈ 4.35 h < потолка 5.0 h
    t_est = EPOCHS * (K_FOLDS * len(WDS) + 1) * t_1e + 120.0
    del X1_0, r1_0, res_tr0, Ak0
    malloc_trim()
    g_budget = {"t_1e_s": round(t_1e, 3), "t_est_s": round(t_est, 1),
                "stop_at_s": T_PREFLIGHT_STOP, "ok": t_est <= T_PREFLIGHT_STOP}
    log(f"preflight: t_1e = {t_1e:.2f} s → t_est = {t_est / 3600:.2f} h "
        f"(потолок {T_PREFLIGHT_STOP / 3600:.1f} h) → ok={g_budget['ok']}")
    if not g_budget["ok"]:
        devs.append("G-budget-preflight")

    if devs:
        log(f"STOP-гейты до L2: {devs} — частичная публикация (invalid, rc=2; ТЗ r4 §4)")
        _write_artifact(started, devs, gates={"G-pin": g_pin, "G-folds": g_folds,
                                              "G-consistency": g_cons,
                                              "G-budget": g_budget},
                        preflight=g_budget, l1={"sse_loo_by_fold": sse1,
                                                "lam_rel": lam_best,
                                                "sse_loo_artifact_by_fold": sse1_art},
                        sse0_by_fold=sse0_by_fold, l2=None, verdict=None,
                        status="invalid", diagnostics=None)
        tr.finish({"status": "invalid", "deviations": devs})
        return 2

    # --- G-noise-real (ТЗ r5 §4): парированный позитивный контроль
    tr.stage("G_noise_real")
    log("stage G_noise_real")
    nr = g_noise_real(A_k[0], hF[f0["train"]], hQ[f0["train"]],
                      hF[f0["test"]], hQ[f0["test"]])
    log(f"G-noise-real: Δnl = {nr['dnl']:.6f} (base = {nr['nl_base']:.6f}, "
        f"inj = {nr['nl_injected']:.6f}; var_inj_ratio = {nr['var_inj_ratio']:.5f}; "
        f"гейт ≥ {nr['gate_thr']:.6f}) → ok={nr['ok']}")
    # Публикационная версия G-noise-real: l2_fold0 = (sse, model, sigma) —
    # base-фит, переиспользуемый L2 (wd=0, fold 0) в памяти. Torch-модель
    # в артефакте = краш json (run-3, 12.12: 4.5 ч прогона потеряли
    # артефакт на сериализации). Машина-состояние остаётся в памяти,
    # артефакт = только числа (П-10, артефакт ≠ состояние машины).
    nr_pub = {k: v for k, v in nr.items() if k != "l2_fold0"}
    if not nr["ok"]:
        # ТЗ r3 §4: «Профал — STOP (инструмент невалиден в реальном канале), не NO».
        devs.append("G-noise-real")
        log("STOP: G-noise-real не пройден — прибор невалиден в реальном канале "
            "(частичная публикация, метки нет)")
        _write_artifact(started, devs,
                        gates={"G-pin": g_pin, "G-folds": g_folds,
                              "G-consistency": g_cons, "G-budget": g_budget,
                              "G-noise-real": nr_pub},
                        preflight=g_budget,
                        l1={"sse_loo_by_fold": sse1, "lam_rel": lam_best,
                            "sse_loo_artifact_by_fold": sse1_art},
                        sse0_by_fold=sse0_by_fold, l2=None, verdict=None,
                        status="invalid", diagnostics=None)
        tr.finish({"status": "invalid", "deviations": devs, "reason": "G-noise-real"})
        return 2

    # --- L2-сетка (ТЗ §3)
    l2_by_wd: dict[str, list[float]] = {}
    l2_models: dict[str, list] = {}
    for wd in WDS:
        stg = {"0": "L2_wd0", "0.01": "L2_wd1e2"}.get(f"{wd:g}", f"L2_wd{wd:g}")
        tr.stage(stg)
        log(f"stage {stg}")
        acc, models = [], []
        for k in range(K_FOLDS):
            f = folds[k]
            t0 = time.time()
            # ТЗ r5: wd=0, фолд 0 — переиспользуем base-фит G-noise-real
            # (тот же фит, детерминизм: SSE совпадает бит-в-бит)
            if wd == WDS[0] and k == 0 and nr.get("l2_fold0") is not None:
                s, gk, sig = nr["l2_fold0"]
                log(f"  L2 wd={wd:g} fold {k}: SSE = {s:.4e} "
                    f"(reused from G-noise-real base, t_tot = {tr.t() / 3600:.2f} h)")
            else:
                s, gk, sig = l2_fold_sse(A_k[k], hF[f["train"]], hQ[f["train"]],
                                         hF[f["test"]], hQ[f["test"]], wd,
                                         return_model=True)
                log(f"  L2 wd={wd:g} fold {k}: SSE = {s:.4e} "
                    f"(t = {time.time() - t0:.1f} s, t_tot = {tr.t() / 3600:.2f} h, "
                    f"rss = {rss():.1f} ГБ)")
            acc.append(s)
            models.append((gk, sig))
            if tr.t() > T_BUDGET:
                log("G-budget: t > T_BUDGET — частичная публикация")
                devs.append("G-budget")
                partial_wd = dict(l2_by_wd)
                partial_wd[f"{wd:g}"] = acc
                _write_artifact(started, devs, gates={"G-pin": g_pin,
                                                      "G-folds": g_folds,
                                                      "G-consistency": g_cons,
                                                      "G-budget": g_budget,
                                                      "G-noise-real": nr},
                                preflight=g_budget,
                                l1={"sse_loo_by_fold": sse1, "lam_rel": lam_best,
                                    "sse_loo_artifact_by_fold": sse1_art},
                                sse0_by_fold=sse0_by_fold,
                                l2={"by_wd": partial_wd, "partial": True},
                                verdict=None, status="interrupted", diagnostics=None)
                tr.finish({"status": "interrupted", "deviations": devs})
                return 3
        l2_by_wd[f"{wd:g}"] = acc
        l2_models[f"{wd:g}"] = models

    # --- G-determinism (ТЗ §4): повторный fit g (best wd) на фолде 0
    tr.stage("G_determinism")
    log("stage G_determinism")
    best_wd_key = min(l2_by_wd, key=lambda kk: sum(l2_by_wd[kk]))
    sse_rep = l2_fold_sse(A_k[0], hF[f0["train"]], hQ[f0["train"]],
                          hF[f0["test"]], hQ[f0["test"]], float(best_wd_key))
    det = abs(sse_rep - l2_by_wd[best_wd_key][0]) / l2_by_wd[best_wd_key][0]
    g_det = {"fold": 0, "wd": best_wd_key, "rel_diff": det, "ok": det < TH_DET}
    log(f"G-determinism: |ΔSSE|/SSE = {det:.2e} (порог {TH_DET}) → ok={g_det['ok']}")
    if not g_det["ok"]:
        devs.append("G-determinism")

    # --- метрики (ТЗ §5)
    tr.stage("analyze")
    log("stage analyze")
    sse2 = l2_by_wd[best_wd_key]
    sse1_t = sum(sse1)
    sse2_t = sum(sse2)
    nl_effect = 1.0 - sse2_t / sse1_t
    v_k = [1.0 - a / b for a, b in zip(sse2, sse1)]
    nl_se = statistics.stdev(v_k) / math.sqrt(K_FOLDS)
    nl_by_wd = {}
    for kk, vv in l2_by_wd.items():
        eff = 1.0 - sum(vv) / sse1_t
        vk = [1.0 - a / b for a, b in zip(vv, sse1)]
        nl_by_wd[kk] = {"nl_effect": eff, "nl_se": statistics.stdev(vk) / math.sqrt(K_FOLDS)}
    thr = max(2.0 * nl_se, 0.05)
    verdict = "SB4_NL_YES" if nl_effect > thr else "SB4_NL_NO"
    log(f"nl_effect = {nl_effect:.4f} ± {nl_se:.4f} (best wd = {best_wd_key}); "
        f"порог = {thr:.4f} → {verdict}")

    # --- диагностики (ТЗ r3 §6, меток нет)
    sse1_int = []
    mean_y, mean_r = [], []
    for k in range(K_FOLDS):
        f = folds[k]
        Xtr = hQ[f["train"]].double()
        Ytr = hF[f["train"]].double()
        Xte = hQ[f["test"]].double()
        Yte = hF[f["test"]].double()
        Xtr1 = torch.cat([Xtr, torch.ones(Xtr.shape[0], 1, dtype=torch.float64)], dim=1)
        Xte1 = torch.cat([Xte, torch.ones(Xte.shape[0], 1, dtype=torch.float64)], dim=1)
        beta = torch.linalg.solve(Xtr1.T @ Xtr1, Xtr1.T @ Ytr)
        sse1_int.append(float(((Yte - Xte1 @ beta) ** 2).sum()))
        mean_y.append(float((hF[f["test"]] - hQ[f["test"]]).mean()))
        res_te = Yte - (Xte @ A_k[k])
        mean_r.append(float(res_te.mean()))
    # g_stats (ТЗ r3 §6, MAJOR 2): режим g на тест-фолдах при best wd
    g_stats_by_fold = {}
    for k in range(K_FOLDS):
        f = folds[k]
        gk, sig = l2_models[best_wd_key][k]
        res_te_f = hF[f["test"]] - hQ[f["test"]] @ A_k[k].float()
        g_stats_by_fold[f"fold{k}"] = g_stats(gk, hQ[f["test"]], res_te_f, sig)
    # nl_effect_syn_a из self-check JSON (провенанс, ТЗ r3 §1)
    sc_path = OUT_DIR / "sb4_selfcheck_r1.json"
    sc_nl_a = None
    if sc_path.exists():
        sc_nl_a = float(json.loads(sc_path.read_text(encoding="utf-8")).get("nl_effect_syn_a"))
    diag = {
        "sse_L1_ols_intercept_by_fold": sse1_int,
        "rel_gain_ols_intercept": 1.0 - sum(sse1_int) / sse1_t,
        "mean_y_by_fold": mean_y,
        "mean_r_by_fold": mean_r,
        "g_stats_by_fold": g_stats_by_fold,
        "power_statement": (
            "ТЗ r5 §5: эффекты nl_effect ≤ max(2·nl_se, 0.05) дают NO; nl_effect < 0.05 "
            "никогда не даёт YES (порог ≥ 0.05 по построению). Детектируемость "
            "калибрована позитивными контролиами: синтетика 0.3·tanh → "
            f"nl_effect_syn_a = {sc_nl_a if sc_nl_a is not None else 'нет (self-check не проведён)'}; "
            "парированный G-noise-real (δ = 0.1·rms(r), реальный канал) → "
            f"Δnl = {nr['dnl']:.6f} ≥ gate {nr['gate_thr']:.6f} "
            f"(var_inj_ratio = {nr['var_inj_ratio']:.5f})"),
    }
    if devs:
        verdict = None
        log(f"deviations после L2: {devs} — метка не выдаётся")

    claim = None
    if verdict == "SB4_NL_YES":
        claim = (f"SB4_NL_YES: поэлементная нелинейная коррекция (g: 1→32→32→1 tanh, "
                 f"E={EPOCHS}, wd={best_wd_key}, стандартизация σ_k) даёт nl_effect = "
                 f"{nl_effect:.4f} > max(2·nl_se, 0.05) = {thr:.4f} над LOO-ridge "
                 f"(λ*={lam_best:g}) на носителе wiki n512, срез 24. next_step: SB4b "
                 f"(богатые нелинейные классы, пре-рег отдельно); budget: диск-онли ~2 h CPU.")
    elif verdict == "SB4_NL_NO":
        claim = (f"SB4_NL_NO: поэлементная нелинейная коррекция (класс ТЗ §3: g "
                 f"1→32→32→1 tanh, E={EPOCHS}, wd ∈ {{0, 1e-2}}, стандартизация σ_k) "
                 f"не показала значимого выигрыша: nl_effect = {nl_effect:.4f} ≤ "
                 f"max(2·nl_se, 0.05) = {thr:.4f} (локально: {min(v_k):.3f}…{max(v_k):.3f} "
                 f"по фолдам). Граница: nl_effect < 0.05 никогда не даёт YES; прибор "
                 f"проверен позитивными контролями (G-noise a/b, G-noise-real: "
                 f"{nr['dnl']:.6f} ≥ {nr['gate_thr']:.6f}). Скоуп: носитель wiki n512, срез 24, "
                 f"класс §3. next_step: SB3b (downstream-метка на слоях {{1, 2, 16}} "
                 f"с линейными картами SB3a); budget: 1 Kaggle-прогон (3 forward'а).")

    gates = {"G-pin": g_pin, "G-folds": g_folds, "G-consistency": g_cons,
             "G-budget": g_budget, "G-noise-real": nr_pub, "G-determinism": g_det}
    status = "ok" if not devs else "invalid"
    _write_artifact(started, devs, gates=gates, preflight=g_budget,
                    l1={"sse_loo_by_fold": sse1, "lam_rel": lam_best,
                        "sse_loo_artifact_by_fold": sse1_art},
                    sse0_by_fold=sse0_by_fold,
                    l2={"by_wd": l2_by_wd, "partial": False, "best_wd": best_wd_key,
                        "sigma_k_by_fold": [float(sig) for _, sig in l2_models[best_wd_key]]},
                    verdict=verdict, status=status, diagnostics=diag,
                    metrics={"nl_effect": nl_effect, "nl_se": nl_se, "v_k": v_k,
                             "threshold": thr, "nl_effect_by_wd": nl_by_wd},
                    claim=claim)
    tr.finish({"status": status, "verdict": verdict, "nl_effect": nl_effect})
    if status == "ok":
        log(MARKER)
    return 0 if status == "ok" else 2


def _write_crash_stub(started: str, devs: list[str], rc: int) -> None:
    """ТЗ r4 §6 (MINOR 7 R3B): crash-путь — заглушка-артефакт на диске
    (все исходы на диске; прецедент SB3a). Не перезаписывает существующий артефакт."""
    art = OUT_DIR / OUT_NAME
    if art.exists():
        return
    try:
        payload = {
            "meta": {"experiment": "E16s SB4 (r5) — нелинейный перенос",
                     "status": "crash", "verdict": None,
                     "started_at": started, "finished_at": datetime.now().isoformat(),
                     "machine": "e16s_sb4_mlp",
                     "machine_subrevision": f"E{EPOCHS}-2x{HID}-wd{WDS}",
                     "tz_sha256": sha256_file(TZ), "script_sha": sha256_file(Path(__file__)),
                     "store_sha256": sha256_file(STORE) if STORE.exists() else None,
                     "deviations": devs + [f"crash_rc{rc}"]},
            "gates": None, "preflight": None, "L0": None, "L1": None, "L2": None,
            "metrics": None, "diagnostics": None, "claim": None,
        }
        dump_json_atomic(payload, art)
        log(f"crash-stub артефакт: {art} (deviations={devs})")
    except Exception as e:
        log(f"crash-stub: не удалось написать ({e})")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def _write_artifact(started, devs, gates, preflight, l1, sse0_by_fold, l2,
                    verdict, status, diagnostics, metrics=None, claim=None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc_path = OUT_DIR / "sb4_selfcheck_r1.json"
    sc = None
    if sc_path.exists():
        scd = json.loads(sc_path.read_text(encoding="utf-8"))
        sc = {"file": str(sc_path.relative_to(ROOT)),
              "sha256": sha256_file(sc_path),
              "nl_effect_syn_a": scd.get("nl_effect_syn_a"),
              "nl_effect_syn_b": scd.get("nl_effect_syn_b")}
    payload = {
        "meta": {
            "experiment": "E16s SB4 (r5) — нелинейный перенос",
            "status": status, "verdict": verdict,
            "started_at": started, "finished_at": datetime.now().isoformat(),
            "machine": "e16s_sb4_mlp", "machine_subrevision": f"E{EPOCHS}-2x{HID}-wd{WDS}",
            "tz_sha256": sha256_file(TZ), "script_sha": sha256_file(Path(__file__)),
            "script": str(Path(__file__).relative_to(ROOT)),
            "git_commit": git_commit(), "trackio_run": TRACKIO_RUN,
            "store_sha256": sha256_file(STORE),
            "selfcheck": sc,
            "deviations": devs,
        },
        "gates": gates,
        "preflight": preflight,
        "L0": {"sse_by_fold": sse0_by_fold},
        "L1": l1,
        "L2": l2,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "claim": claim,
    }
    dump_json_atomic(payload, OUT_DIR / OUT_NAME)
    log(f"артефакт: {OUT_DIR / OUT_NAME} (sha256 {sha256_file(OUT_DIR / OUT_NAME)[:16]}…, "
        f"status={status})")


def main() -> int:
    global _LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if not (a.self_check or a.analyze or a.all):
        ap.error("нужен --self-check / --analyze / --all")

    (ROOT / "logs/E16s").mkdir(parents=True, exist_ok=True)
    _LOGF = open(ROOT / LOG_REL, "a", encoding="utf-8")
    log(f"=== E16s SB4 ({REV}) start, pid={os.getpid()}, rss={rss():.1f} ГБ ===")
    started_main = datetime.now().isoformat()  # ТЗ r4 §6 (MINOR 5 R3B)
    sc_only = a.self_check and not (a.analyze or a.all)
    an_only = a.analyze and not a.all
    # ТЗ r4 §6 (MAJOR 1/MINOR 10 R3B; конвенция SB3a): отдельные фазы — отдельными
    # trackio-ранами (_selfcheck / _analyze), --all — одно имя (иначе дубли в 0.45.1).
    run_name = TRACKIO_RUN if a.all else (f"{TRACKIO_RUN}_selfcheck" if sc_only
                                          else f"{TRACKIO_RUN}_analyze")
    tr = None
    rc = 3
    try:
        tr = M.Trackio(run_name, cfg_extra())  # ТЗ r3 §6: до self-check (MINOR 4c R2)
        if a.all or a.self_check:
            rc_sc = self_check(tr)
            if rc_sc != 0:
                log(f"E16S_SB4_SELF_CHECK_FAIL rc={rc_sc}")
                tr.finish({"status": "invalid"})
                _write_crash_stub(started_main, ["self_check_failed"], rc_sc)
                _LOGF.close()
                return rc_sc
            if sc_only:
                tr.finish({"status": "ok"})
                _LOGF.close()
                return 0
        if a.analyze or a.all:
            rc = analyze(tr, started_override=started_main)  # analyze сам вызывает tr.finish
    except Exception:
        import traceback
        log("EXCEPTION:\n" + traceback.format_exc())
        if tr is not None:
            tr.finish({"status": "crash"})
        _write_crash_stub(started_main, ["exception"], 3)
        rc = 3
    finally:
        _LOGF.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
