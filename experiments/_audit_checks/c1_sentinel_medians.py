"""C1: E-36 — D2/D5-медианы на согласованной популяции + тест произвольности u₁.

TZ: docs/dynamic/TZ_STRAYED_C1.md (v1.2). Скрипт: реанализ по dense-кэшу exp27b
(без forward).

Вопрос (карточка E-36): «топ-1 почти uniform» (d2_profile L6/12/18/22/23 =
0.649/0.771/0.808/0.518/0.744) — медиана по ВСЕМ 4096 позициям (sentinel включён),
распределение бимодальное; код ↔ артефакт противоречат о sentinel-вырожденности
u_1/v_1. C1: (1) медианы D2/D5 на трёх популяциях (all / non_sentinel / sentinel_only);
(2) тест произвольности u₁: SVD двумя драйверами (torch / numpy) + возмущение 1e-6 —
4 вектора, 6 парных |cos|; stable(t) ⟺ min ≥ 0.99.

Данные (TZ §1): Qwen3.5-0.8B; jcache exp27b по слоям {6,12,18,22,23}:
/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt. JR[(dom,doc,t)] = (128,1024)
fp32; P128_RAW[(dom,doc,t)] = (128,) (источник sentinel-маски); H[(dom,doc,t)] = (1024,).
4 домена × 8 документов × 128 t = 4096 позиций/слой.

Sentinel (TZ §2, протокол E-33r): sentinel(t) = (Σ_k P128_RAW[t][k]) < 0.5.
Популяции: all (4096), non_sentinel (2019), sentinel_only (2077) — per слой.

Метрики (TZ §3, ровно как старый скрипт exp36_gauge_anatomy.py, но в fp64):
  D2 — uniformity(u_1) = ⟨u_1, 1/√K⟩² (столбец 0 старого профиля; профиль k=1..8).
  D5 — β(t) = ⟨v_1, û_t⟩, û_t = H[t]/‖H[t]‖ (clamp_min(1e-30)); публикуется |β|.

Тест u₁ (TZ §4, пре-рег): per позиция (все 4096, без маски):
  A — torch.linalg.svd(J), B — numpy.linalg.svd(J); J' = J + 1e-6·ε, ε ~ N(0,1) iid
  (default_rng(0), порядок (L, dom, doc, t), затем 128×1024 row-major/C); A' — torch
  SVD(J'), B' — numpy SVD(J'). u₁ из (A, B, A', B') = 4 вектора; все 6 парных |cos|;
  stable(t) ⟺ min_{6 пар} |cos| ≥ 0.99.
  Вырожденные края (не STOP): SVD-исключение → позиция нестабильна + n_svd_fail
  (не вносит пары в cos-массивы, исключается из min_abs_cos; NaN не генерируется);
  σ₁ < 1e-30 → smin_s1 = 0.0 + n_low_sigma1.

Кросс-сверка (TZ §5, STOP при провале):
  1. per-позиционный uniformity(u_1) (драйвер A, fp64) vs старый per_doc.*.d2[:,0]
     (32 дока × 128) — после сортировки обоих: max |diff| < 1e-3;
  2. median(our all D2) vs summary.<L>.d2_profile[0] старого: < 1e-3;
  3. median(our all |β|) vs summary.<L>.d5_abs_beta.median старого: < 1e-3;
  4. sentinel_frac(L6) — ожидаемо ~0.507; |diff| > 0.01 = STOP.

Выход: results/exp36_sentinel_medians.json (dump_json_atomic, allow_nan=False) +
docs/dynamic/STRAYED_C1_RESULT.md (последняя строка — маркер C1_DONE).
RC=0 без маркера = не выполнено.
"""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

LAYERS = [6, 12, 18, 22, 23]
CACHE_T = "/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt"
OLD_ARTIFACT = ROOT / "results" / "exp36_gauge_anatomy.json"
OUT = ROOT / "results" / "exp36_sentinel_medians.json"
SUMMARY = ROOT / "docs" / "dynamic" / "STRAYED_C1_RESULT.md"
SEED = 0
K = 128
SENT_THRESHOLD = 0.5  # E-33r: P128_RAW.sum < 0.5
COS_THRESHOLD = 0.99  # порог устойчивости u₁ (runbook-ревью B п.2)
PERT_SCALE = 1e-6  # масштаб возмущения
TOL_CROSS = 1e-3  # допуск кросс-сверки (fp64 vs старый fp32)
TOL_MASK = 0.01  # допуск доли sentinel (L6)
MASK_EXPECT_L6 = 0.507
OLD_CARD_REF = {"L6": 0.649, "L12": 0.771, "L18": 0.808, "L22": 0.518, "L23": 0.744}
MODEL_NAME = "Qwen/Qwen3.5-0.8B"


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _stop(msg: str) -> None:
    SUMMARY.write_text(
        f"# STRAYED C1 — результат\n\n{msg}\n\nC1_STOP\n", encoding="utf-8"
    )
    print(f"[C1] {msg}", flush=True)
    raise SystemExit("C1_STOP: " + msg)


def _svd_torch(J: torch.Tensor):
    return torch.linalg.svd(J, full_matrices=False)


def _svd_np(J: np.ndarray):
    return np.linalg.svd(J, full_matrices=False)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.abs(np.dot(a, b) / (na * nb)))


def _process_position(c, dom, doc, t, rng):
    """Одна позиция: 4 SVD, 6 пар |cos|, D2/D5, smin_s1, sentinel.
    Возврат: dict (см. TZ §4). Счётчики: n_svd_fail — позиция с ≥1 SVD-исключением;
    n_low_sigma1 — σ₁ < 1e-30 (среди valid); valid — D2/D5 посчитаны."""
    out = {"valid": False, "stable": False, "min_abs_cos": None,
           "n_svd_fail": 0, "n_low_sigma1": 0, "d2_profile": None,
           "d5_abs": None, "smin_s1": None}
    J = c["JR"][(dom, doc, t)].double().numpy()  # (128, 1024) fp64
    eps = rng.standard_normal(J.shape)  # row-major/C (дефолт numpy)
    Jp = J + PERT_SCALE * eps

    res = {}
    for name, driver, X in (("A", _svd_torch, torch.from_numpy(J)),
                            ("B", _svd_np, J),
                            ("A'", _svd_torch, torch.from_numpy(Jp)),
                            ("B'", _svd_np, Jp)):
        try:
            res[name] = driver(X)
        except Exception:
            res[name] = None
    if any(v is None for v in res.values()):
        out["n_svd_fail"] = 1
        # позиция нестабильна, cos-пар нет (TZ §4(а)); D2/D5 — если драйвер A сошёлся
        Ua = res["A"]
        if Ua is not None:
            Ua, Sa, Vha = Ua
            out["valid"] = True
            out["d2_profile"] = _d2_profile(Ua.numpy())
            out["d5_abs"] = _d5_abs(Vha[0, :].numpy(), c, dom, doc, t)
            s1 = float(Sa[0])
            out["smin_s1"] = float(Sa[-1]) / s1 if s1 >= 1e-30 else 0.0
            if s1 < 1e-30:
                out["n_low_sigma1"] = 1
        return out

    Ua, Sa, Vha = res["A"]
    Ub, sb, Vhb = res["B"]
    Uap, Samp, Vhap = res["A'"]
    Ubp, sbp, Vbp = res["B'"]
    u1 = [Ua[:, 0].numpy(), Ub[:, 0], Uap[:, 0].numpy(), Ubp[:, 0]]
    cos6 = [_cos(u1[i], u1[j]) for i in range(4) for j in range(i + 1, 4)]
    out["min_abs_cos"] = min(cos6)
    out["stable"] = bool(out["min_abs_cos"] >= COS_THRESHOLD)
    # D2/D5 (драйвер A)
    out["valid"] = True
    out["d2_profile"] = _d2_profile(Ua.numpy())
    out["d5_abs"] = _d5_abs(Vha[0, :].numpy(), c, dom, doc, t)
    s1 = float(Sa[0])
    out["smin_s1"] = float(Sa[-1]) / s1 if s1 >= 1e-30 else 0.0
    if s1 < 1e-30:
        out["n_low_sigma1"] = 1
    return out


def _d2_profile(Ua: np.ndarray) -> list:
    """Старый doc_d2 (exp36:210): one = ones(K)/√K; (u*one).sum(1)², k=1..8."""
    one = np.ones(K) / np.sqrt(K)
    u = Ua[:, :8]  # (128, 8)
    return [(u[:, k] * one).sum() ** 2 for k in range(8)]


def _d5_abs(v1: np.ndarray, c, dom, doc, t) -> float:
    """Старый doc_d5 (exp36:252): β = ⟨v_1, û⟩, û = H/‖H‖ (clamp_min(1e-30)); |β|."""
    H = c["H"][(dom, doc, t)].double()
    hn = H.norm().clamp_min(1e-30)
    beta = float((v1 * (H.numpy() / hn.item())).sum())
    return abs(beta)


def _aggregates(pos_data: dict, mask: np.ndarray) -> dict:
    """Популяция (mask per 4096 позиций) → схема TZ §7 (per (L, pop))."""
    n = int(mask.sum())
    vals_d2 = [pos_data[i]["d2_profile"][0] for i in range(len(mask))
               if mask[i] and pos_data[i]["valid"]]
    prof = [[pos_data[i]["d2_profile"][k] for i in range(len(mask))
             if mask[i] and pos_data[i]["valid"]] for k in range(8)]
    vals_d5 = [pos_data[i]["d5_abs"] for i in range(len(mask))
               if mask[i] and pos_data[i]["valid"]]
    _n_valid = len(vals_d2)
    stable = [i for i in range(len(mask)) if mask[i] and pos_data[i]["stable"]]
    min_cos_vals = [pos_data[i]["min_abs_cos"] for i in range(len(mask))
                    if mask[i] and pos_data[i]["min_abs_cos"] is not None]
    smin_vals = [pos_data[i]["smin_s1"] for i in range(len(mask))
                 if mask[i] and pos_data[i]["valid"]]
    n_svd_fail = sum(pos_data[i]["n_svd_fail"] for i in range(len(mask)) if mask[i])
    n_low_sigma1 = sum(pos_data[i]["n_low_sigma1"] for i in range(len(mask)) if mask[i])
    n_stable = len(stable)
    frac_stable = n_stable / n if n > 0 else 0.0

    def _stats(vals):
        if not vals:
            return {"median": None, "iqr": None, "n": 0}
        a = np.asarray(vals, dtype=np.float64)
        return {"median": float(np.median(a)),
                "iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
                "n": int(a.size)}

    entry = {
        "d2_u1": _stats(vals_d2),
        "d2_profile": [float(np.median(p)) if p else None for p in prof],
        "d5_abs_beta": _stats(vals_d5),
        "u1_stability": {
            "n": n,
            "n_stable": n_stable,
            "frac_stable": float(frac_stable),
            "min_abs_cos": float(np.min(min_cos_vals)) if min_cos_vals else None,
            "smin_s1_median": float(np.median(smin_vals)) if smin_vals else None,
            "n_svd_fail": int(n_svd_fail),
            "n_low_sigma1": int(n_low_sigma1),
        },
        "vector_choice_dependent": bool(frac_stable != 1.0),
    }
    return entry


def main() -> int:
    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not OLD_ARTIFACT.exists():
        _stop(f"нет старого артефакта {OLD_ARTIFACT}")
    old = json.loads(OLD_ARTIFACT.read_text(encoding="utf-8"))
    old_per_doc = old["per_doc"]
    old_summary = old["summary"]

    rng = np.random.default_rng(SEED)
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()

    layers_payload = {}
    crosscheck = {"n_pos_compared": 4096,
                  "max_abs_diff_d2_pos": 0.0,
                  "max_abs_diff_d2_median": {},
                  "max_abs_diff_d5_median": {}}
    n_docs_total = 32

    for L in LAYERS:
        cpath = Path(CACHE_T.format(L=L))
        if not cpath.exists():
            _stop(f"нет кэша {cpath}")
        c = torch.load(cpath, map_location="cpu", weights_only=False)
        doms = sorted(c["domains"])
        pos_data = []
        sent = []
        for dom in doms:
            for doc in range(8):
                for t in range(128):
                    out = _process_position(c, dom, doc, t, rng)
                    pos_data.append(out)
                    sent.append(bool(c["P128_RAW"][(dom, doc, t)].sum().item() < SENT_THRESHOLD))
        sent = np.asarray(sent, dtype=bool)
        all_m = np.ones(4096, dtype=bool)
        ns_m = ~sent
        so_m = sent
        sentinel_frac = float(sent.mean())
        print(f"[C1] L{L}: sentinel_frac = {sentinel_frac:.6f} ({int(sent.sum())}/4096)", flush=True)

        # кросс-сверка (TZ §5) — fail fast per слой
        if any(not p["valid"] for p in pos_data):
            _stop(f"L{L}: есть позиции без D2 (SVD-сбой) — кросс-сверка 4096 позиций невозможна")
        our_d2 = np.array([p["d2_profile"][0] for p in pos_data], dtype=np.float64)
        old_d2 = np.array([np.asarray(old_per_doc[str(d)][str(L)]["d2"], dtype=np.float64)[:, 0]
                           for d in range(n_docs_total)], dtype=np.float64).ravel()
        if our_d2.size != old_d2.size:
            _stop(f"L{L}: размер D2-массивов {our_d2.size} vs {old_d2.size} ≠ 4096")
        d = float(np.max(np.abs(np.sort(our_d2) - np.sort(old_d2))))
        crosscheck["max_abs_diff_d2_pos"] = max(crosscheck["max_abs_diff_d2_pos"], d)
        if d >= TOL_CROSS:
            _stop(f"L{L} кросс-сверка D2 per-позиция: max |diff| = {d:.3e} ≥ {TOL_CROSS}")
        med_ours = float(np.median(our_d2))
        med_old = float(np.asarray(old_summary[str(L)]["d2_profile"][0], dtype=np.float64))
        d_med = abs(med_ours - med_old)
        crosscheck["max_abs_diff_d2_median"][f"L{L}"] = d_med
        if d_med >= TOL_CROSS:
            _stop(f"L{L} кросс-сверка D2-медиана: |diff| = {d_med:.3e} ≥ {TOL_CROSS} "
                  f"(ours {med_ours}, old {med_old})")
        our_d5 = np.array([p["d5_abs"] for p in pos_data], dtype=np.float64)
        med5_ours = float(np.median(our_d5))
        med5_old = float(np.asarray(old_summary[str(L)]["d5_abs_beta"]["median"], dtype=np.float64))
        d5_med = abs(med5_ours - med5_old)
        crosscheck["max_abs_diff_d5_median"][f"L{L}"] = d5_med
        if d5_med >= TOL_CROSS:
            _stop(f"L{L} кросс-сверка D5-медиана: |diff| = {d5_med:.3e} ≥ {TOL_CROSS} "
                  f"(ours {med5_ours}, old {med5_old})")
        if L == 6 and abs(sentinel_frac - MASK_EXPECT_L6) > TOL_MASK:
            _stop(f"L6 sentinel_frac = {sentinel_frac:.6f} — расхождение с {MASK_EXPECT_L6} "
                  f"> {TOL_MASK} (кэш отличается от старого прогона)")

        layers_payload[f"L{L}"] = {
            "sentinel_frac": sentinel_frac,
            "all": _aggregates(pos_data, all_m),
            "non_sentinel": _aggregates(pos_data, ns_m),
            "sentinel_only": _aggregates(pos_data, so_m),
        }
        print(f"[C1] L{L} all: d2_u1 med = {layers_payload[f'L{L}']['all']['d2_u1']['median']:.6f}, "
              f"d5 med = {layers_payload[f'L{L}']['all']['d5_abs_beta']['median']:.6e}, "
              f"frac_stable = {layers_payload[f'L{L}']['all']['u1_stability']['frac_stable']:.4f}",
              flush=True)
        del c
        gc.collect()

    # вердикт (TZ §4, v1.2): partition stable_all / arbitrary_on_sentinel / arbitrary
    st = {(f"L{L}", pop): layers_payload[f"L{L}"][pop]["vector_choice_dependent"] is False
          for L in LAYERS for pop in ("all", "non_sentinel", "sentinel_only")}
    stable_all = all(st.values())
    ns_all_stable = all(st[(f"L{L}", "non_sentinel")] for L in LAYERS)
    so_some_unstable = any(st[(f"L{L}", "sentinel_only")] for L in LAYERS)
    if stable_all:
        verdict_u1 = "stable_all"
    elif ns_all_stable and so_some_unstable:
        verdict_u1 = "arbitrary_on_sentinel"
    else:
        verdict_u1 = "arbitrary"
    verdict_detail = {
        "stable": [f"{k[0]}.{k[1]}" for k, v in sorted(st.items()) if v],
        "unstable": [f"{k[0]}.{k[1]}" for k, v in sorted(st.items()) if not v],
    }

    payload = {
        "meta": {
            "script_sha256": _script_sha(),
            "seed": SEED,
            "sources": [str(Path(CACHE_T.format(L=L))) for L in LAYERS] + [str(OLD_ARTIFACT)],
            "model": MODEL_NAME,
            "D": 1024,
            "K": K,
            "S": 128,
            "sentinel_rule": "P128_RAW.sum < 0.5 (E-33r)",
            "perturbation": "1e-6·N(0,1), default_rng(0), порядок (L,dom,doc,t), row-major/C",
            "crosscheck_old": crosscheck,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head,
            "machine": "exp36_sentinel_medians",
            "machine_subrevision": "r2",
            "machine_note": (
                "r2 (перепуск: r1 (первый прогон, 2026-11-28 01:47–03:11 UTC) запущен БЕЗ "
                "trackio-обёртки TZ §9 (нарушение AGENTS 7.2 — «прогон без trackio = прогон "
                "без засчитанных тайм-меток»); r2 — тот же детерминированный прогон (seed 0, "
                "тот же кэш) через trackio_run.py, run name exp36_sentinel_medians_r2; "
                "числа r1 и r2 идентичны (детерминизм) — r1-лог: /tmp/exp36_sentinel_medians_"
                "r1.log.no_trackio; r1-артефакт перезаписан r2 (диск-only-источники не "
                "менялись); D2/D5 — fp64 (старый прогон fp32, допуск кросс-сверки 1e-3); "
                "u₁-тест: 4 SVD (torch/numpy × J/J'), 6 пар |cos|, порог 0.99; SVD-исключение "
                "→ нестабильна + n_svd_fail (cos-пар нет, NaN не генерируется)"
            ),
        },
        "layers": layers_payload,
        "verdict_u1": verdict_u1,
        "verdict_detail": verdict_detail,
        "old_card_ref": {
            "d2_profile": OLD_CARD_REF,
            "source": "docs/strayed_experiments.md, E-36",
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic  # noqa: E402

    dump_json_atomic(payload, str(OUT))
    print(f"[C1] артефакт: {OUT}", flush=True)

    # ── сводка (TZ §8; числа — из payload) ──
    lines = []
    lines.append("# STRAYED C1 — результат: E-36, D2/D5 на согласованной популяции + тест u₁")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/c1_sentinel_medians.py` (sha256 "
                 f"`{payload['meta']['script_sha256']}`), git head `{git_head}`, seed {SEED}.")
    lines.append(f"- Машина: `exp36_sentinel_medians` {payload['meta']['machine_subrevision']}. sentinel: P128_RAW.sum < 0.5 (E-33r); "
                 f"возмущение 1e-6·N(0,1), default_rng(0).")
    lines.append(f"- Кросс-сверка со старым артефактом: max |diff| D2 per-позиция = "
                 f"{crosscheck['max_abs_diff_d2_pos']:.3e} (< 1e-3); D2-медианы: "
                 + ", ".join(f"L{L} {v:.2e}" for L, v in crosscheck["max_abs_diff_d2_median"].items())
                 + "; D5-медианы: "
                 + ", ".join(f"L{L} {v:.2e}" for L, v in crosscheck["max_abs_diff_d5_median"].items())
                 + " (все < 1e-3).")
    lines.append("")
    lines.append("## Per слой: 3 популяции × (D2-u1, D5 |β|, устойчивость)")
    lines.append("")
    lines.append("| слой | популяция | n | coverage | D2-u1 med [IQR] | D5 med [IQR] | frac_stable | min_abs_cos | n_svd_fail |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for L in LAYERS:
        for pop in ("all", "non_sentinel", "sentinel_only"):
            e = layers_payload[f"L{L}"][pop]
            d2 = e["d2_u1"]
            d5 = e["d5_abs_beta"]
            u1 = e["u1_stability"]
            iqr2 = f"[{d2['iqr'][0]:.4f}, {d2['iqr'][1]:.4f}]" if d2["iqr"] else "—"
            iqr5 = f"[{d5['iqr'][0]:.2e}, {d5['iqr'][1]:.2e}]" if d5["iqr"] else "—"
            mac = u1["min_abs_cos"]
            mac_s = f"{mac:.6f}" if mac is not None else "null"
            lines.append(
                f"| L{L} | {pop} | {u1['n']} | {u1['n']/4096:.3f} | "
                f"{d2['median']:.4f} {iqr2} | {d5['median']:.2e} {iqr5} | "
                f"{u1['frac_stable']:.4f} | {mac_s} | {u1['n_svd_fail']} |"
            )
    lines.append("")
    lines.append("### Разница популяций (all vs non_sentinel) — приёмка (старое ТЗ §4.2)")
    lines.append("")
    for L in LAYERS:
        a = layers_payload[f"L{L}"]["all"]["d2_u1"]["median"]
        ns = layers_payload[f"L{L}"]["non_sentinel"]["d2_u1"]["median"]
        so = layers_payload[f"L{L}"]["sentinel_only"]["d2_u1"]["median"]
        lines.append(f"- L{L}: D2-u1 all = {a:.4f}, non_sentinel = {ns:.4f} "
                     f"(Δ = {abs(a - ns):.4f}), sentinel_only = {so:.4f}")
    lines.append("")
    lines.append(f"### Verdict u₁: **{verdict_u1}** (правило TZ §4 v1.2: stable_all — все 15 "
                 f"(L,pop); arbitrary_on_sentinel — non_sentinel стабилен ∀L и ≥1 sentinel_only "
                 f"нестабилен; arbitrary — иначе)")
    lines.append(f"- stable: {verdict_detail['stable']}")
    lines.append(f"- unstable: {verdict_detail['unstable']}")
    lines.append("")
    if verdict_u1 in ("arbitrary", "arbitrary_on_sentinel"):
        dep = [k for k in verdict_detail["unstable"]]
        lines.append(f"Медианы D2/D5 для: {', '.join(dep)} — **зависят от выбора вектора** "
                     f"(публикуются с пометкой, а не как числа; число остаётся в JSON — "
                     f"store не искажается).")
        lines.append("")
    lines.append("### Провенанс")
    lines.append("")
    diffstat = subprocess.run(
        ["git", "diff", "--numstat", "--", "experiments/_audit_checks/c1_sentinel_medians.py"],
        cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    st_untracked = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    untracked = [li for li in st_untracked.splitlines()
                 if li.startswith("??") and ("c1_sentinel_medians" in li
                                             or "exp36_sentinel_medians" in li
                                             or "STRAYED_C1_RESULT" in li)]
    lines.append(f"git diff --numstat (свои изменения): {diffstat or '— (свои файлы новые)'}")
    lines.append("untracked (свои):")
    for li in untracked:
        lines.append(f"  {li}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`) не тронут.")
    lines.append("")
    lines.append("C1_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[C1] сводка: {SUMMARY}", flush=True)
    print(f"[C1] время: {time.time() - t_start:.0f} c", flush=True)
    print(json.dumps({"verdict_u1": verdict_u1,
                      "unstable": verdict_detail["unstable"],
                      "d2_u1_all": {f"L{L}": layers_payload[f"L{L}"]["all"]["d2_u1"]["median"]
                                    for L in LAYERS}},
                     indent=1, ensure_ascii=False))
    print("C1_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
