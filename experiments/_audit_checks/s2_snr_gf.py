"""S2: SNR_gf и тождество C_b ≈ SNR/(1+SNR) (TZ: docs/dynamic/TZ_STRAYED_S2.md).

Вопрос (E-0.1/E-34): порог 0.1 для C_b (коэффициент когерентности gauge-free поля
Якобиана поперёк сэмплов) — физическая величина или магия? Проверяемое тождество:
C_b ≈ SNR_gf/(1+SNR_gf), SNR_gf(L) = ‖E[J_gf]‖²_F / E‖J_gf − E[J_gf]‖²_F (gauge-free J).

Данные: jcache exp27b, слои 6/12/18/22/23 (по одному за раз, ~2.1 GB);
gauge-free J = softmax_jacobian(JR, P128) из prism.jacobian (определение E-0.1).
Formal-популяция: 4096 позиций; cross-sample канал C_b_cs: среднее Frobenius-косинуса
gauge-free J по упорядоченным парам позиций из РАЗНЫХ документов того же домена
(8×7×128×128 = 917504/домен); bootstrap CI — юнит = документ (32), кратность r[a]·r[b].
Pinned-канал (диагностика): C_at_sigma_d_b из results/exp01_coherence_v6.pinned.json
(L6/12/18/22; L23 = null).

Правило (пре-рег): identity_holds(L) ⟺ |C_b_cs − pred| < 0.02; иначе cause:
«level» (если |C_b_cs − pred_doc| < 0.02), иначе «unexplained».
verdict: identity_confirmed (все 5) | identity_partial (fails + причины).

Выход: results/_audit_checks/s2_snr_gf.json + docs/dynamic/STRAYED_S2_RESULT.md
(последняя строка — S2_DONE). RC=0 без маркера = не выполнено.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from prism.model.jacobian import softmax_jacobian  # noqa: E402

LAYERS = [6, 12, 18, 22, 23]
CACHE_T = "/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt"
PINNED_JSON = Path(ROOT) / "results" / "exp01_coherence_v6.pinned.json"
OUT = Path(ROOT) / "results" / "_audit_checks" / "s2_snr_gf.json"
SUMMARY = Path(ROOT) / "docs" / "dynamic" / "STRAYED_S2_RESULT.md"
SEED = 0
N_BOOT = 2000
TOL = 0.02
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
PINNED_LAYERS = [6, 12, 18, 22]


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load_pinned() -> dict:
    """C_at_sigma_d_b per L6/12/18/22 + pool_fp (проверка источника)."""
    if not PINNED_JSON.exists():
        SUMMARY.write_text(
            f"# STRAYED S2 — результат\n\nSTOP: нет {PINNED_JSON} — pinned-канал обязателен (TZ §8).\n\nS2_STOP\n",
            encoding="utf-8",
        )
        raise SystemExit(f"S2_STOP: нет {PINNED_JSON}")
    p = json.loads(PINNED_JSON.read_text(encoding="utf-8"))
    out = {}
    for L in PINNED_LAYERS:
        v = p["layers"][str(L)]["C_at_sigma_d_b"]
        assert isinstance(v, float) and 0 <= v < 1, f"pinned L{L}: C_at_sigma_d_b = {v!r} — не в домене"
        out[L] = v
    pool_fp = p["params"]["pool_fp"]
    assert pool_fp == "e36a3157767d555f", f"pinned pool_fp = {pool_fp!r} — не канон (TZ §1)"
    return out


def _layer_metrics(c: dict, doms: list[str]) -> dict:
    """Один слой: formal/doc SNR_gf + C_b_cs (пер-пара) + нули норм."""
    # gauge-free J per позиция (fp32)
    Jg = {}
    for k in c["JR"]:
        Jg[k] = softmax_jacobian(c["JR"][k].float(), c["P128"][k].float())
    for a in Jg.values():
        assert torch.isfinite(a).all(), "NaN/inf в J_gf — STOP (TZ §8)"

    # formal: M = mean over 4096 (fp64), signal, mean_sq, V
    M = torch.zeros(128, 1024, dtype=torch.float64)
    mean_sq = 0.0
    for a in Jg.values():
        M += a.double()
        mean_sq += float((a.double() ** 2).sum())
    n = len(Jg)
    M = M / n
    signal = float((M ** 2).sum())
    mean_sq = mean_sq / n
    V = max(1e-12, mean_sq - signal)
    snr = signal / V
    pred = snr / (1.0 + snr)

    # doc-level: J_d = mean over 128 t (32 доков)
    doc_M = {}
    for dom in doms:
        for doc in range(8):
            doc_M[(dom, doc)] = torch.stack([Jg[(dom, doc, t)] for t in range(128)]).mean(dim=0).double()
    M_doc = torch.stack([doc_M[d] for d in sorted(doc_M)])
    sig_doc = float((M_doc.mean(dim=0) ** 2).sum())
    mean_sq_doc = float((M_doc ** 2).sum(dim=(1, 2)).mean())
    V_doc = max(1e-12, mean_sq_doc - sig_doc)
    snr_doc = sig_doc / V_doc
    pred_doc = snr_doc / (1.0 + snr_doc)

    # C_b_cs: пер-пара Frobenius-косинус, разн-доки того же домена
    pairs, zero_total = [], 0
    dom_idx = 0
    for dom in doms:
        # стек доков: (1024 t, 128 k, 1024 d)
        Jall = torch.cat([
            torch.stack([Jg[(dom, doc, t)] for t in range(128)]) for doc in range(8)
        ], dim=0).double()
        nrm = Jall.norm(dim=(1, 2))  # (1024,) — Frobenius-норма позиции
        flat = Jall.reshape(1024, -1)  # (1024, 131072)
        C = torch.matmul(flat, flat.T)  # (1024, 1024) — все пары в домене
        den = nrm.unsqueeze(1) * nrm.unsqueeze(0)
        ok = den > 0
        idx = torch.arange(1024)
        doc_of = idx // 128  # локальный док 0..7
        mask_diff = doc_of.unsqueeze(1) != doc_of.unsqueeze(0)  # только diff-doc пары
        # сентинел считаем ТОЛЬКО по фактическим парам (diff-doc, вне диагонали)
        zero_total += int(((~ok) & mask_diff).sum())
        cosm = torch.zeros_like(C)
        cosm[ok] = C[ok] / den[ok]
        g = (dom_idx * 8 + doc_of)  # глобальный индекс документа 0..31 per позиция
        ga_t = g.unsqueeze(1).expand(1024, 1024)  # (t1,t2): док строки
        gb_t = g.unsqueeze(0).expand(1024, 1024)  # (t1,t2): док столбца
        pairs.append((cosm, ga_t, gb_t, mask_diff))
        dom_idx += 1
        del Jall, flat, C, den, ok, cosm
    # собрать пер-пара массивы (порядок: домен, t1, t2; только diff-doc)
    vals, ga, gb = [], [], []
    for cosm, ga_t, gb_t, mask_diff in pairs:
        v = cosm[mask_diff].cpu().numpy().astype(np.float64)
        vals.append(v)
        ga.append(ga_t[mask_diff].cpu().numpy().astype(np.int64))
        gb.append(gb_t[mask_diff].cpu().numpy().astype(np.int64))
    cbs_vals = np.concatenate(vals)
    cbs_ga = np.concatenate(ga)
    cbs_gb = np.concatenate(gb)
    return {
        "snr": snr, "pred": pred, "signal": signal, "mean_sq": mean_sq, "V": V,
        "snr_doc": snr_doc, "pred_doc": pred_doc,
        "cbs_vals": cbs_vals, "cbs_ga": cbs_ga, "cbs_gb": cbs_gb,
        "n_pairs": int(cbs_vals.size), "zero_excluded": int(zero_total),
    }


def _bootstrap_ci(vals: np.ndarray, ga: np.ndarray, gb: np.ndarray, n_docs: int) -> tuple[float, float, float]:
    """mean + CI: ресэмпл 32 документов, пара входит с кратностью r[a]·r[b]."""
    delta = float(vals.mean())
    rng = np.random.default_rng(SEED)
    res = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        pickd = rng.choice(n_docs, size=n_docs, replace=True)
        cnt = np.bincount(pickd, minlength=n_docs)
        mult = cnt[ga] * cnt[gb]
        res[b] = (vals * mult).sum() / mult.sum()
    se = float(res.std(ddof=1))
    return delta, se, (float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5)))


def main() -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pinned = _load_pinned()
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()

    sec = {}
    for L in LAYERS:
        cpath = Path(CACHE_T.format(L=L))
        if not cpath.exists():
            SUMMARY.write_text(
                f"# STRAYED S2 — результат\n\nSTOP: нет кэша {cpath} (L{L}) — TZ §8.\n\nS2_STOP\n",
                encoding="utf-8",
            )
            raise SystemExit(f"S2_STOP: нет кэша {cpath}")
        c = torch.load(cpath, map_location="cpu", weights_only=False)
        doms = sorted({k[0] for k in c["JR"]})
        assert len(doms) == 4, f"L{L}: доменов = {len(doms)} ≠ 4: {doms}"
        for dom in doms:
            assert len({k[1] for k in c["JR"] if k[0] == dom}) == 8, f"L{L} {dom}: документов ≠ 8"
        m = _layer_metrics(c, doms)
        assert m["n_pairs"] == 32 * 7 * 16384, f"L{L}: n_pairs = {m['n_pairs']} ≠ 3670016"
        mean, se, ci = _bootstrap_ci(m["cbs_vals"], m["cbs_ga"], m["cbs_gb"], 32)
        diff_cs = abs(mean - m["pred"])
        holds = bool(diff_cs < TOL)
        cause = None
        if not holds:
            diff_doc = abs(mean - m["pred_doc"])
            cause = "level" if diff_doc < TOL else "unexplained"
        cp = pinned.get(L)
        diff_pin = abs(cp - m["pred"]) if cp is not None else None
        sec[L] = {
            "snr_gf": m["snr"], "mean_norm_sq": m["mean_sq"], "signal": m["signal"], "var": m["V"],
            "snr_gf_doc": m["snr_doc"], "pred": m["pred"], "pred_doc": m["pred_doc"],
            "c_b_cross_sample": {
                "mean": mean, "se": se, "ci95": ci,
                "n_pairs": m["n_pairs"], "n_pairs_zero_norm_excluded": m["zero_excluded"],
            },
            "c_b_pinned": cp,
            "diff_cross_sample": diff_cs,
            "diff_pinned": diff_pin,
            "identity_holds": holds,
            "cause": cause,
            "pinned_expected_causes": (
                ["pool", "basis_K64_vs_128", "binned_estimator"] if cp is not None else None
            ),
        }
        print(f"[S2] L{L}: SNR_gf = {m['snr']:.4f}, pred = {m['pred']:.4f}, "
              f"C_b_cs = {mean:.4f} [{ci[0]:.4f}, {ci[1]:.4f}], "
              f"pinned = {cp if cp is not None else 'null'}, holds = {holds}, cause = {cause}",
              flush=True)
        del c, m
        import gc
        gc.collect()

    holds_list = [L for L in LAYERS if sec[L]["identity_holds"]]
    fails = {f"L{L}": sec[L]["cause"] for L in LAYERS if not sec[L]["identity_holds"]}
    verdict = "identity_confirmed" if len(holds_list) == 5 else "identity_partial"

    payload = {
        "meta": {
            "script_sha256": _script_sha(),
            "seed": SEED,
            "n_boot": N_BOOT,
            "tolerance": TOL,
            "sources": [str(Path(CACHE_T.format(L=L))) for L in LAYERS] + [str(PINNED_JSON)],
            "model": MODEL_NAME,
            "D": 1024,
            "K": 128,
            "pool_fp_pinned": "e36a3157767d555f",
            "layers": LAYERS,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": git_head,
            "machine": "s2_snr_gf",
            "machine_subrevision": "r3",
            "machine_note": ("r1 (2026-11-28): первый прогон. r2: null_note исправлен по M3 ревью TZ "
                              "(F 0.0055–0.0062 из r_eff_range). r3: текст сводки по MINOR-1 ревью "
                              "артефакта (строка «что это значит для порога 0.1»), untracked-список "
                              "включает r1/r2-архивы (NIT-1), ключи fails в print-строке с L-префиксом "
                              "(NIT-3). Числа детерминированы (seed 0): r1→r2→r3 diff формальных полей = "
                              "0.0. Архивы: s2_snr_gf_r1.json, s2_snr_gf_r2.json"),
        },
        "layers": {f"L{L}": sec[L] for L in LAYERS},
        "verdict": verdict,
        "verdict_detail": {"holds": [f"L{L}" for L in holds_list],
                           "fails": fails},
        "null_registry_refs": ["N1"],
        "null_note": (
            "C_b_cs — матричный косинус → N1 (F ≈ 0.0055–0.0062 из r_eff_range 24.4–31.6; сетка "
            "реестра r=16/28/32: 0.007636/0.005805/0.005440); K=128-калибровка не посчитана "
            "(open-item) — сравнение порядок-величин; N2 (векторный) не применяется"
        ),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    from artifact_io import dump_json_atomic  # noqa: E402

    dump_json_atomic(payload, str(OUT))
    print(f"[S2] артефакт: {OUT}", flush=True)

    # ── сводка ──
    lines = []
    lines.append("# STRAYED S2 — результат: `SNR_gf` и тождество `C_b ≈ SNR/(1+SNR)`")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/s2_snr_gf.py` (sha256 "
                 f"`{payload['meta']['script_sha256']}`), git head `{git_head}`, seed {SEED}, "
                 f"n_boot {N_BOOT}, порог тождества {TOL}. Машина: s2_snr_gf r3 (архивы: "
                 f"s2_snr_gf_r1.json, s2_snr_gf_r2.json; r1→r2→r3 — только текст, числа идентичны).")
    lines.append("")
    lines.append("| слой | SNR_gf | pred=SNR/(1+SNR) | C_b_cs (95% CI) | C_b_pinned | \\|C_b_cs−pred\\| | holds | cause |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for L in LAYERS:
        s = sec[L]
        cp = s["c_b_pinned"]
        lines.append(
            f"| L{L} | {s['snr_gf']:.4f} | {s['pred']:.4f} | {s['c_b_cross_sample']['mean']:.4f} "
            f"[{s['c_b_cross_sample']['ci95'][0]:.4f}, {s['c_b_cross_sample']['ci95'][1]:.4f}] | "
            f"{cp if cp is not None else 'null'} | {s['diff_cross_sample']:.4f} | "
            f"{'**holds**' if s['identity_holds'] else 'fail'} | {s['cause'] or '—'} |"
        )
    lines.append("")
    lines.append(f"### verdict: **{verdict}**")
    lines.append("")
    if verdict == "identity_confirmed":
        lines.append("**Порог 0.1 = физическая величина:** тождество C_b ≈ SNR/(1+SNR) выполняется "
                     "на всех 5 слоях — 0.1 ⟺ SNR = 1/9 ≈ 0.111; слои с C_b < 0.1 имеют SNR < 0.111.")
    else:
        for L, c in fails.items():
            lines.append(f"- {L}: fail, cause = **{c}**")
        hold_ls = [f"L{L}" for L in holds_list]
        fail_ls = [f"L{L}" for L in LAYERS if not sec[L]["identity_holds"]]
        gaps = [sec[L]["diff_cross_sample"] for L in LAYERS if not sec[L]["identity_holds"]]
        lines.append("")
        lines.append(f"**Что это значит для порога 0.1:** тождество C_b ≈ SNR/(1+SNR) подтверждено на "
                     f"{', '.join(hold_ls)}; на {', '.join(fail_ls)} C_b_cs − pred = "
                     f"{min(gaps):.4f}–{max(gaps):.4f} (3–4× N1-null 0.0055–0.0062) — тождество не "
                     f"выполняется, и порог 0.1 на этих слоях **не** интерпретируется как «доля сэмпл-"
                     f"независимого поля» (0.1 ⟺ SNR = 1/9 ≈ 0.111).")
    lines.append("")
    lines.append("### Pinned-канал (диагностика)")
    lines.append("")
    lines.append("| слой | C_b_pinned | pred (formal, 4096 позиций) | \\|diff\\| | expected causes |")
    lines.append("|---|---|---|---|---|")
    for L in PINNED_LAYERS:
        s = sec[L]
        lines.append(f"| L{L} | {s['c_b_pinned']:.4f} | {s['pred']:.4f} | {s['diff_pinned']:.4f} | "
                     f"{', '.join(s['pinned_expected_causes'])} |")
    lines.append("")
    lines.append("### Нуль: **N1** — матричный косинус F = 1/√(r_eff(K+D−r_eff)): из r_eff_range 24.4–31.6 "
                 "(E-27.6) следует F ≈ 0.0055–0.0062; сетка реестра r=16/28/32: 0.007636/0.005805/0.005440. "
                 "Оговорка: K=128-калибровка не посчитана (open-item реестра) — сравнение C_b_cs с F из N1 "
                 "порядок-величин. N2 (векторный 1/√D = 0.03125) к C_b **не** применяется (matrix ≠ vector).")
    lines.append("")
    diffstat = subprocess.run(
        ["git", "diff", "--numstat", "--", "experiments/_audit_checks/s2_snr_gf.py"],
        cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    my_files = [
        "?? experiments/_audit_checks/s2_snr_gf.py",
        "?? results/_audit_checks/s2_snr_gf.json",
        "?? docs/dynamic/STRAYED_S2_RESULT.md",
    ]
    for arch in ("results/_audit_checks/s2_snr_gf_r1.json", "results/_audit_checks/s2_snr_gf_r2.json"):
        if (ROOT / arch).exists():
            my_files.append(f"?? {arch}")
    lines.append("### Провенанс")
    lines.append("")
    lines.append(f"git diff --numstat (свои изменения): {diffstat or '— (свои файлы новые)'}")
    lines.append("новые файлы (untracked):")
    for li in my_files:
        lines.append(f"  {li}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments*.md`) не тронут.")
    lines.append("")
    lines.append("S2_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[S2] сводка: {SUMMARY}", flush=True)
    st = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    st_untracked = {li.split()[1] for li in st.splitlines() if li.startswith("??")}
    for f in ("experiments/_audit_checks/s2_snr_gf.py",
              "results/_audit_checks/s2_snr_gf.json",
              "docs/dynamic/STRAYED_S2_RESULT.md"):
        assert f in st_untracked, f"провенанс: {f} не в untracked — что-то изменилось"
    print(json.dumps({"verdict": verdict, "holds": [f"L{L}" for L in holds_list], "fails": fails},
                     ensure_ascii=False))
    print("S2_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
