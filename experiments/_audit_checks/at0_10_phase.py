#!/usr/bin/env python3
"""AT0_10 — «Есть ли фаза»: per-doc VAR-1 (PCA-8) на L6/L12/L18 (disk-only).

Пре-рег: docs/dynamic/TZ_AT0_10_phase.md (правило решения PHASE_COHERENT /
PHASE_DOC_SPECIFIC / NO_PHASE + excess над shuf-нулём — зафиксированы ДО прогона).
Данные: кэши E-27b jc_a L6/L12/L18 (Qwen3.5-0.8B, params_raw), 4096 ключей
(dom, doc, pos), mmap, ноль форвардов.

Вопрос: период ≈ 13 шага из AT0_9 (VAR-1 на СПУЛЕ) — внутренняя per-doc динамика
или артефакт средств? L18 — контроль (короткого периода быть не должно).

Запуск (только так):
  setsid nohup ./run_one.sh at0_10 "python3 experiments/trackio_run.py at0_10_phase \
      --rev r1 --seed 10 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_10_phase.py" < /dev/null &

Само-аудит (AGENTS.md):
1. одна статистика на всех сторонах: real/shuf/phase фитаются ОДНОЙ функцией fit_var;
2. guard'ы: док < 16 позиций — skip с флагом; нулевая дисперсия — lstsq=0, |λ|=0,
   нет периода (нет деления на 0);
3. каскад: все значения float/None; None только «пары нет»;
4. артефакт — dump_json_atomic(payload, OUT);
5. контроли (shuf, phase, floor) печатаются ПЕРВЫМИ;
6. сиды per-doc детерминированы (10 + doc_idx*1009 + L).
"""
import os
import sys
import time
import hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

OUT = os.path.join(ROOT, "results/_audit_checks/at0_10_phase.json")
JC = {6: "/data/stage/jc_a/exp27b_jcache_L6.pt",
      12: "/data/stage/jc_a/exp27b_jcache_L12.pt",
      18: "/data/stage/jc_a/exp27b_jcache_L18.pt"}
SEED = 10
NDIM = 8            # PCA-8 per-doc (127 пар × 8 = 64 параметра — определено)
WIN_LO, WIN_HI = 8.0, 20.0     # окно периода a priori (AT0_9: 13.4 / 13.9)
MOD_LO, MOD_HI, ARG_LO = 0.3, 1.5, 0.05
MIN_POS = 16

LAYERS = [int(x) for x in os.environ.get("AT10_LAYERS", "").split(",") if x] or sorted(JC)
MAXDOCS = int(os.environ.get("AT10_MAXDOCS", "0"))   # смоук: ограничить число доков


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_docs(L):
    """{(dom,docidx): H[128,1024]} — только H, по одному файлу за раз (mmap)."""
    t0 = time.time()
    d = torch.load(JC[L], map_location="cpu", mmap=True, weights_only=False)
    assert int(d["D"]) == 1024, (L, d.get("D"))
    assert L in [int(x) for x in d["layers"]], (L, d.get("layers"))
    keys = sorted(d["H"].keys())
    docs = {}
    for k in keys:
        docs.setdefault((k[0], k[1]), []).append(k)
    out, n_skip = {}, 0
    for (dom, docidx), kk in docs.items():
        kk = sorted(kk, key=lambda t: t[2])
        if len(kk) < MIN_POS:
            n_skip += 1
            continue
        H = torch.stack([d["H"][k] for k in kk]).numpy().astype(np.float32)  # [P,1024]
        out[(dom, docidx)] = H
    meta = {"file": JC[L], "sha256": sha256(JC[L]), "bytes": os.path.getsize(JC[L]),
            "domains": list(d["domains"]),
            "n_keys": len(keys), "n_docs": len(docs), "n_docs_used": len(out),
            "n_docs_skipped_short": n_skip, "params_raw": bool(d.get("params_raw")),
            "secs": round(time.time() - t0, 1)}
    if MAXDOCS:
        out = {k: v for k, v in list(out.items())[:MAXDOCS]}
        meta["n_docs_used"] = len(out)
    return out, meta


def fit_var(z):
    """VAR-1 z_{t+1} = A z_t, отчёт (rho, dom_period, in_window). Одна функция
    для real/shuf/phase — статистика на всех сторонах одна."""
    X0, X1 = z[:-1], z[1:]
    A = np.linalg.lstsq(X0, X1, rcond=None)[0].T          # [8,8]
    ev = np.linalg.eigvals(A)
    rho = float(np.abs(ev).max())
    cand = [e for e in ev if e.imag > 1e-9
            and MOD_LO <= abs(e) <= MOD_HI and np.angle(e) >= ARG_LO]
    dom = max(cand, key=abs) if cand else None
    period = float(2 * np.pi / float(np.angle(dom))) if dom is not None else None
    rec = {"rho": rho,
           "dom_mod": float(abs(dom)) if dom is not None else None,
           "dom_period": period,
           "in_window": bool(period is not None and WIN_LO <= period <= WIN_HI)}
    return rec


def phase_rand(z, rng):
    """Фазовая рандомизация спектра: амплитуды (периодограмма) сохранены, фазы U(0,2π);
    DC не трогаем. Проверка метода, не нуль-гипотеза (линейный VAR видит только вторые
    моменты — период ОЖИДАЕТСЯ сохраниться)."""
    Z = np.fft.rfft(z, axis=0)                              # [65, 8]
    Zr = np.empty_like(Z)
    Zr[0] = Z[0].real                                       # DC — вещественный
    Zr[-1] = Z[-1].real                                     # Nyquist — вещественный (реальный сигнал)
    amp = np.abs(Z[1:-1])
    ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=Z[1:-1].shape))
    Zr[1:-1] = amp * ph
    return np.fft.irfft(Zr, n=z.shape[0], axis=0)


def per_doc_layer(docs, L, domains):
    """Сиды по пре-регу: 10 + doc_idx*1009 + L, doc_idx = dom_index*1000 + doc (как в AT0_9)."""
    res = {}
    for ((dom, docidx), H) in sorted(docs.items()):
        doc_idx = domains.index(dom) * 1000 + docidx
        rng = np.random.default_rng(SEED + doc_idx * 1009 + L)
        key = f"{dom}:{docidx}"
        Xc = H - H.mean(axis=0, keepdims=True)
        if np.std(Xc) == 0:
            res[key] = {"dom": dom, "skipped": "zero_var", "real": {"rho": 0.0, "dom_mod": None, "dom_period": None, "in_window": False},
                        "shuf": {"rho": 0.0, "dom_mod": None, "dom_period": None, "in_window": False},
                        "phase": {"rho": 0.0, "dom_mod": None, "dom_period": None, "in_window": False}}
            continue
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        P = Vt[:NDIM].T.astype(np.float64)                 # [1024, 8]
        z = Xc.astype(np.float64) @ P                      # [128, 8]
        real = fit_var(z)
        zs = z[rng.permutation(z.shape[0])]
        shuf = fit_var(zs)
        zph = phase_rand(z, rng)
        phase = fit_var(zph)
        res[key] = {"dom": dom, "skipped": None, "real": real, "shuf": shuf, "phase": phase}
    return res


def layer_summary(perdoc):
    n = len(perdoc)
    def frac(key):
        v = [r[key]["in_window"] for r in perdoc.values() if r.get("skipped") is None]
        return float(np.mean(v)) if v else None
    fr_real, fr_shuf, fr_phase = frac("real"), frac("shuf"), frac("phase")
    excess = None if (fr_real is None or fr_shuf is None) else float(fr_real - fr_shuf)
    per_real = [r["real"]["dom_period"] for r in perdoc.values()
                if r.get("skipped") is None and r["real"]["dom_period"] is not None]
    cv = float(np.std(per_real) / np.mean(per_real)) if per_real else None
    rho_real = [r["real"]["rho"] for r in perdoc.values() if r.get("skipped") is None]
    rho_shuf = [r["shuf"]["rho"] for r in perdoc.values() if r.get("skipped") is None]
    rho_phase = [r["phase"]["rho"] for r in perdoc.values() if r.get("skipped") is None]
    if excess is None:
        verdict = "UNDEF"
    elif excess < 0.25:
        verdict = "NO_PHASE"
    elif cv is not None and cv <= 0.35:
        verdict = "PHASE_COHERENT"
    else:
        verdict = "PHASE_DOC_SPECIFIC"
    return {"n_docs": n,
            "frac_period_8_20_real": fr_real, "frac_period_8_20_shuf": fr_shuf,
            "frac_period_8_20_phase": fr_phase, "excess": excess,
            "cv_period": cv,
            "n_docs_with_period_real": len(per_real),
            "median_rho_real": float(np.median(rho_real)) if rho_real else None,
            "rho_floor": float(np.median(rho_shuf)) if rho_shuf else None,
            "median_rho_phase": float(np.median(rho_phase)) if rho_phase else None,
            "verdict": verdict}


def main():
    print(f"# AT0_10 layers={LAYERS} maxdocs={MAXDOCS} seed={SEED}", flush=True)
    layers = {}
    metas = {}
    doms = None
    for L in LAYERS:
        if not os.path.exists(JC[L]):
            print(f"# SKIP L{L}: нет файла {JC[L]}", flush=True)
            continue
        docs, meta = load_docs(L)
        if doms is None:
            doms = list(meta["domains"])
        else:
            assert doms == list(meta["domains"]), (L, doms, meta["domains"])
        perdoc = per_doc_layer(docs, L, doms)
        s = layer_summary(perdoc)
        layers[str(L)] = {"per_doc": perdoc, **s}
        metas[str(L)] = meta
        print(f"# L{L}: docs={meta['n_docs_used']} {meta['secs']}s", flush=True)
    if not layers:
        print("AT0_10_FAILED: нет данных", flush=True)
        sys.exit(1)

    # контроли — первыми
    print("=== КОНТРОЛИ ===", flush=True)
    for L, s in layers.items():
        print(f"L{L}: floor(shuf max|λ|)={s['rho_floor']} rho_phase_med={s['median_rho_phase']} "
              f"frac shuf={s['frac_period_8_20_shuf']} "
              f"phase={s['frac_period_8_20_phase']}", flush=True)
    print("=== PERIOD (real) ===", flush=True)
    for L, s in layers.items():
        per = [f"{d}({r['real']['dom_period']:.1f})" for d, r in s["per_doc"].items()
               if r.get("skipped") is None and r["real"]["dom_period"] is not None]
        print(f"L{L}: real={s['frac_period_8_20_real']} shuf={s['frac_period_8_20_shuf']} "
              f"excess={s['excess']} cv={s['cv_period']} rho_med={s['median_rho_real']} "
              f"periods={per} -> {s['verdict']}", flush=True)

    payload = {"experiment": "AT0_10", "machine": "AT0_10-phase", "machine_subrevision": "r1",
               "prereg": "docs/dynamic/TZ_AT0_10_phase.md", "seed": SEED, "ndim": NDIM,
               "period_window": [WIN_LO, WIN_HI], "mod_window": [MOD_LO, MOD_HI],
               "arg_min": ARG_LO, "model": "Qwen/Qwen3.5-0.8B",
               "caches": metas, "per_layer": layers,
               "caveats": [
                   "127 пар на фит: период из 8-мерного VAR(1) зашумлён — вывод по доле доков и excess, не по одиночным значениям",
                   "phase-контроль — проверка метода (линейный VAR видит только вторые моменты), не нуль-гипотеза: сохранение периода — ОЖИДАНИЕ",
                   "PCA-8 — линейная редукция; нелинейные циклы не видны линейному VAR и фазовому контролю",
                   "ответ — про векторное поле h, не про скаляры (AT0_9 блок B: скалярное поле белошумное вдоль позиций)",
                   "jc_a несёт params_raw; все три слоя — один файл (кросс-файловости нет)"],
               "marker": "AT0_10_DONE"}
    dump_json_atomic(payload, OUT)
    print(f"# артефакт: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_10_DONE", flush=True)


if __name__ == "__main__":
    main()
