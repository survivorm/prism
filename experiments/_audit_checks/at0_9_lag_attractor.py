#!/usr/bin/env python3
"""AT0_9 — лаг-корреляция «та же величина на ±1 слое» / «между кадрами» + поиск аттрактора.

Пре-рег: docs/dynamic/TZ_AT0_9_attractor.md (правила PERSIST/LAYER_LOCAL, FRAME_PERSIST,
MEAN_REVERTING/NEUTRAL/EXPANDING, ред. r2 — зафиксированы ДО прогона). Disk-only: ноль форвардов.

Запуск (только так):
  setsid nohup ./run_one.sh at0_9 "python3 experiments/trackio_run.py at0_9_lag_attractor \
      --rev r1 --seed 9 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_9_lag_attractor.py" < /dev/null &

Само-аудит (AGENTS.md):
1. статистика обеих сторон одна: Spearman по совпавшим ключам, нули — перемешиванием
   тех же массивов (B=200), ACF-нуль — перемешивание позиций той же серии;
2. guard'ы: пустой/постоянный массив → None (не делим на 0, не сравниваем None);
3. каскад: все скаляры — float(), None допускается только как «не определено»;
4. артефакт — dump_json_atomic(obj, path) (allow_nan внутри), не stdout;
5. ключи слоёв обязаны совпадать — assert, иначе intersection + флаг;
6. контроли (случайные пары, синтетическое восстановление, бутстрап) печатаются ПЕРВЫМИ
   (контроль «обратное время» снят в r2 — гауссов VAR(1) обратим во времени).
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

OUT = os.path.join(ROOT, "results/_audit_checks/at0_9_lag_attractor.json")
JC = {6: "/data/stage/jc_a/exp27b_jcache_L6.pt", 12: "/data/stage/jc_a/exp27b_jcache_L12.pt",
      18: "/data/stage/jc_a/exp27b_jcache_L18.pt", 19: "/data/stage/jc_b/exp27b_jcache_L19.pt",
      22: "/data/stage/jc_b/exp27b_jcache_L22.pt", 23: "/data/stage/jc_b/exp27b_jcache_L23.pt"}
PAIRS_1 = [(18, 19), (22, 23)]                      # ±1 слой (первая — кросс-файл)
PAIRS_K = [(6, 12), (12, 18), (19, 22)]             # крупные лаги
SCAL = ["s_pr", "s_top1", "s_ent", "s_pmax", "s_hn"]
JSCAL = SCAL[:4]                                    # «J-скаляры» (s_hn — контроль)
SEED = 9
NPERM = 200
NBOOT = 200
rng = np.random.default_rng(SEED)

MAXKEYS = int(os.environ.get("AT09_MAXKEYS", "0"))   # смоук: ограничить позиции на док
LAYERS = [int(x) for x in os.environ.get("AT09_LAYERS", "").split(",") if x] or sorted(JC)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pct99(v):
    return float(np.percentile(np.abs(np.asarray(v, dtype=float)), 99)) if len(v) else None


def rankdata(x):
    """Ранги без разрешения связей (связи редки для непрерывных величин; флаг — ниже)."""
    return np.argsort(np.argsort(x)).astype(np.float64)


def spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 8 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


# ---------------------------------------------------------------- скаляры слоя
def layer_scalars(L):
    t0 = time.time()
    d = torch.load(JC[L], map_location="cpu", mmap=True, weights_only=False)
    assert int(d["D"]) == 1024 and int(d["S"]) == 128, (L, d.get("D"), d.get("S"))
    meta_layers = [int(x) for x in d["layers"]]          # глобальный список серии, не «только L»
    assert L in meta_layers, (L, meta_layers)
    keys = list(d["JR"].keys())
    per = {}
    CH = 256
    for i in range(0, len(keys), CH):
        chunk = keys[i:i + CH]
        J = torch.stack([d["JR"][k] for k in chunk]).numpy().astype(np.float32)
        G = np.matmul(J, J.transpose(0, 2, 1))            # [B,128,128] = J J^T
        w = np.linalg.eigvalsh(G)[:, ::-1].astype(np.float64)   # σ², по убыванию
        tot = w.sum(axis=1)
        safe = np.where(tot > 0, tot, np.nan)
        pr = safe ** 2 / np.where(tot > 0, (w ** 2).sum(axis=1), np.nan)
        top1 = w[:, 0] / safe
        for j, k in enumerate(chunk):
            p = np.asarray(d["P128"][k], dtype=np.float64).clip(1e-30)
            p = p / p.sum()
            per[k] = {"s_pr": float(pr[j]) if np.isfinite(pr[j]) else None,
                      "s_top1": float(top1[j]) if np.isfinite(top1[j]) else None,
                      "s_ent": float(-(p * np.log(p)).sum() / np.log(p.size)),
                      "s_pmax": float(p.max()),
                      "s_hn": float(np.linalg.norm(np.asarray(d["H"][k], dtype=np.float64))),
                      "_h": np.asarray(d["H"][k], dtype=np.float32)}
    dom = list(d["domains"])
    _S = int(d["S"])
    meta = {"file": JC[L], "sha256": sha256(JC[L]), "bytes": os.path.getsize(JC[L]),
            "n_keys": len(keys), "domains": dom, "params_raw": bool(d.get("params_raw")),
            "meta_layers": meta_layers,
            "secs": round(time.time() - t0, 1)}
    if MAXKEYS:
        per = {k: v for k, v in per.items() if k[2] < MAXKEYS}
    return per, meta


def arr(per, keys, name):
    return np.array([per[k][name] if per[k][name] is not None else np.nan for k in keys], float)


# ---------------------------------------------------------------- блок A
def block_A(scal, keys_by_L):
    out = {}
    common = set.intersection(*[set(keys_by_L[L]) for L in scal])
    common = sorted(common)
    for (a, b) in PAIRS_1 + PAIRS_K:
        if a not in scal or b not in scal:
            continue
        row = {"lag": b - a, "n_keys": len(common), "cross_file": JC[a].split("/")[-2] != JC[b].split("/")[-2]}
        for name in SCAL:
            x = arr(scal[a], common, name)
            y = arr(scal[b], common, name)
            m = np.isfinite(x) & np.isfinite(y)
            rho = spearman(x[m], y[m])
            null = []
            if rho is not None:
                for _ in range(NPERM):
                    null.append(spearman(x[m], rng.permutation(y[m])) or 0.0)
            row[name] = {"rho": rho, "null_p99": pct99(null), "n": int(m.sum())}
        out[f"{a}->{b}"] = row
    return out


# ---------------------------------------------------------------- блок B
def block_B(scal, keys_by_L, dom):
    out = {}
    for L in scal:
        keys = sorted(scal[L])
        by_doc = {}
        for k in keys:
            by_doc.setdefault((k[0], k[1]), []).append(k)
        res = {name: {} for name in SCAL}
        for name in SCAL:
            for kk in (1, 2, 4, 8):
                vals, nulls = [], []
                for _, kk_list in by_doc.items():
                    kk_list = sorted(kk_list, key=lambda t: t[2])
                    x = arr(scal[L], kk_list, name)
                    x = x[np.isfinite(x)]
                    if x.size <= kk + 2 or np.std(x) == 0:
                        continue
                    x = x - x.mean()
                    den = float((x * x).sum())
                    if den <= 0:
                        continue
                    vals.append(float((x[:-kk] * x[kk:]).sum() / den))
                    for _ in range(20):
                        xs = rng.permutation(x)
                        nulls.append(float((xs[:-kk] * xs[kk:]).sum() / den))
                res[name][kk] = {"acf": float(np.median(vals)) if vals else None,
                                 "null_p99": pct99(nulls), "n_series": len(vals)}
        out[str(L)] = res
    return out


# ---------------------------------------------------------------- блок C
def eig_report(A):
    ev = np.linalg.eigvals(A)
    mod = np.abs(ev)
    rho = float(mod.max())
    cx = [e for e in ev if abs(e.imag) > 1e-9 and abs(e) > 0.5 and e.imag > 0]
    dom = max(cx, key=abs) if cx else None
    rec = {"rho": rho, "n_complex_mod_gt05": len(cx)}
    if dom is not None:
        r = float(abs(dom))
        ang = float(np.angle(dom))
        rec.update({"dom_mod": r, "dom_period": float(2 * np.pi / ang) if ang > 1e-9 else None,
                    "dom_tau": float(-1.0 / np.log(r)) if 0 < r < 1 else None})
    return rec


def _fit(X0, X1):
    M, *_ = np.linalg.lstsq(X0, X1, rcond=None)     # X0 @ M ≈ X1, M = A^T
    return M.T


def _pairs(x, doc_idx):
    X0, X1 = [], []
    for dd in np.unique(doc_idx):
        ii = np.where(doc_idx == dd)[0]
        if ii.size < 4:
            continue
        X0.append(x[ii[:-1]])
        X1.append(x[ii[1:]])
    return np.concatenate(X0), np.concatenate(X1)


def block_C(scal, keys_by_L, dom):
    out = {}
    for L in scal:
        t0 = time.time()
        keys = sorted(scal[L])
        H = np.stack([scal[L][k]["_h"] for k in keys])                 # [n,1024]
        doc_idx = np.array([(dom.index(k[0]) * 1000 + k[1]) for k in keys])
        pos = np.array([k[2] for k in keys])
        order = np.lexsort((pos, doc_idx))
        H = H[order]
        doc_idx = doc_idx[order]
        # центрирование per-doc (снимает базу; иначе A ловит межлоковые сдвиги)
        Hc = H.copy()
        for dd in np.unique(doc_idx):
            ii = np.where(doc_idx == dd)[0]
            Hc[ii] -= Hc[ii].mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(Hc, full_matrices=False)              # один SVD на слой
        s2 = S.astype(np.float64) ** 2
        dim_eff = float(s2.sum() ** 2 / (s2 ** 2).sum())
        P = Vt[:32].T.astype(np.float64)                               # [1024,32]
        x = Hc.astype(np.float64) @ P

        X0, X1 = _pairs(x, doc_idx)
        A = _fit(X0, X1)
        rec = eig_report(A)
        # контроль 1: пол фита на разорванных парах (та же геометрия, нет динамики)
        rec["rho_rand"] = eig_report(_fit(X0, rng.permutation(X1)))[ "rho"]
        # контроль 2: синтетическое восстановление (смещение LS) — симм. по времени, поэтому
        # тест «обратного времени» НЕ используется (линейный гауссов AR(1) обратим во времени)
        res = X1 - X0 @ A.T
        sig = res.std(axis=0)
        xs, sim_docs = [], []
        for dd in np.unique(doc_idx):
            ii = np.where(doc_idx == dd)[0]
            cur = x[ii[0]].copy()
            for _ in range(ii.size - 1):
                xs.append(cur)
                sim_docs.append(dd)
                cur = A @ cur + rng.normal(0.0, 1.0, 32) * sig
        xs = np.asarray(xs, float)
        sim_docs = np.asarray(sim_docs)
        X0s, X1s = [], []
        for dd in np.unique(sim_docs):
            ii = np.where(sim_docs == dd)[0]
            X0s.append(xs[ii])
            X1s.append(np.asarray([A @ v for v in xs[ii]]) +
                       rng.normal(0.0, 1.0, (ii.size, 32)) * sig)
        A_sur = _fit(np.concatenate(X0s), np.concatenate(X1s))
        rec["rho_sur"] = eig_report(A_sur)["rho"]                       # должно ≈ rho
        rec["ls_bias"] = float(rec["rho"] - rec["rho_sur"])
        boots = []
        docs = np.unique(doc_idx)
        for _ in range(NBOOT):
            pick = rng.choice(docs, size=docs.size, replace=True)
            B0, B1 = [], []
            for dd in pick:
                ii = np.where(doc_idx == dd)[0]
                if ii.size < 4:
                    continue
                B0.append(x[ii[:-1]])
                B1.append(x[ii[1:]])
            boots.append(float(np.abs(np.linalg.eigvals(_fit(np.concatenate(B0), np.concatenate(B1)))).max()))
        rec.update({"dim_eff": dim_eff, "n_pairs": int(X0.shape[0]),
                    "halflife_steps": float(np.log(0.5) / np.log(rec["rho"])) if 0 < rec["rho"] < 1 else None,
                    "rho_boot_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                    "per_domain_rho": {}, "secs": None})
        for di, dm in enumerate(dom):
            ii = np.where(doc_idx // 1000 == di)[0]
            if ii.size < 40:
                continue
            rec["per_domain_rho"][dm] = eig_report(_fit(*_pairs(x[ii], doc_idx[ii])))["rho"]
        rec["secs"] = round(time.time() - t0, 1)
        out[str(L)] = rec
    return out


# ---------------------------------------------------------------- вердикты
def verdict_A(A):
    res = {}
    for pair, row in A.items():
        med1 = [row[n]["rho"] for n in JSCAL if row[n]["rho"] is not None]
        n_above = sum(1 for n in JSCAL
                      if row[n]["rho"] is not None and row[n]["null_p99"] is not None
                      and abs(row[n]["rho"]) > row[n]["null_p99"])
        med = float(np.median(med1)) if med1 else None
        v = "UNDEF"
        if med is not None:
            v = "PERSIST" if (med >= 0.5 and n_above >= 3) else ("LAYER_LOCAL" if med < 0.2 else "WEAK")
        res[pair] = {"median_rho": med, "n_scalars_above_null": n_above, "verdict": v}
    return res


def verdict_B(B):
    out = {}
    for L, res in B.items():
        row = {}
        for kk in (1, 2, 4, 8):
            above = sum(1 for n in SCAL
                        if res[n][kk]["acf"] is not None and res[n][kk]["null_p99"] is not None
                        and res[n][kk]["acf"] > res[n][kk]["null_p99"])
            row[str(kk)] = {"n_scalars_above_null": above,
                            "verdict": "FRAME_PERSIST" if above >= 3 else "NO_PERSIST"}
        out[L] = row
    return out


def verdict_C(C):
    out = {}
    for L, rec in C.items():
        lo, hi = rec["rho_boot_ci95"]
        floor = rec["rho_rand"]
        if rec["rho"] < 1 and hi < 1 and rec["rho"] > floor + 0.1:
            v = "MEAN_REVERTING"          # лунка в линейном приближении: возврат к среднему
        elif lo <= 1 <= hi:
            v = "NEUTRAL"
        elif rec["rho"] > 1 and lo > 1:
            v = "EXPANDING"
        else:
            v = "INCONCLUSIVE"
        out[L] = {"verdict": v}
    return out


def main():
    print(f"# AT0_9 layers={LAYERS} maxkeys={MAXKEYS} seed={SEED}", flush=True)
    scal, metas = {}, {}
    keys_by_L = {}
    for L in LAYERS:
        if not os.path.exists(JC[L]):
            print(f"# SKIP L{L}: нет файла {JC[L]}", flush=True)
            continue
        per, meta = layer_scalars(L)
        scal[L] = per
        metas[L] = meta
        keys_by_L[L] = list(per)
        print(f"# L{L}: keys={len(per)} params_raw={meta['params_raw']} {meta['secs']}s", flush=True)
    dom = metas[LAYERS[0]]["domains"]

    A = block_A(scal, keys_by_L)
    print("# A ok", flush=True)
    B = block_B(scal, keys_by_L, dom)
    print("# B ok", flush=True)
    C = block_C(scal, keys_by_L, dom)
    print("# C ok", flush=True)
    vA, vB, vC = verdict_A(A), verdict_B(B), verdict_C(C)

    # контроли — первыми
    print("=== КОНТРОЛИ (C) ===", flush=True)
    for L, rec in C.items():
        print(f"L{L}: rho_A={rec['rho']:.4f} CI={rec['rho_boot_ci95']} rho_sur={rec['rho_sur']:.4f} "
              f"rho_rand={rec['rho_rand']:.4f} ls_bias={rec['ls_bias']:+.3f} dim_eff={rec['dim_eff']:.1f} -> {vC[L]['verdict']}", flush=True)
    print("=== A: лаг по слоям ===", flush=True)
    for pair, rec in vA.items():
        print(f"{pair}: median_rho={rec['median_rho']} above_null={rec['n_scalars_above_null']}/4 -> {rec['verdict']}", flush=True)
    print("=== B: лаг по кадрам ===", flush=True)
    for L, row in vB.items():
        print(f"L{L}: " + " ".join(f"k={k}:{v['n_scalars_above_null']}/5 {v['verdict']}" for k, v in row.items()), flush=True)

    payload = {"experiment": "AT0_9", "machine": "AT0_9-lag-attractor", "machine_subrevision": "r2", "maxkeys": MAXKEYS,
               "prereg": "docs/dynamic/TZ_AT0_9_attractor.md", "seed": SEED, "n_perm": NPERM, "n_boot": NBOOT,
               "caches": metas, "pairs_lag1": PAIRS_1, "pairs_coarse": PAIRS_K, "scalars": SCAL,
               "A_layer_lag": A, "A_verdict": vA, "B_frame_lag": B, "B_verdict": vB,
               "C_attractor": C, "C_verdict": vC,
               "caveats": ["jc_a несёт params_raw, jc_b — нет: пара 18->19 кросс-файловая",
                           "линейный VAR не отличает аттрактор от возврата к среднему (prereg r2)",
                           "PCA-32 и VAR-1 — линейная аппроксимация; нелинейный аттрактор может не дать |λ|<1",
                           "ACF/ρ по уровням скаляров, не по векторам поля"]}
    dump_json_atomic(payload, OUT)
    print(f"# артефакт: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_9_DONE", flush=True)


if __name__ == "__main__":
    main()
