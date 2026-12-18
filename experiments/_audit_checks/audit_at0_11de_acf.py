#!/usr/bin/env python3
"""AUDIT AT0_11de d2/d3 (r-a1): центрированная ACF и правильный масштаб нуля.

Что проверяется (см. docs/dynamic/AT0_10_11_METHOD_AUDIT.md):

D3 (d2). Опубликованный pooled ACF(t128_L23) считается БЕЗ вычитания среднего:
    ACF(k) = Σ_d Σ_p x·x_k / Σ_d Σ_p x², конвенция взята из AT0_10, где ряд
    центрирован по построению (H − mean по позициям). Для неотрицательного ряда
    t128 ∈ [0,1] это отношение доминируется средним (≈ m²/(m²+var)) -> «ACF»
    насыщается у 1 и тест на динамику вырождается в тест на остаточную
    флуктуацию. Правильная величина — центрированная (внутридокументно) pooled ACF.

Масштаб нуля обоих вариантов один и тот же и корректный: нуль пересчитывает
    ЦЕЛИКОМ пуловую статистику на перестановках позиций внутри дока (как в AT0_11
    блок C), поэтому z-сравнение uncentered vs centered честное.

D1 (d3). Опубликованный p-value сравнивает СРЕДНЕЕ per-doc rho с per-doc нулём
    (32·200 значений), т.е. порог в ~5.7 раза строже правильного. Здесь пул
    сравнений: p_published (per-doc пул) и p_correct (нуль среднего по 32 докам).

C-prov. Воспроизведение опубликованных величин обязано совпасть до 1e-5:
    max uncentered ACF (0.98751) и rho_pooled (0.1881) из at0_11de_decomp.json.

Пишет results/_audit_checks/at0_11de_acf.json, маркер AT0_11DE_ACF_DONE.
"""
import atexit
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from prism.core.nulls_and_stats import spearman  # noqa: E402
from tools.artifact_io import dump_json_atomic  # noqa: E402

S = 128
KMAX = 8
B = int(os.environ.get("A11ACF_B", "200"))
MAXDOCS = int(os.environ.get("A11ACF_MAXDOCS", "32"))
OUT = os.environ.get("A11ACF_OUT",
                     os.path.join(ROOT, "results/_audit_checks/at0_11de_acf.json"))
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
JC23 = "/data/stage/jc_b/exp27b_jcache_L23.pt"
PUB = os.path.join(ROOT, "results/_audit_checks/at0_11de_decomp.json")
EMBED_PATH = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMBED_KEY = "model.language_model.embed_tokens.weight"
REVISION = "a1"
RUN_NAME = "at0_11de_acf_audit_r1"
SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%S")
STATUS = {"status": "crash"}

RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name=RUN_NAME, group="AUDIT",
                       config={"started_at": STARTED_AT, "device": "cpu",
                               "log": "/tmp/at0_11de_acf.log", "revision": REVISION,
                               "script_sha": SELF_SHA, "seed": 11})
except Exception as e:  # noqa: BLE001
    print(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio", flush=True)


def stage(name):
    if RUN is not None:
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        except Exception:  # noqa: BLE001
            pass


@atexit.register
def _tk_atexit():
    if RUN is None:
        return
    try:
        RUN.log({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": STATUS["status"],
                 "duration_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        RUN.finish()
    except Exception:  # noqa: BLE001
        pass


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def h_series(ck, dom, si):
    """H-серия [128,1024] в позиционном порядке p=0..127: ключ кэша t = 127-p."""
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                     for p in range(S)], axis=0)


def pooling(list_of_series, centred):
    """Пуловые ACF(k), k=1..KMAX. centred=True -> вычитание внутридокументного среднего.

    Возвращает dict k -> значение. Ряд x ∈ [0,1] (t128) — неотрицательный, поэтому
    нецентрированное отношение доминируется средним (это и есть дефект d2).
    """
    xs = []
    for x in list_of_series:
        v = np.asarray(x, dtype=np.float64)
        xs.append(v - v.mean() if centred else v)
    den = float(sum(float((v ** 2).sum()) for v in xs))
    if den <= 0.0:
        raise ZeroDivisionError("pooled_acf: den==0")
    out = {}
    for k in range(1, KMAX + 1):
        num = float(sum(float((v[:S - k] * v[k:]).sum()) for v in xs))
        out[k] = num / den
    return out


def sp(x, y):
    r = spearman(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if r is None or not np.isfinite(r):
        raise RuntimeError("ABORT: нефинитный spearman")
    return float(r)


def main():
    stage("load")
    pool = json.load(open(POOL))
    docs = [(d, s) for d in sorted(pool["input_ids"])
            for s in range(len(pool["input_ids"][d]))][:MAXDOCS]
    nd = len(docs)
    smoke = nd < 32 or B != 200
    ck = torch.load(JC23, map_location="cpu", weights_only=False)
    print(f"nd={nd} B={B} script_sha={SELF_SHA[:16]} smoke={smoke}", flush=True)
    E = load_e()
    V = int(E.shape[0])

    stage("t128")
    series = []
    for di, (dom, si) in enumerate(docs):
        H = h_series(ck, dom, si)
        Z64 = (torch.from_numpy(H) @ E.T).double().numpy()
        lse = np.logaddexp.reduce(Z64, axis=1)
        Pt = np.partition(Z64, V - 128, axis=1)[:, V - 128:]
        series.append(np.exp(Pt - lse[:, None]).sum(axis=1))
        if (di + 1) % 8 == 0:
            print(f"# docs {di + 1}/{nd} ({time.time() - T0:.0f}s)", flush=True)
    stats = {"mean": round(float(np.mean([x.mean() for x in series])), 6),
             "perdoc_mean_min": round(float(min(x.mean() for x in series)), 6),
             "perdoc_mean_max": round(float(max(x.mean() for x in series)), 6),
             "perdoc_sd_over_mean_min": round(float(min(x.std() / x.mean() for x in series)), 6),
             "perdoc_sd_over_mean_max": round(float(max(x.std() / x.mean() for x in series)), 6)}

    stage("nulls")
    acf_u_obs = pooling(series, centred=False)
    acf_c_obs = pooling(series, centred=True)
    shuf = np.empty((nd, B, S))
    for i in range(nd):
        rng = np.random.default_rng(1100 + i)
        for b in range(B):
            shuf[i, b] = series[i][rng.permutation(S)]
    acf_u_null = np.empty((B, KMAX))
    acf_c_null = np.empty((B, KMAX))
    for b in range(B):
        sb = [shuf[i, b] for i in range(nd)]
        u, c = pooling(sb, centred=False), pooling(sb, centred=True)
        for k in range(1, KMAX + 1):
            acf_u_null[b, k - 1] = u[k]
            acf_c_null[b, k - 1] = c[k]

    def acf_block(obs, nul, tag):
        k1_obs = obs[1]
        k1_null = nul[:, 0]
        mx_obs = max(obs.values())
        mx_null = nul.max(axis=1)
        sd1 = float(k1_null.std(ddof=1))
        out = {"obs_k1": round(k1_obs, 6),
               "null_k1_mean": round(float(k1_null.mean()), 6),
               "null_k1_sd": round(sd1, 6),
               "null_k1_p99_abs": round(float(np.percentile(np.abs(k1_null), 99)), 6),
               "z_k1": round((k1_obs - float(k1_null.mean())) / sd1, 2),
               "p_k1": round(float(np.mean(k1_null >= k1_obs)), 6),
               "obs_max_k": round(mx_obs, 6),
               "null_max_p99": round(float(np.percentile(mx_null, 99)), 6),
               "p_max": round(float(np.mean(mx_null >= mx_obs)), 6),
               "acf_k1_8": {str(k): round(v, 6) for k, v in obs.items()}}
        print(f"{tag:22s} ACF(1)={out['obs_k1']:.4f} (null mean {out['null_k1_mean']:.4f} "
              f"sd {out['null_k1_sd']:.4f}, z={out['z_k1']:+.2f}) | max_k={out['obs_max_k']:.4f} vs null p99 "
              f"{out['null_max_p99']:.4f} (p={out['p_max']:.4f})", flush=True)
        return out

    acf_u = acf_block(acf_u_obs, acf_u_null, "uncentred (d2 как есть)")
    acf_c = acf_block(acf_c_obs, acf_c_null, "centred (правильно)")

    # ---- d3: тренд t128 по позиции ----
    p_vec = np.arange(S, dtype=np.float64)
    rho_doc = [sp(series[i], p_vec) for i in range(nd)]
    rho_pooled = float(np.mean(rho_doc))
    rho_null = np.empty((B, nd))
    for i in range(nd):
        for b in range(B):
            rho_null[b, i] = sp(shuf[i, b], p_vec)
    flat, mean_null = rho_null.ravel(), rho_null.mean(axis=1)
    d3 = {"rho_pooled": round(rho_pooled, 6),
          "null_perdoc_sd": round(float(flat.std(ddof=1)), 6),
          "null_perdoc_p99_abs": round(float(np.percentile(np.abs(flat), 99)), 6),
          "null_mean_sd": round(float(mean_null.std(ddof=1)), 6),
          "null_mean_p99_abs": round(float(np.percentile(np.abs(mean_null), 99)), 6),
          "p_as_published": round(float(np.mean(np.abs(flat) >= abs(rho_pooled))), 6),
          "p_correct": round(float(np.mean(np.abs(mean_null) >= abs(rho_pooled))), 6),
          "z": round(rho_pooled / float(mean_null.std(ddof=1)), 2),
          "sign_pos": int(sum(1 for r in rho_doc if r > 0)), "nd": nd}
    print(f"d3 rho_pooled={d3['rho_pooled']:+.4f} z={d3['z']:+.2f} "
          f"p_published={d3['p_as_published']:.4f} p_correct={d3['p_correct']:.4f} "
          f"signs={d3['sign_pos']}/{nd}", flush=True)

    # ---- C-prov: сверка с опубликованным артефактом ----
    cprov = {"gate": 1e-5, "ok": None}
    if os.path.exists(PUB) and not smoke:
        pub = json.load(open(PUB))
        pub_d = pub["block_d"]
        pub_acf = float(pub_d["d2_max_acf_obs"])
        pub_rho = float(pub_d["d3_rho_pooled_ref"])
        du = abs(acf_u["obs_max_k"] - pub_acf)
        dr = abs(d3["rho_pooled"] - pub_rho)
        cprov = {"gate": 1e-5, "published_acf_max": pub_acf, "published_rho_pooled": pub_rho,
                 "diff_acf": du, "diff_rho": dr, "ok": bool(max(du, dr) <= 1e-5)}
        print(f"C-prov vs AT0_11de r1: |dACF|={du:.2e} |dRho|={dr:.2e} (gate 1e-5) -> "
              f"{'OK' if cprov['ok'] else 'FAIL'}", flush=True)
        if not cprov["ok"]:
            raise RuntimeError("ABORT C-prov: воспроизведение опубликованных величин разошлось")

    res = {"machine": "AT0_11de-acf-audit", "subrevision": REVISION, "run": RUN_NAME,
           "script_sha": SELF_SHA, "started_at": STARTED_AT, "finished_at":
           time.strftime("%Y-%m-%dT%H:%M:%S"), "nd": nd, "B": B, "kmax": KMAX,
           "series": "t128_L23 = sum top-128 softmax(H_L23 @ E.T), f64",
           "t128_stats": stats, "d2_uncentred": acf_u, "d2_centred": acf_c,
           "d3_trend": d3, "controls": {"c_prov": cprov},
           "duration_s": round(time.time() - T0, 1), "status": "SMOKE" if smoke else "ok",
           "marker": "AT0_11DE_ACF_DONE"}
    dump_json_atomic(res, OUT)
    STATUS["status"] = res["status"]
    stage("done")
    print(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)")
    print("AT0_11DE_ACF_DONE")


if __name__ == "__main__":
    main()
