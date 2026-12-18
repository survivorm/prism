#!/usr/bin/env python3
"""AT0_14 — «Наклон и ранг: что происходит до L23» (machine at0_14, r1).

Пре-рег: docs/dynamic/TZ_AT0_14_tilt_rank.md (r1).
Данные: кэши E-27b (jc_a L6/L12/L18, jc_b L19/L22/L23) + data/pool_exp27b_20261006.json
+ ТОЛЬКО таблица эмбеддингов/выхода E (bf16 → f32). Полная модель НЕ грузится, 0 форвардов.

Размерности (само-аудит r1b): z_l(p) ∈ R^V — логиты, t ∈ R^V; направление ответа в ЛОГИТ-пространстве
      есть e_y (one-hot), а НЕ строка E[y] (она D-мерная: z_y = ⟨E[y], h⟩). Поэтому «наклон в сторону
      ответа» = проекция наклона на e_y, нормированная масштабом наклона:
      S3 = (z_y − z̄)/‖t‖  — безразмерная z-оценка логита ответа.
      Она НЕ равна `marg` (z_y − max_{v≠y} z_v): ‖t‖ растёт с глубиной, поэтому S3 — стандартизованный
      маргин, а `marg` — сырой. Именно это различие и измеряется.
Все нули — подстановка другой метки в ТУ ЖЕ строку логитов, ни одного лишнего матмула по V.

Запуск (только так):
  setsid nohup ./run_one.sh at0_14 "python3 experiments/trackio_run.py at0_14_tilt_rank \
      --rev r1 --seed 14 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_14_tilt_rank.py" < /dev/null &

Само-аудит (AGENTS.md, чек-лист 1–10):
1. одна функция метрик (_stats) и одна агрегация (среднее по док×позиция) на наблюдаемой стороне
   и на всех нулях (N_pos, N_rand, CTRL_aniso);
2. guard'ы G1–G5 до вердиктов; провал → status=ABORT, вердиктов нет, exit 2;
3. каскад: метрики в float64, матмулы в float32, None от spearman → 0.0;
4. артефакт через dump_json_atomic (allow_nan=False), _f() падает на non-finite;
5. контроли печатаются ПЕРВЫМИ;
6. сиды: 14 (N_rand), 2100+doc_idx (N_pos), 3100+doc_idx*7+L (CTRL_aniso), 3 (пайплайн);
7. Spearman — prism.nulls_and_stats;
8. SMOKE: AT14_MAXDOCS=2 AT14_LAYERS=12,18 — всё считается, вердикты не публикуются.
"""
import os
import sys
import json
import time
import hashlib

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402
from prism.core.nulls_and_stats import spearman  # noqa: E402

JC = {6: "/data/stage/jc_a/exp27b_jcache_L6.pt",
      12: "/data/stage/jc_a/exp27b_jcache_L12.pt",
      18: "/data/stage/jc_a/exp27b_jcache_L18.pt",
      19: "/data/stage/jc_b/exp27b_jcache_L19.pt",
      22: "/data/stage/jc_b/exp27b_jcache_L22.pt",
      23: "/data/stage/jc_b/exp27b_jcache_L23.pt"}
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
EMBED_PATH = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMBED_KEY = "model.language_model.embed_tokens.weight"
REF_AT0_11 = os.path.join(ROOT, "results/_audit_checks/at0_11_answer_path_r3.json")
REF_PREV = os.path.join(ROOT, "results/_audit_checks/at0_14_tilt_rank_r1c.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_14_tilt_rank.json")
# smoke пишет отдельный файл: боевой артефакт не затирается промежуточным прогоном
if os.environ.get("AT14_MAXDOCS") or os.environ.get("AT14_LAYERS"):
    OUT = OUT.replace(".json", "_smoke.json")
PREREG = "docs/dynamic/TZ_AT0_14_tilt_rank.md"

S = 128
N_NULL = 64             # N_pos: перестановок позиций на док; N_rand: токенов на (док,позиция)
ANISO_SUBSET_DOCS = 8   # CTRL_aniso по всем позициям — только на 8 доках (объявлено в ТЗ §5, V3)
ALL_LAYERS = [6, 12, 18, 19, 22, 23]
MAXDOCS = int(os.environ.get("AT14_MAXDOCS", "32"))
LAYERS = [int(x) for x in os.environ.get("AT14_LAYERS", ",".join(map(str, ALL_LAYERS))).split(",")]
SMOKE = (MAXDOCS < 32) or (LAYERS != ALL_LAYERS)


def _f(x):
    """float без NaN/inf (dump_json_atomic пишет allow_nan=False)."""
    v = float(x)
    if not np.isfinite(v):
        raise ValueError(f"non-finite metric: {v}")
    return v


def _sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _md5_file(path, chunk=1 << 22):
    import hashlib as _h
    h = _h.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _sha256_np(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def h_series(ck, dom, si):
    """H-серия [128,1024] в позиционном порядке p=0..127 (ключ кэша t = 127-p)."""
    return np.stack([np.asarray(ck["H"][(dom, si, 127 - p)], dtype=np.float32)
                     for p in range(S)], axis=0)


def _rowgeom(Z):
    """zbar [n], t_norm [n], lse [n] + геометрия строки, одна на doc×layer.

    lse считается УСТОЙЧИВО: rowmax + log(Σ exp(z − rowmax)), сумма в float64. Это исправляет
    известную бородавку AT0_11f/AT0_11 r1-r2 (np.logaddexp.reduce в f32 по 248320 термам даёт
    систематический сдвиг ~4e-4…1e-3 нат от накопления). Эталон r3 (at0_11_r3_revisions.py)
    считает Z в float64 → устойчивая форма с ним согласуется до ~1e-7 (гейт G3).
    """
    rowmax = Z.max(axis=1).astype(np.float64)
    s = np.exp(Z - rowmax.astype(np.float32)[:, None]).sum(axis=1, dtype=np.float64)
    lse = rowmax + np.log(s)
    zbar = Z.mean(axis=1).astype(np.float64)
    V = Z.shape[1]
    sq = torch.from_numpy(Z).pow(2).sum(dim=1).numpy().astype(np.float64)
    t_norm = np.sqrt(np.maximum(sq - V * zbar ** 2, 0.0))
    amax = Z.argmax(axis=1)
    second = np.partition(Z, -2, axis=1)[:, -2].astype(np.float64)
    return {"lse": lse, "zbar": zbar, "t_norm": t_norm, "rowmax": rowmax, "amax": amax,
            "second": second}


def _stats(Z, g, y_lab):
    """ЕДИНСТВЕННАЯ функция метрик: используется для наблюдаемых меток и для всех нулей.

    S1 info = lnV − CE; S3 lean = (z_y − z̄)/‖t‖ (z-оценка логита ответа, безразмерная);
    marg = z_y − max_{v≠y} z_v (сырой, для G3 и для связи с AT0_11).
    """
    n = Z.shape[0]
    V = Z.shape[1]
    idx = np.arange(n)
    zy = Z[idx, y_lab].astype(np.float64)
    m = np.exp(zy - g["lse"])
    info = np.log(V) + np.log(np.clip(m, 1e-300, None))        # lnV − CE
    other = np.where(g["amax"] == y_lab, g["second"], g["rowmax"])
    marg = zy - other
    lean = (zy - g["zbar"]) / np.maximum(g["t_norm"], 1e-30)
    return {"m": m, "info": info, "marg": marg, "lean": lean, "zy": zy}


def _agg(d):
    """Одна агрегация для всех сторон: среднее по (док × позиция)."""
    return {k: float(np.mean(v)) for k, v in d.items()}


def _pr_norm(T):
    """PR по НОРМИРОВАННЫМ наклонам (снимает разброс ‖t‖ между доками) + top_share."""
    Td = np.asarray(T, dtype=np.float64)
    Td = Td / np.maximum(np.linalg.norm(Td, axis=1, keepdims=True), 1e-300)
    return gram_pr(Td)


def gram_pr(T):
    """T: [n,V] — PR=(Σλ)²/Σλ², top_share=λ₁/Σλ по собственным числам TTᵀ."""
    Td = np.asarray(T, dtype=np.float64)
    G = Td @ Td.T
    w = np.clip(np.linalg.eigvalsh((G + G.T) / 2.0), 0.0, None)
    s = float(w.sum())
    if s <= 0:
        raise ZeroDivisionError("gram_pr: Σλ==0")
    return {"PR": float(s * s / float((w ** 2).sum())), "top_share": float(w[-1] / s),
            "lam_all": [float(x) for x in w[::-1]], "gram": [[float(y) for y in r] for r in G]}


def main():
    t0 = time.time()
    stages = {}
    pool = json.load(open(POOL))
    docs = []
    for dom in sorted(pool["input_ids"]):
        for si, ids in enumerate(pool["input_ids"][dom]):
            docs.append((dom, si, np.asarray(ids, dtype=np.int64)))
    docs = docs[:MAXDOCS]
    nd = len(docs)
    print(f"# AT0_14 r1: {nd} docs, layers {LAYERS}" + (" [SMOKE]" if SMOKE else ""), flush=True)

    E = load_e()
    V, D = int(E.shape[0]), int(E.shape[1])
    if (V, D) != (248320, 1024):
        raise SystemExit(f"ABORT G5: unexpected E shape {tuple(E.shape)}")
    e_sha = _sha256_np(E.numpy())
    print(f"# E {tuple(E.shape)} sha256={e_sha[:16]}", flush=True)

    # ---------- G2: пул ----------
    cks = {L: torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True) for L in LAYERS}
    ck23 = torch.load(JC[23], map_location="cpu", weights_only=False, mmap=True)
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    print(f"=== G2 pool_fp 4/4={pool_ok} {rebuilt}", flush=True)

    # ---------- G1: пайплайн (L23 vs P128_RAW) ----------
    u128 = torch.tensor([int(t) for t in ck23["U128"]])
    rng_ck = np.random.default_rng(3)
    keys23 = list(ck23["P128_RAW"].keys())
    diffs = []
    for k in [keys23[i] for i in rng_ck.choice(len(keys23), 100, replace=False)]:
        h = torch.from_numpy(np.asarray(ck23["H"][k], dtype=np.float32))
        p_u = torch.softmax(h @ E.T, dim=-1)[u128]
        raw = torch.from_numpy(np.asarray(ck23["P128_RAW"][k], dtype=np.float32))
        diffs.append(float((p_u - raw).abs().max()))
    pipe_max = max(diffs)
    g1 = pipe_max <= 1e-5
    print(f"=== G1 pipeline max|Δ|={pipe_max:.2e} gate<=1e-5: {'OK' if g1 else 'ABORT'}", flush=True)
    stages["load_caches"] = float(time.time() - t0)

    # ---------- основной проход ----------
    K = ("acc", "info", "marg", "lean")
    obs = {L: {k: [] for k in K + ("rank_med", "rank_p90", "rank1")} for L in LAYERS}
    npos = {L: {k: [] for k in K} for L in LAYERS}
    nrand = {L: {k: [] for k in K} for L in LAYERS}
    n3 = {L: {k: [] for k in K} for L in LAYERS}     # N3: метка соседнего дока
    aniso127 = {L: {k: [] for k in K} for L in LAYERS}
    aniso_all_lean = {L: [] for L in LAYERS}
    tilt127 = {L: [] for L in LAYERS}
    acc_pos = {L: [] for L in LAYERS}          # [nd][S] — для disk-only реанализа V1
    aniso_tilt127 = {L: [] for L in LAYERS}
    per_doc = []
    g_amp = []
    tie_positions = 0
    tie_total = 0

    for di, (dom, si, ids) in enumerate(docs):
        y = ids[1:S + 1]
        dkey = f"{dom}:{si}"
        rec = {"doc": dkey,
               "rep_ratio": float(len(np.unique(ids[S:2 * S])) / S), "per_layer": {}}
        rng_npos = np.random.default_rng(2100 + di)
        perms = [rng_npos.permutation(S) for _ in range(N_NULL)]
        rng_nrand = np.random.default_rng(14 + 1000 * di)
        rand_tok = rng_nrand.integers(0, V, size=(S, N_NULL))
        rand_tok = np.where(rand_tok == y[:, None], (rand_tok + 1) % V, rand_tok)

        for L in LAYERS:
            H = h_series(cks[L], dom, si)
            Z = (torch.from_numpy(H) @ E.T).numpy()            # [S,V] f32
            g = _rowgeom(Z)
            st = _stats(Z, g, y)
            a = _agg({"info": st["info"], "marg": st["marg"], "lean": st["lean"]})
            rank = (Z > st["zy"][:, None]).sum(axis=1) + 1
            hit = (g["amax"] == y)          # единственное место, где эталон сравнивается с меткой
            acc = float(np.mean(hit))
            ties = int(np.sum((Z == g["rowmax"].astype(np.float32)[:, None]).sum(axis=1) > 1))
            tie_positions += ties
            tie_total += S
            obs[L]["acc"].append(acc)
            obs[L]["info"].append(a["info"])
            obs[L]["marg"].append(a["marg"])
            obs[L]["lean"].append(a["lean"])
            acc_pos[L].append([int(x) for x in hit])
            obs[L]["rank_med"].append(float(np.median(rank)))
            obs[L]["rank_p90"].append(float(np.percentile(rank, 90)))
            obs[L]["rank1"].append(float(np.mean(rank == 1)))
            del rank
            # N_pos: та же функция метрик, метки переставлены по позициям
            for pi in perms:
                yl = y[pi]
                rn = _stats(Z, g, yl)
                an = _agg({"info": rn["info"], "marg": rn["marg"], "lean": rn["lean"]})
                for k in ("info", "marg", "lean"):
                    npos[L][k].append(an[k])
                npos[L]["acc"].append(float(np.mean(g["amax"] == yl)))
            # N3: та же функция метрик, метка СОСЕДНЕГО дока (нет общего компонента?)
            y3 = docs[(di + 1) % nd][2][1:S + 1]
            r3 = _stats(Z, g, y3)
            a3 = _agg({"info": r3["info"], "marg": r3["marg"], "lean": r3["lean"]})
            for k in ("info", "marg", "lean"):
                n3[L][k].append(a3[k])
            n3[L]["acc"].append(float(np.mean(g["amax"] == y3)))
            # N_rand: случайные токены в тех же строках
            for j in range(N_NULL):
                rn = _stats(Z, g, rand_tok[:, j])
                an = _agg({"info": rn["info"], "marg": rn["marg"], "lean": rn["lean"]})
                for k in ("info", "marg", "lean"):
                    nrand[L][k].append(an[k])
                nrand[L]["acc"].append(float(np.mean(g["amax"] == rand_tok[:, j])))
            rec["per_layer"][str(L)] = {
                "acc": acc, "acc_p127": float(g["amax"][-1] == y[-1]),
                "info": _f(a["info"]), "marg": _f(a["marg"]), "lean": _f(a["lean"]),
                "m_p127": float(st["m"][-1]), "marg_p127": float(st["marg"][-1]),
                "lean_p127": float(st["lean"][-1]),
                "rank_med": float(np.median(obs[L]["rank_med"][-1])),
                "zy_p127": float(st["zy"][-1]), "zbar_p127": float(g["zbar"][-1]),
                "t_norm_p127": float(g["t_norm"][-1]), "ties": ties,
            }
            tilt127[L].append(Z[-1].astype(np.float32) - np.float32(g["zbar"][-1]))
            # CTRL_aniso: шум той же нормы (p=127 всегда; все позиции — подмножество доков)
            rng_a = np.random.default_rng(3100 + di * 7 + L)
            hnorm = float(np.linalg.norm(H[-1]))
            xi = rng_a.standard_normal(D).astype(np.float32)
            h_a = torch.from_numpy(xi * np.float32(hnorm / float(np.linalg.norm(xi))))
            Zc = (h_a @ E.T).numpy()[None, :]
            gc = _rowgeom(Zc)
            rc = _stats(Zc, gc, y[-1:])
            ac = _agg({"info": rc["info"], "marg": rc["marg"], "lean": rc["lean"]})
            aniso127[L]["acc"].append(float(gc["amax"][0] == y[-1]))
            for k in ("info", "marg", "lean"):
                aniso127[L][k].append(ac[k])
            aniso_tilt127[L].append(Zc[0].astype(np.float32) - np.float32(gc["zbar"][0]))
            del Zc
            if di < ANISO_SUBSET_DOCS:
                hn = np.linalg.norm(H, axis=1)
                xi2 = rng_a.standard_normal((S, D)).astype(np.float32)
                xi2 *= (hn / np.linalg.norm(xi2, axis=1))[:, None]
                Zc2 = (torch.from_numpy(xi2) @ E.T).numpy()
                gc2 = _rowgeom(Zc2)
                rc2 = _stats(Zc2, gc2, y)
                aniso_all_lean[L].append(_f(_agg({"lean": rc2["lean"]})["lean"]))
                del Zc2
            del Z
        if 22 in LAYERS and 23 in LAYERS:
            num = rec["per_layer"]["23"]["zy_p127"] - rec["per_layer"]["23"]["zbar_p127"]
            den = rec["per_layer"]["22"]["zy_p127"] - rec["per_layer"]["22"]["zbar_p127"]
            g_amp.append({"doc": dkey, "num": float(num), "den": float(den),
                          "g": (float(num / den) if den > 0 else None)})
        per_doc.append(rec)
        print(f"# doc {di} {dkey} ({time.time() - t0:.0f}s)", flush=True)
    stages["main_pass"] = float(time.time() - t0)

    # ---------- G4: acc == P(rank=1) с точностью до позиций с ничьей ----------
    g4_max = max(abs(obs[L]["acc"][i] - obs[L]["rank1"][i]) for L in LAYERS for i in range(nd))
    tie_frac = tie_positions / max(tie_total, 1)
    g4 = bool(g4_max <= tie_frac + 1e-12)
    print(f"=== G4 |acc−P(rank=1)| max={g4_max:.3e} tie_frac={tie_frac:.2e}: "
          f"{'OK' if g4 else 'ABORT'}", flush=True)

    # ---------- G3: воспроизведение AT0_11 r3 (p=127) ----------
    ref = json.load(open(REF_AT0_11))["block_A"]["per_layer"]
    # G3 применим только при nd==32: эталон AT0_11 — среднее по 32 докам. Промежуточные прогоны
    # (nd<32) статус SMOKE и вердиктов не публикуют, поэтому G3 для них «не применим», а не «пройден».
    g3_applicable = (nd == 32)
    g3_rows, g3_ok = {}, True
    for L in LAYERS:
        r = ref[str(L)]
        m_new = float(np.mean([per_doc[i]["per_layer"][str(L)]["m_p127"] for i in range(nd)]))
        marg_new = float(np.mean([per_doc[i]["per_layer"][str(L)]["marg_p127"] for i in range(nd)]))
        top1_new = float(np.mean([per_doc[i]["per_layer"][str(L)]["acc_p127"] for i in range(nd)]))
        d_m = abs(m_new - float(r["m_mean"])) / max(abs(float(r["m_mean"])), 1e-30)
        d_marg = abs(marg_new - float(r["marg_mean"]))
        d_top = abs(top1_new - float(r["top1_frac"]))
        ok = (d_m <= 1e-4) and (d_marg <= 1e-5) and (d_top <= 1e-12)
        g3_ok = g3_ok and ok
        g3_rows[str(L)] = {"m_new": m_new, "m_ref": float(r["m_mean"]), "rel_d_m": d_m,
                           "marg_new": marg_new, "marg_ref": float(r["marg_mean"]), "d_marg": d_marg,
                           "top1_new": top1_new, "top1_ref": float(r["top1_frac"]), "d_top1": d_top,
                           "ok": bool(ok)}
    g3_verdict = ("OK" if g3_ok else "ABORT") if g3_applicable else "NOT_APPLICABLE(nd<32)"
    print(f"=== G3 AT0_11 repro: {g3_verdict} "
          + " ".join(f"L{L}:relΔm={g3_rows[str(L)]['rel_d_m']:.1e}" for L in LAYERS), flush=True)
    gates_ok = bool(g1 and pool_ok and g4 and (g3_ok if g3_applicable else True))
    stages["gates"] = float(time.time() - t0)

    # ---------- агрегаты ----------
    def pct(arr, q):
        return float(np.percentile(np.asarray(arr, dtype=np.float64), q))

    per_layer = {}
    for L in LAYERS:
        per_layer[str(L)] = {
            "acc": {"obs": _f(np.mean(obs[L]["acc"])),
                    "null_pos_p99": pct(npos[L]["acc"], 99), "null_pos_mean": _f(np.mean(npos[L]["acc"])),
                    "null_rand_mean": _f(np.mean(nrand[L]["acc"])),
                    "null_rand_p99": pct(nrand[L]["acc"], 99),
                    "aniso_p127": _f(np.mean(aniso127[L]["acc"])),
                    "per_doc": [_f(x) for x in obs[L]["acc"]]},
            "info": {"obs": _f(np.mean(obs[L]["info"])),
                     "null_pos_p99": pct(npos[L]["info"], 99),
                     "null_rand_mean": _f(np.mean(nrand[L]["info"])),
                     "null_rand_p99": pct(nrand[L]["info"], 99),
                     "aniso_p127": _f(np.mean(aniso127[L]["info"]))},
            "marg": {"obs": _f(np.mean(obs[L]["marg"])), "null_pos_p99": pct(npos[L]["marg"], 99),
                     "null_rand_mean": _f(np.mean(nrand[L]["marg"])),
                     "null_rand_p99": pct(nrand[L]["marg"], 99),
                     "aniso_p127": _f(np.mean(aniso127[L]["marg"]))},
            "lean_aniso_report": {"aniso_p127": _f(np.mean(aniso127[L]["lean"]))},
            "lean": {"obs": _f(np.mean(obs[L]["lean"])), "null_pos_p99": pct(npos[L]["lean"], 99),
                    "null_pos_mean": _f(np.mean(npos[L]["lean"])),
                    "null_rand_mean": _f(np.mean(nrand[L]["lean"])),
                    "null_rand_p99": pct(nrand[L]["lean"], 99),
                    "aniso_p127": _f(np.mean(aniso127[L]["lean"])),
                    "aniso_p127_per_doc": [_f(x) for x in aniso127[L]["lean"]],
                    "aniso_allpos_subset": (_f(np.mean(aniso_all_lean[L])) if aniso_all_lean[L] else None),
                    "per_doc": [_f(x) for x in obs[L]["lean"]]},
            "N3_foreign_doc_label": {
                "acc": _f(np.mean(n3[L]["acc"])), "acc_p99": pct(n3[L]["acc"], 99),
                "info": _f(np.mean(n3[L]["info"])), "lean": _f(np.mean(n3[L]["lean"])),
                "lean_p99": pct(n3[L]["lean"], 99)},
            "rank": {"med": _f(np.median(obs[L]["rank_med"])), "p90": _f(np.median(obs[L]["rank_p90"]))},
            "tilt_gram_p127": gram_pr(np.stack(tilt127[L], axis=0)),
            "tilt_gram_p127_aniso": gram_pr(np.stack(aniso_tilt127[L], axis=0)),
            "tilt_pr_norm_p127": _pr_norm(np.stack(tilt127[L], axis=0)),
            "tilt_pr_norm_p127_aniso": _pr_norm(np.stack(aniso_tilt127[L], axis=0)),
            "acc_by_position": [_f(x) for x in np.mean(np.asarray(acc_pos[L], dtype=np.float64), axis=0)],
            "acc_per_doc_by_position": acc_pos[L],
        }
    if "23" in per_layer:
        L23info = per_layer["23"]["info"]["obs"]
        for L in LAYERS:
            per_layer[str(L)]["info"]["frac_of_L23"] = (
                _f(per_layer[str(L)]["info"]["obs"] / L23info) if L23info != 0 else None)

    last_block = {}
    if g_amp:
        gs = [x["g"] for x in g_amp if x["g"] is not None]
        last_block = {"per_doc": g_amp, "n_den_pos": len(gs),
                      "median_g": (_f(np.median(gs)) if gs else None),
                      "n_g_gt1": int(sum(1 for g in gs if g > 1)), "n_docs": len(g_amp)}

    # ---------- вердикты (пре-рег §5 ТЗ) ----------
    verdicts, rules = {}, {}
    rules["V1"] = ("DECISION_GRADUAL ⟺ acc(18)>p99(N_pos acc(18)) И acc(19)>acc(18) И acc(22)>acc(19); "
                   "DECISION_DISCRETE ⟺ acc(18)≤p99; иначе MIXED (не вердикт)")
    if all(str(L) in per_layer for L in (18, 19, 22)):
        a18, a19, a22 = (per_layer[str(L)]["acc"] for L in (18, 19, 22))
        if a18["obs"] > a18["null_pos_p99"] and a19["obs"] > a18["obs"] and a22["obs"] > a19["obs"]:
            verdicts["V1"] = "DECISION_GRADUAL"
        elif a18["obs"] <= a18["null_pos_p99"]:
            verdicts["V1"] = "DECISION_DISCRETE"
        else:
            verdicts["V1"] = "MIXED"
    else:
        verdicts["V1"] = "NOT_EVALUATED"

    rules["V2"] = ("LAST_BLOCK_AMPLIFIES ⟺ median_g>3 И #{g>1}≥25/32 (только доки с den>0); "
                   "n_den_pos<25 → NOT_TESTABLE; иначе LAST_BLOCK_CREATES")
    if last_block:
        if last_block["n_den_pos"] < 25:
            verdicts["V2"] = "NOT_TESTABLE"
        elif last_block["median_g"] > 3 and last_block["n_g_gt1"] >= 25:
            verdicts["V2"] = "LAST_BLOCK_AMPLIFIES"
        else:
            verdicts["V2"] = "LAST_BLOCK_CREATES"
    else:
        verdicts["V2"] = "NOT_EVALUATED"

    rules["V3"] = ("TILT_IS_DIRECTION ⟺ PR≤3 И top_share≥0.4 И PR<0.5·PR_aniso хотя бы на 2/6 слоёв; "
                   "иначе TILT_DISTRIBUTED")
    n_dir = 0
    for L in LAYERS:
        go = per_layer[str(L)]["tilt_gram_p127"]
        if go["PR"] <= 3.0 and go["top_share"] >= 0.4 and \
                go["PR"] < 0.5 * per_layer[str(L)]["tilt_gram_p127_aniso"]["PR"]:
            n_dir += 1
    verdicts["V3"] = "TILT_IS_DIRECTION" if n_dir >= 2 else "TILT_DISTRIBUTED"
    verdicts["_n_layers_direction"] = n_dir

    rules["V4"] = ("LEAN_BUILDS_WITH_DEPTH ⟺ Spearman(lean_l, depth)=1 по 6 слоям И "
                   "lean(22)>p99(CTRL_aniso lean(22) по докам); иначе NO_MONOTONE_LEAN")
    depths = np.asarray(sorted(float(L) for L in LAYERS))
    lean_series = np.asarray([per_layer[str(int(L))]["lean"]["obs"] for L in LAYERS])
    rho_depth = spearman(depths, lean_series)
    rho_depth = 0.0 if rho_depth is None else float(rho_depth)
    lean_ok = abs(rho_depth - 1.0) < 1e-12
    if "22" in per_layer:
        lean_ok = lean_ok and (per_layer["22"]["lean"]["obs"] >
                              pct(per_layer["22"]["lean"]["aniso_p127_per_doc"], 99))
    verdicts["V4"] = "LEAN_BUILDS_WITH_DEPTH" if lean_ok else "NO_MONOTONE_LEAN"
    verdicts["_spearman_lean_depth"] = rho_depth

    # ---------- сверка вердиктов с r1 (машина та же, добавлены только поля) ----------
    prev_verdicts, verdicts_match = None, None
    if os.path.exists(REF_PREV):
        try:
            pv = json.load(open(REF_PREV)).get("verdicts") or None
            if pv:
                prev_verdicts, verdicts_match = pv, (pv == verdicts)
        except (OSError, ValueError) as e:
            print(f"# WARN: не прочитал предыдущий артефакт для сверки: {e}", flush=True)

    # ---------- артефакт ----------
    payload = {
        "experiment": "AT0_14", "machine": "at0_14", "machine_subrevision": "r1d",
        "r1b_note": ("поля disk-only реанализа добавлены (lam_all, gram 32x32, PR по нормированным "
                     "наклонам, acc по позициям); правила §5 ТЗ и наблюдаемые НЕ менялись; "
                     "вердикты r1b сверены с r1 (см. verdicts_match_r1)"),
        "r1d_note": ("после ответки на ревью: дедуп amax==label (одно место сверки с меткой), "
                     "G3_ok_effective=null при NOT_APPLICABLE, сверка вердиктов с ПРЕДЫДУЩИМ артефактом "
                     "r1c вместо самого OUT, md5 лога полем, TZ r1c/r1d — документация (S3=lean, Holm "
                     "снят, популяция p=127 vs 128, §6.4 vs §9, aniso-subset в §5, G4-допуск); "
                     "правила §5 и наблюдаемые НЕ менялись"),
        "r1c_note": ("после внешнего ревью AT0_14 (REVISE, MAJOR R5): исправлен двойной append lean "
                     "(per_doc содержал 64 значения), убраны мёртвые info_pos/lean_pos, ИСПОЛНЕН "
                     "объявленный ранее контроль N3 (метка соседнего дока), добавлены p99 для "
                     "null_rand, smoke больше не пишет в боевой OUT; правила §5 не менялись"),
        "marker": "AT0_14_DONE",
        "status": (("SMOKE" if SMOKE else "ok") if gates_ok else "ABORT"),
        "smoke": bool(SMOKE), "prereg": PREREG,
        "prereg_sha256": _sha256_file(os.path.join(ROOT, PREREG)),
        "script_sha256": _sha256_file(os.path.abspath(__file__)),
        "n_docs": nd, "layers": LAYERS, "S": S, "V": V, "D": D,
        "seeds": {"N_rand": 14, "N_pos": "2100+doc_idx", "CTRL_aniso": "3100+doc_idx*7+L",
                  "pipeline": 3},
        "constants": {"N_NULL": N_NULL, "ANISO_SUBSET_DOCS": ANISO_SUBSET_DOCS,
                      "lnV": float(np.log(V)), "tie_frac": tie_frac},
        "sources": {"jc": {str(L): {"path": JC[L], "sha256": _sha256_file(JC[L])} for L in LAYERS},
                    "pool": {"path": POOL, "sha256": _sha256_file(POOL)},
                    "embed": {"path": EMBED_PATH, "key": EMBED_KEY, "sha256": e_sha},
                    "ref_at0_11": {"path": REF_AT0_11, "sha256": _sha256_file(REF_AT0_11)}},
        "gates": {"G1_pipeline_maxdiff": pipe_max, "G1_gate": 1e-5, "G1_ok": bool(g1),
                  "G2_pool_fp": rebuilt, "G2_ok": bool(pool_ok),
                  "G3_at0_11_repro": g3_rows, "G3_ok": bool(g3_ok),
                  "G3_applicable": bool(g3_applicable), "G3_verdict": g3_verdict,
                  # не «пройден», когда не применим: на SMOKE сверять не с чем
                  "G3_ok_effective": (None if not g3_applicable else bool(g3_ok)),
                  "G4_acc_eq_rank1_max": g4_max, "G4_tie_frac": tie_frac, "G4_ok": bool(g4),
                  "G5_E_shape": [V, D]},
        "verdicts_prev": prev_verdicts, "verdicts_match_r1": verdicts_match,
        "per_layer": per_layer, "per_doc": per_doc,
        "last_block": last_block, "verdicts": verdicts, "verdict_rules": rules,
        "stages": stages, "duration_s": _f(time.time() - t0),
    }
    log_path = os.environ.get("AT14_LOG", "/tmp/at0_14.log")
    payload["log"] = {"path": log_path,
                      "md5_snapshot": (_md5_file(log_path) if os.path.exists(log_path) else None),
                      "note": ("md5 — снимок до финальных строк; полный md5 пишет обёртка "
                               "trackio_run в JSON-строке провенанса")}

    if (not gates_ok) or SMOKE:
        payload["verdicts"] = {}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status={payload['status']}, вердиктов нет)", flush=True)
        if SMOKE and gates_ok:
            print("AT0_14_SMOKE_DONE", flush=True)
            return
        print("ABORT: гейт не пройден — вердиктов нет", flush=True)
        sys.exit(2)

    dump_json_atomic(payload, OUT)
    print("=== РЕЗУЛЬТАТ ===", flush=True)
    for L in LAYERS:
        p = per_layer[str(L)]
        print(f"L{L}: acc={p['acc']['obs']:.3f} (null99={p['acc']['null_pos_p99']:.3f}) "
              f"info={p['info']['obs']:.3f} нат lean={p['lean']['obs']:.4f} "
              f"(aniso={p['lean']['aniso_p127']:.4f}) PR={p['tilt_gram_p127']['PR']:.1f} "
              f"(aniso {p['tilt_gram_p127_aniso']['PR']:.1f})", flush=True)
    print(f"last_block: median_g={last_block.get('median_g')} n_g>1={last_block.get('n_g_gt1')} "
          f"n_den_pos={last_block.get('n_den_pos')}", flush=True)
    print(f"verdicts: {verdicts}", flush=True)
    print(f"ARTEFAKT: {OUT} ({time.time() - t0:.0f}s)", flush=True)
    print("AT0_14_DONE", flush=True)


if __name__ == "__main__":
    main()
