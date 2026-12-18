"""AT0_8 — T0.8 «v_tangent period-p: локализация T0.1-плато» (r2).

Пре-рег: docs/AT0_8_prereg.md (r2). Сторона: v_tangent|L23, два рука:
arm A = 30 loopy-detected T0.3 (референс), arm B = P4-пул T0.1 (51 clean, primary).
Вопрос: плато k≥9 — узкие period-p линии или широкая структура.

r2 (самокоррекция): r1-метрика frac_narrow = peak3/S_doc была инверсна (отношение
средних: плоское плато → ≈1, узкая линия → ≫1) — заменена на детект-рейт (primary)
+ line_ratio (descriptive/guard). peak3/p_peak убраны из estimand'ов.

Канон (вербати, file-pinned): prism/field.py (vpath, acf_moments, f_dc, degen, dcurve),
detect_period — experiments/at0/AT0_3_area.py (вербати: thr 0.9, hthr 0.81),
pair-block null — experiments/at0/AT0_1_accounting.py (_perm_stat verbatim).
Анкоры: T0.1 store 1af1e9f3c1f14ba8 (G1/G3), AT0_3_AREA.json sha16 8fe61affb13b443f (G2/G5).
Trackio: at0_8_vtanp_r2 (AGENTS: обязательный для CPU).
Smoke: AT0_8_SMOKE=1 — 3 дока (2 arm A + 1 arm B) × 19 суррогатов, без гейтов G1–G3/G5.
"""
import atexit
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

ROOT = "/home/survivor/work/prism"
sys.path.insert(0, os.path.join(ROOT, "experiments", "at0"))
os.environ.setdefault("TRACKIO_DIR", os.path.join(ROOT, ".trackio"))

# ---------------------------------------------------------------- канон (G1′)
def _sl(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod

_pf = _sl("prism_field_pinned", os.path.join(ROOT, "prism/core/field.py"))
vpath, dcurve, acf_moments, f_dc, degen = (_pf.vpath, _pf.dcurve, _pf.acf_moments,
                                           _pf.f_dc, _pf.degen)
_nulls = _sl("prism_nulls", os.path.join(ROOT, "prism/core/nulls_and_stats.py"))
binom_sf = _nulls.binom_sf

# detect_period — вербати AT0_3_area.py:405 (не импортировать: там тяжёлые импорты)
def detect_period(rho, K, thr=0.9, hthr=0.81):
    """p = наименьший k>=2 с rho(k)>=thr И rho(2k)>=hthr (гармоника, r3 §3.3).
    rho — T-нормировка, 1-based лаги (rho[k-1] = c(k)/c(0)). None если не найден."""
    rho = np.asarray(rho, dtype=float)
    for k in range(2, int(K) // 2 + 1):
        if rho[k - 1] >= thr and rho[2 * k - 1] >= hthr:
            return int(k)
    return None

# ---------------------------------------------------------------- константы
K = 96
B_SURR = 199
SEED_STRIDE = 1009
SEED_BASE = 2026            # конвенция T0.6/T0.7: seed = 2026 + doc_idx*1009 + s
BOOT_SEED, BOOT_B = 117, 1000   # конвенция T0.1 boot_diffs
LAYERS = [23]
GEN = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
OWN = os.path.join(ROOT, "results/e64/tpu_v8/P1_own.npz")
COR = os.path.join(ROOT, "results/e64/tpu_v8/P2_corpus.npz")
STORE_T01 = os.path.join(ROOT, "results/AT0/store/1af1e9f3c1f14ba8.json")
T03 = os.path.join(ROOT, "results/AT0/AT0_3_AREA.json")
OUT = os.path.join(ROOT, "results/AT0/AT0_8_VTANP.json")
OUT_STORE = os.path.join(ROOT, "results/AT0/AT0_8_VTANP_store.json")
OUT_MAN = os.path.join(ROOT, "results/AT0/AT0_8_VTANP_manifest.json")
LOG = os.path.join(ROOT, "logs/AT0_8_run.log")

# T0.1 P4-анкор (финальный прогон: results/AT0/T0_ACCOUNTING.json, NNULL=199;
# est/CI совпадают со store 1af1e9f3c1f14ba8 — тот же пул 51):
ANCHOR = {
    "est_median": 0.0019385052599123764,
    "ci_median": [0.0006869265851350281, 0.003384692508133957],
    "null_E": -0.002227762750210529,
    "p_perm": 0.005,
    "n_docs": 51,
}
SMOKE = bool(os.environ.get("AT0_8_SMOKE"))
REVISION = os.environ.get("AT0_8_REVISION", "r2")
T03_SHA16 = "8fe61affb13b443f"
FIELD_PY = os.path.join(ROOT, "prism/core/field.py")
FIELD_SHA256 = "bcc607c561f95e3ed7aaf07677d088159aeb572b804c2f32fc9c5f4c26396532"  # G1' T0.1

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

_log_lines = []
def logline(s=""):
    line = (time.time() - T0) if T0 is not None else 0.0
    txt = f"[{line:7.1f}] {s}"
    print(txt, flush=True)
    _log_lines.append(txt)

T0 = None  # заводится в main

# ---------------------------------------------------------------- данные
def load_source(path, kind):
    """Вербати AT0_1_accounting.py:load_source (LAYERS=[23])."""
    z = np.load(path, allow_pickle=True)
    docs = {}
    if kind == "gen":
        meta = json.load(open(path.replace(".npz", "_meta.json")))
        for n in meta:
            d = {L: (np.asarray(z[f"{n}_L{L}_u"], dtype=np.float64),
                     np.asarray(z[f"{n}_L{L}_hn"], dtype=np.float64)) for L in LAYERS}
            docs[n] = {"layers": d, "toks": np.asarray(z[f"{n}_tok"]), "source": "gen_layers"}
    else:
        prefix = "own_w" if os.path.basename(path).startswith("P1") else "cor_w"
        for i in range(16):
            n = f"{prefix}{i}"
            h = np.asarray(z[f"{n}_L23"], dtype=np.float64)
            hn = np.linalg.norm(h, axis=1)
            u = h / np.maximum(hn, 1e-12)[:, None]
            toks = np.asarray(z[f"{n}_tok"]) if f"{n}_tok" in z.files else np.array([], dtype=np.int64)
            docs[n] = {"layers": {23: (u, hn)}, "toks": toks,
                       "source": "P1_own" if prefix == "own_w" else "P2_corpus"}
    return docs

K_ALPHABET = (24, 32, 96)
def k_of(n):
    ok = [k for k in K_ALPHABET if k <= n - 1]
    return max(ok) if ok else None

def build_doc(d):
    """(u, hn) → объекты L23 + ACF v_tangent/du_unit (полные, с gram-аудитом)."""
    u, hn = d["layers"][23]
    U = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    h = U * hn[:, None]
    dh = h[1:] - h[:-1]
    du = U[1:] - U[:-1]
    V, dropped = vpath(U, hn)
    vc = dcurve(V, np.arange(1, min(K + 1, V.shape[0])))
    deg, mcos, share = degen(vc, d["toks"])
    acf_vt = acf_moments(V, min(K, V.shape[0] - 1))
    acf_du = acf_moments(du, min(K, du.shape[0] - 1))
    return {
        "V": V, "dh": dh, "du": du, "dropped": int(dropped),
        "K_vt": k_of(V.shape[0]), "K_dh": k_of(dh.shape[0]), "K_du": k_of(du.shape[0]),
        "degen": bool(deg), "N_vt": int(V.shape[0]),
        "acf_vt": acf_vt, "acf_du": acf_du,
        "f_dc_vt": float(f_dc(V)),
    }

# ---------------------------------------------------------------- band-ACF (G6)
def band_acf(x, Kb):
    """ACF только по k<=Kb (без gram-аудита по всем N−1 лагам) — для суррогатов.
    Формулы — те же, что acf_moments (field.py): c(k)/c0 и c(k)/Σ_{t<N−k}‖x_t‖²."""
    x = np.asarray(x, dtype=np.float64)
    N = x.shape[0]
    if not (0 < Kb <= N - 1):
        raise ValueError(f"band_acf: Kb={Kb} вне [1, N-1={N-1}]")
    c0 = float(np.einsum("ij,ij->i", x, x).sum())
    if c0 <= 0:
        raise ValueError("band_acf: c(0) = 0")
    e = np.einsum("ij,ij->i", x, x)
    S = np.cumsum(e)
    c = np.empty(Kb, dtype=np.float64)
    for k in range(1, Kb + 1):
        c[k - 1] = float(np.einsum("ij,ij->i", x[:N - k], x[k:]).sum())
    d = S[N - 2 - np.arange(Kb)]
    m = float(np.linalg.norm(x.mean(axis=0)) ** 2)
    mean_n2 = float(e.mean())
    return {"c0": c0, "c": c, "rho": c / c0, "rho_Tk": c / d, "f_dc": m / mean_n2}

# ---------------------------------------------------------------- pair-block (T0.1 verbatim)
BLK_NULL = 2
def perm_stat(x, f, seed, blk=BLK_NULL):
    """Вербати AT0_1_accounting.py:_perm_stat (S_band = mean_{k=9..96}(rho_Tk − f))."""
    n = x.shape[0]
    nb, rem = divmod(n, blk)
    rng = np.random.default_rng(seed)
    bp = rng.permutation(nb)
    idx = np.empty(n, dtype=np.int64)
    core = np.empty(nb * blk, dtype=np.int64)
    for j in range(blk):
        core[j::blk] = bp * blk + j
    idx[:nb * blk] = core
    if rem:
        idx[nb * blk:] = np.arange(nb * blk, n)
    xp = x[idx]
    e = np.einsum("ij,ij->i", xp, xp)
    S = np.cumsum(e)
    Kk = min(K, n - 1)
    vals = []
    for k in range(9, Kk + 1):
        ck = float(np.einsum("ij,ij->i", xp[:n - k], xp[k:]).sum())
        vals.append(ck / float(S[n - 1 - k]))
    return float(np.mean(vals)) - f

# ---------------------------------------------------------------- статистика
def s_doc(rho_Tk, f):
    """T0.1 P4 per-doc статистика: mean_{k=9..96} rho_Tk(k) − f_dc."""
    rt = np.asarray(rho_Tk, dtype=float)
    return float(np.mean(rt[8:K])) - f

def peak3(rho_Tk, f, p):
    """(descriptive, store только) mean_{k∈{p,2p,3p}∩[9,96]} (rho_Tk(k) − f)."""
    lags = [k for k in (p, 2 * p, 3 * p) if 9 <= k <= K]
    if not lags:
        return None
    rt = np.asarray(rho_Tk, dtype=float)
    return float(np.mean([rt[k - 1] - f for k in lags]))

def line_ratio(rho_Tk, f, p, S):
    """r2: (rho_Tk(p) − f_dc) / S_doc. Плоское плато → ≈1, узкая линия → ≫1."""
    if p is None or S is None or S <= 0:
        return None
    rt = np.asarray(rho_Tk, dtype=float)
    return float((rt[p - 1] - f) / S)

def r_acf(rho_Tk, kk):
    """Узость (T0.6 C1, ACF-домен): rho_Tk(k)/max(mean(rho_Tk(k±1)), 1e-9)."""
    rt = np.asarray(rho_Tk, dtype=float)
    lo = max(kk - 1, 1)
    hi = min(kk + 1, len(rt))
    neigh = [rt[j - 1] for j in range(lo, hi + 1) if j != kk]
    if not neigh:
        return None
    return float(rt[kk - 1] / max(float(np.mean(neigh)), 1e-9))

def k_star(rho_Tk):
    """argmax_{k∈[9,96]} rho_Tk(k), первый при равенстве."""
    rt = np.asarray(rho_Tk, dtype=float)
    band = rt[8:K]
    return int(np.argmax(band)) + 9

def binom_two_sided(k, n, p0):
    """Двусторонний binomial p-value (точный, math.comb): 2·min(P(X<=k), P(X>=k)), ≤1.
    p0=0: p = 0 при k≥1, p = 1 при k=0 (формула ниже даёт это сама: 0^0=1, 0^j=0)."""
    p_ge = binom_sf(k, n, p0)
    p_le = 1.0 - binom_sf(k + 1, n, p0) if k + 1 <= n else 0.0
    return float(min(1.0, 2.0 * min(p_le, p_ge)))

def boot_median(vals, seed=BOOT_SEED, b=BOOT_B):
    """Перцентильный бутстрап медианы (конвенция T0.1 boot_diffs)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    n = len(v)
    boots = np.array([float(np.median(v[rng.integers(0, n, n)])) for _ in range(b)])
    return float(np.median(v)), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

# ---------------------------------------------------------------- main
def main():
    global T0
    T0 = time.time()
    logline(f"AT0_8 v_tanp start (revision={REVISION}, smoke={SMOKE}, "
            f"python={sys.executable})")

    # trackio
    tr = None
    tr_done = [False]
    if not SMOKE:
        try:
            import trackio
        except Exception as e:
            raise SystemExit(f"trackio: модуль не установлен (AGENTS): {e}")
        script_sha = ""
        import hashlib
        with open(os.path.abspath(__file__), "rb") as f:
            script_sha = hashlib.sha256(f.read()).hexdigest()
        cfg = {"device": "cpu", "model": "Qwen3.5-0.8B (states: gen_layers_qwen.npz + "
                 "P1_own/P2_corpus npz)", "log": os.path.abspath(LOG),
               "revision": REVISION, "script_sha": script_sha,
               "seed": SEED_BASE, "b_surr": B_SURR, "k": K}
        tr = trackio.init(project="prism", name=f"at0_8_vtanp_{REVISION}",
                          group="AT0_8", config=cfg)
        tr.log({"started": 1.0}, step=0)

        def _trackio_on_exit():
            if not tr_done[0]:
                try:
                    tr.log({"finished_at": datetime.now().isoformat(), "status": "crash",
                            "error": "unhandled exception / abort"},
                           step=round(time.time() - T0, 1))
                    tr.finish()
                except Exception:
                    pass
        atexit.register(_trackio_on_exit)

    def tstage(name):
        if tr is not None:
            tr.log({"stage": name, "stage_s": round(time.time() - T0, 1)},
                   step=round(time.time() - T0, 1))

    gates = {}

    # ============================ загрузка объектов ============================
    tstage("load")
    docs = {}
    docs.update(load_source(GEN, "gen"))
    docs.update(load_source(OWN, "state"))
    docs.update(load_source(COR, "state"))
    assert len(docs) == 96, f"ожидалось 96 доков, получено {len(docs)}"
    logline("loaded 96 docs (gen 64 + own 16 + corpus 16)")

    t03 = json.load(open(T03))
    ps = t03["results"]["period_structure"]["per_doc"]
    loop_map = {n: v.get("p") for n, v in ps["loopy"].items()}
    armA = sorted(n for n, p in loop_map.items() if p is not None)
    assert len(armA) == 30, f"arm A: ожидается 30 loopy-detected, получено {len(armA)}"

    tstage("objects")
    built = {}
    for nm in sorted(docs):
        built[nm] = build_doc(docs[nm])
    logline(f"built objects + ACF for {len(built)} docs")

    # ============================ пулы (G4) ====================================
    armB_cand = [nm for nm in sorted(docs)
                 if not built[nm]["degen"]
                 and {built[nm]["K_vt"], built[nm]["K_dh"], built[nm]["K_du"]} == {K}]
    armB = sorted(armB_cand)
    if not SMOKE:
        assert len(armB) == ANCHOR["n_docs"], \
            f"G4 FAIL: arm B = {len(armB)} != {ANCHOR['n_docs']} (P4-пул T0.1)"
        assert not (set(armA) & set(armB)), "G4 FAIL: arm A ∩ arm B != ∅"
    gates["G4_pools"] = {"armA": len(armA), "armB": len(armB),
                         "armB_docs": armB if not SMOKE else armB[:1],
                         "note": "arm A = loopy-detected T0.3 (degen); arm B = nondegen ∩ K=96 (clean)"}
    logline(f"pools: arm A = {len(armA)}, arm B = {len(armB)}")

    pool = sorted(armA + armB)
    doc_idx = {n: i for i, n in enumerate(pool)}

    if SMOKE:
        # смоук: 2 arm A + 1 arm B, без анкорных гейтов
        armA = armA[:2]
        armB = armB[:1]
        pool = sorted(armA + armB)
        doc_idx = {n: i for i, n in enumerate(pool)}
        built_smoke = {n: built[n] for n in pool}
        B_eff = 19
        logline(f"SMOKE: arm A = {armA}, arm B = {armB}, B={B_eff}")
    else:
        built_smoke = built
        B_eff = B_SURR

    # ============================ G3: anchor v_tangent (arm B) =================
    if not SMOKE:
        store = json.load(open(STORE_T01))
        sp = store["per_doc"]
        worst = 0.0
        s_docs_store = {}
        for nm in armB:
            cell = sp[nm]["layers"]["23"]["v_tangent"]["median"]
            got = built_smoke[nm]
            for field, key in (("rho", "rho"), ("rho_Tk", "rho_Tk")):
                a = np.asarray(cell[key], dtype=float)
                b = np.asarray(got["acf_vt"][key], dtype=float)[:len(a)]
                assert len(a) == len(b), f"G3 {nm}: len {key} {len(a)} != {len(b)}"
                worst = max(worst, float(np.max(np.abs(a - b))))
            worst = max(worst, abs(cell["f_dc"] - got["f_dc_vt"]))
            worst = max(worst, abs(cell["r"] - got["acf_vt"]["r"]))
            s_docs_store[nm] = s_doc(cell["rho_Tk"], cell["f_dc"])
        assert worst < 1e-12, f"G3 FAIL: max|diff| v_tangent = {worst}"
        gates["G3_vt_anchor"] = {"max_abs_diff": worst, "tol": 1e-12}
        logline(f"G3 OK: max|diff| v_tangent vs store = {worst:.3e}")

    # ============================ G1: P4-анкор (arm B) ==========================
    if not SMOKE:
        s_real = {nm: s_doc(built_smoke[nm]["acf_vt"]["rho_Tk"], built_smoke[nm]["f_dc_vt"])
                  for nm in armB}
        for nm in armB:
            d = abs(s_real[nm] - s_docs_store[nm])
            assert d < 1e-12, f"G1 FAIL: S_doc {nm} = {s_real[nm]} vs store {s_docs_store[nm]}"
        est, ci = boot_median(list(s_real.values()))
        assert abs(est - ANCHOR["est_median"]) < 1e-12, \
            f"G1 FAIL: est_median {est} != {ANCHOR['est_median']}"
        assert all(abs(ci[i] - ANCHOR["ci_median"][i]) < 1e-12 for i in range(2)), \
            f"G1 FAIL: CI {ci} != {ANCHOR['ci_median']}"
        gates["G1_p4_anchor"] = {"est_median": est, "ci_median": ci,
                                 "anchor": ANCHOR, "tol": 1e-12}
        logline(f"G1 OK: est_median = {est:.15f} (anchor bit-eq), CI = {ci}")

    # ============================ G2: T0.3 p-map (все 96, du_unit) ==============
    if not SMOKE:
        t03_pmap = {}
        for cls in ("loopy", "clean", "remainder"):
            for n, v in ps[cls].items():
                t03_pmap[n] = v.get("p")
        n_mismatch = 0
        detail = {}
        for nm in sorted(docs):
            b = built[nm]
            if b["K_du"] is None:
                continue
            p_got = detect_period(b["acf_du"]["rho"], b["K_du"])
            p_exp = t03_pmap.get(nm)
            if p_got != p_exp:
                n_mismatch += 1
                detail[nm] = {"got": p_got, "expected": p_exp}
        assert n_mismatch == 0, f"G2 FAIL: {n_mismatch} mismatches: {detail}"
        gates["G2_t03_pmap"] = {"n_docs": 96, "n_detected": sum(1 for v in t03_pmap.values() if v is not None),
                                "mismatches": 0}
        logline("G2 OK: du_unit p-map bit-identical (30 detected)")

    # ============================ G5: T0.3 артефакт sha ========================
    if not SMOKE:
        t03_sha = sha256_file(T03)
        assert t03_sha.startswith(T03_SHA16), \
            f"G5 FAIL: sha256(T0.3) = {t03_sha[:16]} != {T03_SHA16}…"
        gates["G5_t03_sha"] = {"sha16": T03_SHA16, "full": t03_sha}
        logline(f"G5 OK: T0.3 sha16 = {t03_sha[:16]}")
        # G5b: field.py закреплён (G1' T0.1) — канон не сместился
        fld_sha = sha256_file(FIELD_PY)
        assert fld_sha == FIELD_SHA256, \
            f"G5b FAIL: sha256(field.py) = {fld_sha[:16]} != {FIELD_SHA256[:16]}… (канон сместился — стоп)"
        gates["G5b_field_sha"] = {"sha16": fld_sha[:16]}
        logline(f"G5b OK: field.py sha16 = {fld_sha[:16]}")

    # ============================ per-doc estimand'ы ===========================
    tstage("estimatands")
    per_doc = {}
    for nm in pool:
        b = built_smoke[nm]
        rho = b["acf_vt"]["rho"]
        rt = b["acf_vt"]["rho_Tk"]
        f = b["f_dc_vt"]
        S = s_doc(rt, f)
        p_vt = detect_period(rho, min(K, len(rho)))
        pk = peak3(rt, f, p_vt) if p_vt is not None else None
        lr = line_ratio(rt, f, p_vt, S)
        ks = k_star(rt)
        Rk = r_acf(rt, ks)
        per_doc[nm] = {
            "arm": "A" if nm in armA else "B",
            "N_vt": b["N_vt"], "dropped": b["dropped"],
            "S_doc": S, "p_vt": p_vt, "line_ratio": lr, "peak3_desc": pk,
            "k_star": ks, "rho_Tk_kstar": float(rt[ks - 1]),
            "R_acf_kstar": Rk,
            "f_dc": f, "r": b["acf_vt"]["r"],
            "t03_p": loop_map.get(nm),
        }
    logline(f"per-doc estimands: {sum(1 for v in per_doc.values() if v['p_vt'] is not None)} detected / {len(pool)}")

    # ============================ суррогаты ====================================
    tstage("surrogates")
    # G6: band_acf == acf_moments (3 дока × 1 сид) — до массового расчёта
    if not SMOKE:
        g6_worst = 0.0
        for nm in pool[:3]:
            rng = np.random.default_rng(SEED_BASE + doc_idx[nm] * SEED_STRIDE)
            V = built_smoke[nm]["V"]
            g = rng.standard_normal(V.shape)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            ba = band_acf(g, min(K, g.shape[0] - 1))
            fa = acf_moments(g, min(K, g.shape[0] - 1))
            g6_worst = max(g6_worst, float(np.max(np.abs(ba["rho"] - fa["rho"]))),
                           float(np.max(np.abs(ba["rho_Tk"] - fa["rho_Tk"]))))
        assert g6_worst < 1e-12, f"G6 FAIL: band_acf vs acf_moments = {g6_worst}"
        gates["G6_band_acf"] = {"max_abs_diff": g6_worst, "tol": 1e-12}
        logline(f"G6 OK: band_acf == acf_moments (3 docs x 1 seed), max|diff| = {g6_worst:.3e}")

    surr = {}
    for nm in pool:
        V = built_smoke[nm]["V"]
        N, D = V.shape
        Kb = min(K, N - 1)
        pd = per_doc[nm]
        p_obs = pd["p_vt"]
        S_obs = pd["S_doc"]
        Rk_obs = pd["R_acf_kstar"]
        Ss = np.empty(B_eff)
        p_det_cnt = 0
        p_det_vals = []
        lr_null = np.full(B_eff, np.nan)
        Rk_null = np.full(B_eff, np.nan)
        for s in range(B_eff):
            rng = np.random.default_rng(SEED_BASE + doc_idx[nm] * SEED_STRIDE + s)
            g = rng.standard_normal((N, D))
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            ba = band_acf(g, Kb)
            Ss[s] = s_doc(ba["rho_Tk"], ba["f_dc"])
            pdet = detect_period(ba["rho"], Kb)
            if pdet is not None:
                p_det_cnt += 1
                p_det_vals.append(pdet)
            if p_obs is not None and Ss[s] > 0:
                lr_null[s] = (ba["rho_Tk"][p_obs - 1] - ba["f_dc"]) / Ss[s]
            ks_n = k_star(ba["rho_Tk"])
            Rk_null[s] = r_acf(ba["rho_Tk"], ks_n)
        surr[nm] = {
            "S_null": Ss.tolist(),
            "n_p_det": p_det_cnt, "p_det_vals": p_det_vals,
            "line_ratio_null": [None if np.isnan(x) else float(x) for x in lr_null],
            "R_acf_kstar_null": Rk_null.tolist(),
            "p_S": None, "p_Rk": None,
        }
        # per-doc p-values (dir-matched, +1-сглаживание)
        su = surr[nm]
        su["p_S"] = float((1 + int(np.sum(np.asarray(su["S_null"]) >= S_obs))) / (B_eff + 1))
        Rkv = np.asarray(su["R_acf_kstar_null"], dtype=float)
        su["p_Rk"] = float((1 + int(np.sum(Rkv >= Rk_obs))) / (B_eff + 1))
        su["Rk_null_p99"] = float(np.percentile(Rkv, 99))
    logline(f"dir-matched surrogates: {len(pool)} docs x B={B_eff} done")

    # pair-block (arm B; T0.1 verbatim: сиды (s+1)*1009 + i, i = индекс в sorted(53
    # nondegen) — pool5 T0.1, _null_sel выбирает 51 строк из 53-строчной матрицы)
    if not SMOKE:
        nong53 = sorted(nm for nm in built_smoke if not built_smoke[nm]["degen"])
        idx53 = {n: i for i, n in enumerate(nong53)}
        assert len(nong53) == 53, f"pool5: ожидается 53 nondegen, получено {len(nong53)}"
        pb = np.empty((len(armB), B_eff))
        for j, nm in enumerate(armB):
            i = idx53[nm]
            for s in range(B_eff):
                pb[j, s] = perm_stat(built_smoke[nm]["V"], built_smoke[nm]["f_dc_vt"], (s + 1) * 1009 + i)
        bn = np.median(pb, axis=0)
        pb_E = float(np.mean(bn))
        e = float(np.mean(bn))
        n_ge = int(np.sum(np.abs(bn - e) >= abs(est - e)))
        pb_p = (1 + n_ge) / (len(bn) + 1)
        gates["G1b_pairblock_null"] = {
            "E": pb_E, "p_perm": pb_p,
            "anchor_E": ANCHOR["null_E"], "anchor_p_perm": ANCHOR["p_perm"],
            "E_match": bool(abs(pb_E - ANCHOR["null_E"]) < 1e-12),
            "p_match": bool(abs(pb_p - ANCHOR["p_perm"]) < 1e-12),
        }
        logline(f"pair-block null (arm B): E = {pb_E:.9f} (anchor {ANCHOR['null_E']:.9f}), "
                f"p_perm = {pb_p:.6f} (anchor {ANCHOR['p_perm']:.6f})")

    # ============================ агрегаты и вердикт ==========================
    tstage("verdicts")
    def arm_stats(arm, names):
        det = [n for n in names if per_doc[n]["p_vt"] is not None]
        n_det = len(det)
        fdr = float(np.mean([surr[n]["n_p_det"] / B_eff for n in names]))
        p_bin = binom_two_sided(n_det, len(names), fdr)
        lr = [per_doc[n]["line_ratio"] for n in names
              if per_doc[n]["line_ratio"] is not None]
        lr_med, lr_ci = (boot_median(lr) if lr else (None, None))
        n_soft = sum(1 for n in names
                     if per_doc[n]["R_acf_kstar"] is not None
                     and per_doc[n]["R_acf_kstar"] > surr[n]["Rk_null_p99"])
        return {"n_docs": len(names), "n_detected": n_det,
                "detected": sorted(det),
                "det_rate": n_det / len(names) if names else None,
                "false_det_rate_dir": fdr,
                "binom_two_sided_p": p_bin,
                "line_ratio_median": lr_med, "line_ratio_ci": lr_ci,
                "n_line_docs": len(lr),
                "n_soft_Rkstar_above_null_p99": n_soft}

    armA_st = arm_stats("A", armA)
    armB_st = arm_stats("B", armB)
    logline(f"arm A: det {armA_st['n_detected']}/{armA_st['n_docs']} (fdr {armA_st['false_det_rate_dir']:.4f}, "
            f"p={armA_st['binom_two_sided_p']:.4f}); line_ratio med {armA_st['line_ratio_median']}")
    logline(f"arm B: det {armB_st['n_detected']}/{armB_st['n_docs']} (fdr {armB_st['false_det_rate_dir']:.4f}, "
            f"p={armB_st['binom_two_sided_p']:.4f}); line_ratio med {armB_st['line_ratio_median']}")

    A_sig = armA_st["binom_two_sided_p"] <= 0.05
    B_sig = armB_st["binom_two_sided_p"] <= 0.05
    fA = armA_st["line_ratio_median"]
    fB = armB_st["line_ratio_median"]

    verdict = None
    reason = []
    if A_sig and (fA is not None and fA >= 5.0) and (not B_sig):
        verdict = "a_LOOP_CHANNEL"
        reason.append("arm A: детект-рейт значимо выше dir-matched null И median line_ratio_A >= 5")
        reason.append("arm B: детект-рейт не значим")
    elif B_sig and (fB is not None and fB >= 5.0):
        verdict = "b_NON_SPECIFIC_NARROW"
        reason.append("arm B: детект-рейт значимо выше null И median line_ratio_B >= 5")
    elif (not B_sig):
        verdict = "c_BROAD"
        reason.append("arm B: детект-рейт не значим — k>=9-плато v_tangent — широкая структура")
    if verdict is None:
        verdict = "NOT_RESOLVED"
        reason.append(f"щель в партиции (A_sig={A_sig}, B_sig={B_sig}, lrA={fA}, lrB={fB}) — "
                      f"см. пре-рег §6; вердикт НЕ выносится, факты в артефакте")
    logline(f"VERDICT: {verdict} — {'; '.join(reason)}")

    # ============================ артефакты ====================================
    tstage("artifacts")
    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            v = float(o)
            if not math.isfinite(v):
                raise ValueError(f"non-finite в артефакте: {v}")
            return v
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return _clean(o.tolist())
        return o

    claim = {
        "cell": "T0.8 v_tangent period-p", "revision": REVISION,
        "prereg": "docs/AT0_8_prereg.md (r2)", "smoke": SMOKE,
        "verdict": verdict, "verdict_reason": reason,
        "question": "плато v_tangent|L23 k>=9: узкие period-p линии или широкая структура (T0.1 P4)",
        "arms": {"A": armA_st, "B": armB_st},
        "gates": gates,
        "anchor_T01": ANCHOR,
        "conventions": {
            "seed": "dir-matched: 2026 + doc_idx*1009 + s (sorted(81), конвенция T0.6/T0.7); "
                    "pair-block: (s+1)*1009 + i, i — индекс в sorted(53 nondegen) (T0.1 pool5 verbatim); "
                    "bootstrap: seed 117, B=1000 (T0.1)",
            "per_doc_unit": "первичный уровень per-doc (T0.1 G10); мультипликативность не заявляется",
            "nulls": "dir-matched — первичный (paper §6 п.23, content-matched; operator-null неприменим — оператора нет); "
                     "pair-block — вторичный (механический, T0.1 P4 verbatim, arm B)",
        },
        "per_doc": per_doc,
        "surr_summary": {n: {"n_p_det": s["n_p_det"], "p_det_vals": s["p_det_vals"],
                             "p_S": s["p_S"],
                             "p_Rk": s["p_Rk"],
                             "Rk_null_p99": s["Rk_null_p99"]}
                         for n, s in surr.items()},
        "wall_sec": round(time.time() - T0, 1),
    }
    claim = _clean(claim)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(claim, f, ensure_ascii=False, indent=1)
    # store: полные распределения суррогатов
    store_art = {"per_doc": per_doc,
                 "surr": {n: {"S_null": s["S_null"],
                             "line_ratio_null": s["line_ratio_null"],
                             "R_acf_kstar_null": s["R_acf_kstar_null"]}
                         for n, s in surr.items()}}
    with open(OUT_STORE, "w") as f:
        json.dump(_clean(store_art), f, ensure_ascii=False)
    man = {"artifact": sha256_file(OUT), "store": sha256_file(OUT_STORE),
           "script": sha256_file(os.path.abspath(__file__)),
           "t01_store": sha256_file(STORE_T01), "t03": sha256_file(T03),
           "field_sha": sha256_file(os.path.join(ROOT, "prism/core/field.py"))}
    man["self"] = sha256_file(LOG) if os.path.exists(LOG) else None
    with open(OUT_MAN, "w") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    with open(LOG, "w") as f:
        f.write("\n".join(_log_lines) + "\n")
    # пересчёт self-sha лога после записи
    man["self"] = sha256_file(LOG)
    with open(OUT_MAN, "w") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    logline(f"artifacts: {OUT} sha16 {man['artifact'][:16]}")

    if tr is not None:
        tr_done[0] = True
        tr.log({"verdict": verdict, "wall_sec": claim["wall_sec"],
                "finished_at": datetime.now().isoformat(), "status": "ok"},
               step=round(time.time() - T0, 1))
        tr.finish()
    logline(f"[OK] AT0_8_vtanp {REVISION} {claim['wall_sec']}s — VERDICT {verdict}")

if __name__ == "__main__":
    main()
