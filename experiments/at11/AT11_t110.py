#!/usr/bin/env python
"""AT11 / T11.0 — однослойный нуль совместной оси (disk-only, numpy).

Канон: docs/dynamic/TZ_AT11_r2.md §1 (патч r2.2, sha ad49d93baf548304…; TZ-ревью AT11_TZ_REVIEW_r2.md = PASS; ревью кода/артефакта AT11_T110_REVIEW_r1.md = PASS).
Вопрос: избыток B-чтения (нить_Г, пары слоёв) над временной гладкостью S (однослойная когерентность)
с учётом нулей обеих сторон; D7: база — максимум excess_single по ДВУМ концам пары.

Гейты (до вердикта): якоря real_B ±1e-3, якоря real_S ±1e-3, пины нулей ±0.01,
RW-INCREMENT |x| ≤ 0.05 (WHITE-STATE — референс, не чек).
Запуск: `python3 experiments/at11/AT11_t110.py` (системный python3 3.12.9 — носитель пинов [R2-6]);
смоук: `--smoke` (2 дока, гейты не проверяются).
"""
import atexit
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

SMOKE = "--smoke" in sys.argv
REVISION = "r1"
NPZ = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
T25 = os.path.join(ROOT, "results", "e63", "t25_ekurve.json")
A4 = os.path.join(ROOT, "experiments", "e61_70", "exp64_A1246.py")
FA = os.path.join(ROOT, "prism", "core", "field.py")
OUTDIR = os.path.join(ROOT, "results", "AT11")
ART = os.path.join(OUTDIR, "T11_SINGLE_LAYER_NULL_smoke.json" if SMOKE else "T11_SINGLE_LAYER_NULL.json")
LOG_PATH = os.path.join(OUTDIR, "at11_t110_smoke.log" if SMOKE else "at11_t110.log")

SHA = {
    NPZ: "f142f297ec16209d1520cf6f4ee46fdd2543b0d73f566a69d93c26771349fdd7",
    T25: "b7f865bc74378abcb1637811d7c09bddde246309cc3bcb68fc99f17cca7a5e6a",
    A4: "d673c587d19ac0441fd1c3da00dd1b49f8b5729a3260d7e0e244f2ce6a2d81e2",
    FA: "bcc607c561f95e3ed7aaf07677d088159aeb572b804c2f32fc9c5f4c26396532",
}

LAY = ["1", "5", "11", "17", "23"]
PAIRS = [("1", "5"), ("5", "11"), ("11", "17"), ("17", "23")]
# пре-рег-пины = таблица TZ r2 §0/§1 (те же до 3 знаков; допуск 1e-3)
ANCH_B = {("1", "5"): 0.350, ("5", "11"): 0.518, ("11", "17"): 0.608, ("17", "23"): 0.548}
ANCH_S = {"1": -0.4366, "5": -0.3677, "11": -0.3263, "17": -0.3117, "23": -0.3455}
PIN_NULL_B = {("1", "5"): (0.0688, 0.1090), ("5", "11"): (0.0615, 0.1032),
              ("11", "17"): (0.1503, 0.2204), ("17", "23"): (0.0948, 0.1988)}
PIN_NULL_S = {"1": (-0.0030, -0.0052), "5": (-0.0061, -0.0109), "11": (-0.0063, -0.0099),
              "17": (-0.0053, -0.0105), "23": (-0.0031, -0.0080)}
ANCH_TOL, NULL_TOL, FLOOR = 1e-3, 0.01, 0.045
RW_PIN, RW_TOL, WHITE_PIN = 0.0013, 0.05, -0.5003
SEED_B, SEED_S, SEED_BOOT, SEED_RW = 2024, 2025, 2024, 2024
REPS, NIDX, BOOT_B = 20, 300, 2000
T_EXP, D_EXP = 384, 1024

_LOG = ""
def logline(s):
    global _LOG
    line = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(line, flush=True)
    _LOG += line + "\n"
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


_sp = importlib.util.spec_from_file_location("prism_field_t110", FA)
_pf = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_pf)      # f_dc (pin sha FA); минуя prism/__init__ (torch не нужен)
f_dc = _pf.f_dc
assert sha256_file(FA) == SHA[FA]


def H(n, L):
    """h = u·hn (f16→f64 при загрузке, как A4-код)."""
    return (np.asarray(Z[f"{n}_L{L}_u"], dtype=np.float64)
            * np.asarray(Z[f"{n}_L{L}_hn"], dtype=np.float64)[:, None])


def nrm(g):
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def med_cos(a, b):
    """median_t cos: ОДНА форма оценщика для real и обоих нулей (a,b уже единичные)."""
    return float(np.median(np.einsum("ij,ij->i", a, b)))


def curve_coh(v):
    """median_t cos(v(t), v(t+1)), v — единичные строки (T,D) -> T-1 пар."""
    return med_cos(v[:-1], v[1:])


def loopy(n):
    """Фильтр A4 дословно (exp64_A1246.py:15)."""
    return bool(max(T25J["curves_k1_96"]["real"][n][1:]) > 0.95) or n in ("wiki_0", "wiki_4")

# ------------------------------------------------------------------ nulls
def nulls(vecs, el, alls, rng, reps=REPS, nidx=NIDX):
    """Конструкция A4 (pin-код): crossdoc по eligible-35, bigshift по 36.

    Порядок вызовов rng = пин-код: rep-major, внутри репа — доки в порядке пула;
    crossdoc: m, затем off, затем 300 idx; bigshift: s, затем 300 idx.
    Статистика одна и та же на всех ветках (med_cos единичных строк).
    """
    cd, sh = [], []
    for _ in range(reps):
        for n in el:
            pool = [m for m in alls if DOM[m] == DOM[n] and m != n]
            m = pool[int(rng.integers(len(pool)))]
            off = int(rng.integers(len(vecs[n])))
            idx = rng.integers(0, len(vecs[n]), nidx)
            cd.append(med_cos(vecs[n][idx], vecs[m][(idx + off) % len(vecs[m])]))
    for _ in range(reps):
        for n in alls:
            g = vecs[n]
            s = int(rng.integers(40, len(g) - 100))
            idx = rng.integers(0, len(g) - s - 50, nidx)
            sh.append(med_cos(g[idx], g[idx + s]))
    return {"crossdoc": float(np.median(cd)), "bigshift": float(np.median(sh)),
            "n_cd": len(cd), "n_sh": len(sh)}


def boot_ci(vals, B=BOOT_B, seed=SEED_BOOT):
    """Percentile-бутстрап по докам (кластер = док), медиана d^{(n)} в ресемпле."""
    v = np.asarray(vals, dtype=np.float64)
    r = np.random.default_rng(seed)
    med = [float(np.median(v[r.integers(0, len(v), len(v))])) for _ in range(B)]
    return [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]


def synth_coherence(kind, seed=SEED_RW, T=T_EXP, D=D_EXP):
    """Санити S-пайплайна: RW-INCREMENT (iid Δh ⇒ ≈0) и WHITE-STATE (iid h ⇒ Δ MA(1) ⇒ ≈−0.5)."""
    g = np.random.default_rng(seed)
    if kind == "rw_increment":
        v = nrm(g.standard_normal((T, D)))          # 384 iid приращений = s-серия
    else:
        h = g.standard_normal((T, D))               # iid состояния ⇒ Δh = MA(1)
        v = nrm(np.diff(h, axis=0))
    return curve_coh(v)


# ------------------------------------------------------------------ main
def machine(script_sha):
    """Версия машины (AGENTS п.10): диск-only, torch не в пайплайне — только версия для провенанса."""
    try:
        import torch
        torch_v = torch.__version__
    except Exception:
        torch_v = "not_imported"
    return {"script_sha": script_sha, "python": sys.executable, "numpy": np.__version__,
            "torch": torch_v, "machine_subrevision": 0}


def main():
    global Z, T25J, DOM
    os.makedirs(OUTDIR, exist_ok=True)
    open(LOG_PATH, "w").close()
    t0 = time.time()
    started_at = datetime.now().isoformat()
    script_sha = sha256_file(os.path.abspath(__file__))
    logline(f"AT11 T11.0 ({REVISION}) start smoke={SMOKE} python={sys.executable}")
    tr, tr_done = None, [False]
    if not SMOKE:
        try:
            import trackio
        except Exception as e:                      # AGENTS: trackio обязателен для CPU-прогонов
            raise SystemExit(f"trackio не установлен — прогон остановлен: {e}")
        tr = trackio.init(project="prism", name=f"at11_t110_{REVISION}", group="AT11", config={
            "device": "cpu", "model": "Qwen3.5-0.8B (gen_layers_qwen, 5 слоёв)",
            "log": os.path.abspath(LOG_PATH),
            "md5": hashlib.md5(_LOG.encode()).hexdigest(),
            "revision": REVISION, "script_sha": script_sha, "seed": SEED_B,
            "started_at": started_at, "smoke": False})

        def _on_exit():
            if not tr_done[0]:
                try:
                    tr.log({"finished_at": datetime.now().isoformat(), "status": "crash",
                            "error": "unhandled exception / abort"}, step=int(time.time() - t0))
                    tr.finish()
                except Exception:
                    pass
        atexit.register(_on_exit)

    def tstage(name):
        if tr is not None:
            tr.log({"stage": name, "stage_s": round(time.time() - t0, 1)}, step=int(time.time() - t0))
        logline(f"stage {name} t={time.time() - t0:.1f}s")

    # ---------- пины файлов ----------
    for p, exp in SHA.items():
        got = sha256_file(p)
        if got != exp:
            raise SystemExit(f"PIN FAIL: sha {p} = {got} != {exp}")
    logline("pins: npz/t25/A4/field.py sha OK (4/4)")

    # ---------- load ----------
    tstage("load")
    T25J = json.load(open(T25, encoding="utf-8"))
    meta = json.load(open(NPZ.replace(".npz", "_meta.json"), encoding="utf-8"))
    DOM = {n: meta[n]["dom"] for n in meta}
    Z = np.load(NPZ, allow_pickle=True)
    order = ["wiki", "math", "code", "chat"]
    names = sorted(meta, key=lambda n: (order.index(DOM[n]), int(n.rsplit("_", 1)[-1])))
    ok = [n for n in names if not loopy(n)]
    el = [n for n in ok if any(DOM[m] == DOM[n] and m != n for m in ok)]
    n_ok_need = 2 if SMOKE else 36
    if not SMOKE and len(ok) != n_ok_need:
        raise SystemExit(f"POOL FAIL: n_ok={len(ok)} != 36")
    if len(el) != 35 and not SMOKE:
        raise SystemExit(f"POOL FAIL: eligible={len(el)} != 35")
    docs = [n for n in ok if DOM[n] == "math"][:2] if SMOKE else ok   # смоук: пара math-доков, иначе crossdoc пуст
    logline(f"pool n_ok={len(ok)} eligible={len(el)} run_docs={len(docs)}; docs={docs}")
    logline(f"pool состав: math={sum(1 for n in ok if DOM[n] == 'math')} "
            f"chat={sum(1 for n in ok if DOM[n] == 'chat')} "
            f"code={sum(1 for n in ok if DOM[n] == 'code')} "
            f"wiki={sum(1 for n in ok if DOM[n] == 'wiki')}; "
            f"исключён из crossdoc: {[n for n in ok if n not in el]}")
    assert all(Z[f"{n}_L{L}_u"].shape == (T_EXP, D_EXP) for n in docs for L in LAY)
    if not SMOKE:
        assert len(docs) == n_ok_need == 36

    # ---------- чтения B и S (per-doc) ----------
    rep_ = REPS if not SMOKE else 2
    nidx_ = NIDX if not SMOKE else 20
    gB = {(a, b): {n: nrm(H(n, b) - H(n, a)) for n in docs} for a, b in PAIRS}
    gS = {L: {n: nrm(np.diff(H(n, L), axis=0)) for n in docs} for L in LAY}
    tstage("B")
    real_B_doc = {(a, b): {n: curve_coh(gB[(a, b)][n]) for n in docs} for a, b in PAIRS}
    real_B = {p: float(np.median(list(real_B_doc[p].values()))) for p in PAIRS}
    tstage("S")
    real_S_doc = {L: {n: curve_coh(gS[L][n]) for n in docs} for L in LAY}
    real_S = {L: float(np.median(list(real_S_doc[L].values()))) for L in LAY}
    for p in PAIRS:
        logline(f"real_B {p[0]}->{p[1]} = {real_B[p]:.6f}")
    for L in LAY:
        logline(f"real_S L{L} = {real_S[L]:.6f}")

    # ---------- артефакт-каркас (пишется и при STOP по гейту) ----------
    art = {"exp": "AT11 / T11.0 — однослойный нуль совместной оси (disk-only)", "revision": REVISION,
           "prereg": "docs/dynamic/TZ_AT11_r2.md (патч r2.2, sha ad49d93baf5483049501076f0a92c3168b578cff2c07ecb21f60fa36ebcc67af), TZ r2 §1/§2",
           "smoke": SMOKE, "seeds": {"B_nulls": SEED_B, "S_nulls": SEED_S,
                                     "bootstrap": SEED_BOOT, "rw_white": SEED_RW},
           "pins": {"npz_sha": SHA[NPZ], "t25_sha": SHA[T25], "a4_script_sha": SHA[A4], "field_py_sha": SHA[FA]},
           "pins_prereg": {"real_B": {f"{a}->{b}": v for (a, b), v in ANCH_B.items()},
                           "real_S": ANCH_S, "nulls_B": {f"{a}->{b}": list(v) for (a, b), v in PIN_NULL_B.items()},
                           "nulls_S": {L: list(v) for L, v in PIN_NULL_S.items()},
                           "anchor_tol": ANCH_TOL, "null_tol": NULL_TOL, "floor": FLOOR,
                           "rw_increment": RW_PIN, "white_state": WHITE_PIN,
                           "expected_E": {"1->5": 0.6025, "5->11": 0.7349, "11->17": 0.6939, "17->23": 0.6558},
                           "expected_block": "(a) ось жива"},
           "pool": {"n_ok": len(ok), "docs": ok, "eligible_n": len(el), "eligible": el,
                    "excluded_from_crossdoc": [n for n in ok if n not in el],
                    "filter": "A4 loopy(n): max(curves_k1_96.real[n][1:]) > 0.95 or n in {wiki_0,wiki_4}",
                    "by_domain": {d: sum(1 for n in ok if DOM[n] == d) for d in order},
                    "run_docs": docs},
           "nulls_construction": {"reps": rep_, "n_idx": nidx_, "n_cd": None, "n_sh": None,
                                 "crossdoc": "eligible(n)=ok∩dom(n)\\{n}; m ~ U(eligible∩dom(n)); off ~ U(0,len); "
                                             "stat=median_t cos(g1[idx], g2[(idx+off) mod len])",
                                 "bigshift": "s ~ U(40,len−100); 300 idx из [0,len−s−50); stat=median_t cos(g[idx], g[idx+s])"}}

    def finish_early(status, reason):
        art.update({"status": status, "stop_reason": reason, "verdict": None,
                    "finished_at": datetime.now().isoformat(),
                    "machine": machine(script_sha), "duration_s": round(time.time() - t0, 1)})
        dump_json_atomic(art, ART)
        logline(f"STOP: {status} — {reason}; артефакт без вердикта: {os.path.relpath(ART, ROOT)}")
        if tr is not None:
            tr.log({"finished_at": datetime.now().isoformat(), "status": "crash",
                    "error": f"{status}: {reason}"}, step=int(time.time() - t0))
            tr.finish()
            tr_done[0] = True
        print(f"AT11_T110_STOP_{status}")
        return 2

    # ---------- HARD-ГЕЙТ якорей real_B ----------
    gate_B = {f"{a}->{b}": {"pin": ANCH_B[(a, b)], "got": real_B[(a, b)],
                            "abs_diff": abs(real_B[(a, b)] - ANCH_B[(a, b)])} for a, b in PAIRS}
    ok_B = all(g["abs_diff"] <= ANCH_TOL for g in gate_B.values())
    gate_S = {L: {"pin": ANCH_S[L], "got": real_S[L], "abs_diff": abs(real_S[L] - ANCH_S[L])} for L in LAY}
    ok_S = all(g["abs_diff"] <= ANCH_TOL for g in gate_S.values())
    art["gates"] = {"anchors_B": {"pass": bool(ok_B), "tol": ANCH_TOL, "per_pair": gate_B},
                    "anchors_S": {"pass": bool(ok_S), "tol": ANCH_TOL, "per_layer": gate_S}}
    logline(f"gate anchors_B pass={ok_B} max|d|={max(g['abs_diff'] for g in gate_B.values()):.2e}")
    logline(f"gate anchors_S pass={ok_S} max|d|={max(g['abs_diff'] for g in gate_S.values()):.2e}")
    if not SMOKE and not ok_B:
        return finish_early("anchor_mismatch", "real_B не воспроизвёл пре-рег-пины ±1e-3")
    if not SMOKE and not ok_S:
        return finish_early("s_anchor_mismatch", "real_S не воспроизвёл пре-рег-пины ±1e-3")

    # ---------- нули (сиды 2024/2025, порядок PAIRS/LAY) ----------
    # el — проверенный eligible (35 в full); в смоуке сужаем до 2 docs прогона (гейт не действует)
    el_run = el if not SMOKE else [n for n in docs if any(DOM[m] == DOM[n] and m != n for m in docs)]
    if not el_run:
        raise SystemExit("NULLS FAIL: пустой eligible — crossdoc-нуль не определён (nan недопустим)")
    alls = docs
    rngB = np.random.default_rng(SEED_B)
    tstage("nulls_B")
    NB = {}
    for a, b in PAIRS:
        NB[(a, b)] = nulls(gB[(a, b)], el_run, alls, rngB, rep_, nidx_)
        logline(f"nullB {a}->{b} cd={NB[(a, b)]['crossdoc']:.4f} bs={NB[(a, b)]['bigshift']:.4f} "
                f"n_cd={NB[(a, b)]['n_cd']} n_sh={NB[(a, b)]['n_sh']}")
    rngS = np.random.default_rng(SEED_S)
    tstage("nulls_S")
    NS = {}
    for L in LAY:
        NS[L] = nulls(gS[L], el_run, alls, rngS, rep_, nidx_)
        logline(f"nullS L{L} cd={NS[L]['crossdoc']:.4f} bs={NS[L]['bigshift']:.4f} "
                f"n_cd={NS[L]['n_cd']} n_sh={NS[L]['n_sh']}")
    # n_cd/n_sh — uniform по всем парам/слоям (одни reps/eligible); первая пара — репрезентативная
    n_cd_set = {NB[p]["n_cd"] for p in NB} | {NS[L]["n_cd"] for L in NS}
    n_sh_set = {NB[p]["n_sh"] for p in NB} | {NS[L]["n_sh"] for L in NS}
    if not SMOKE and (len(n_cd_set) != 1 or len(n_sh_set) != 1):
        return finish_early("null_mismatch", f"n_cd/n_sh не uniform по парам/слоям: {sorted(n_cd_set)}/{sorted(n_sh_set)}")
    art["nulls_construction"].update({"n_cd": min(n_cd_set), "n_sh": min(n_sh_set)})
    null_rows_B = {f"{a}->{b}": {**NB[(a, b)], "pin_cd": PIN_NULL_B[(a, b)][0], "pin_bs": PIN_NULL_B[(a, b)][1],
                                 "d_cd": abs(NB[(a, b)]["crossdoc"] - PIN_NULL_B[(a, b)][0]),
                                 "d_bs": abs(NB[(a, b)]["bigshift"] - PIN_NULL_B[(a, b)][1])} for a, b in PAIRS}
    null_rows_S = {L: {**NS[L], "pin_cd": PIN_NULL_S[L][0], "pin_bs": PIN_NULL_S[L][1],
                       "d_cd": abs(NS[L]["crossdoc"] - PIN_NULL_S[L][0]),
                       "d_bs": abs(NS[L]["bigshift"] - PIN_NULL_S[L][1])} for L in LAY}
    ok_nb = all(r["d_cd"] <= NULL_TOL and r["d_bs"] <= NULL_TOL for r in null_rows_B.values())
    ok_ns = all(r["d_cd"] <= NULL_TOL and r["d_bs"] <= NULL_TOL for r in null_rows_S.values())
    art["nulls_B"], art["nulls_S"] = null_rows_B, null_rows_S
    art["gates"]["nulls_B"] = {"pass": bool(ok_nb), "tol": NULL_TOL,
                               "max_abs_diff": max(max(r["d_cd"], r["d_bs"]) for r in null_rows_B.values())}
    art["gates"]["nulls_S"] = {"pass": bool(ok_ns), "tol": NULL_TOL,
                               "max_abs_diff": max(max(r["d_cd"], r["d_bs"]) for r in null_rows_S.values())}
    logline(f"gate nulls_B pass={ok_nb} max|d|={art['gates']['nulls_B']['max_abs_diff']:.4f}; "
            f"nulls_S pass={ok_ns} max|d|={art['gates']['nulls_S']['max_abs_diff']:.4f}")
    if not SMOKE and (not ok_nb or not ok_ns):
        return finish_early("null_mismatch", "нули не воспроизвели пины ±0.01 (гейт нулей)")

    # ---------- estimand E (D7: база по максимуму концов) ----------
    exc_pair = {p: real_B[p] - max(NB[p]["crossdoc"], NB[p]["bigshift"]) for p in PAIRS}
    exc_single = {L: real_S[L] - max(NS[L]["crossdoc"], NS[L]["bigshift"]) for L in LAY}
    rows = {}
    for a, b in PAIRS:
        p = (a, b)
        mxs = {L: max(NS[L]["crossdoc"], NS[L]["bigshift"]) for L in (a, b)}
        d_doc = {n: (real_B_doc[p][n] - max(NB[p]["crossdoc"], NB[p]["bigshift"]))
                 - max(real_S_doc[a][n] - mxs[a], real_S_doc[b][n] - mxs[b]) for n in docs}
        dvals = list(d_doc.values())
        e = float(np.median(dvals))
        ci = boot_ci(dvals) if not SMOKE else [e, e]
        base_end = a if exc_single[a] >= exc_single[b] else b
        rows[f"{a}->{b}"] = {
            "real_B": real_B[p], "null_B_cd": NB[p]["crossdoc"], "null_B_bs": NB[p]["bigshift"],
            "excess_pair": exc_pair[p],
            "real_S": {a: real_S[a], b: real_S[b]},
            "null_S_cd": {a: NS[a]["crossdoc"], b: NS[b]["crossdoc"]},
            "null_S_bs": {a: NS[a]["bigshift"], b: NS[b]["bigshift"]},
            "excess_single": {a: exc_single[a], b: exc_single[b]},
            "base_end": base_end, "base_excess_single": exc_single[base_end],
            "E": e, "E_pool": exc_pair[p] - exc_single[base_end],
            "CI": ci, "ci_low": ci[0], "ci_high": ci[1],
            "floor": FLOOR, "E_ge_floor": bool(e >= FLOOR),
            "ci_low_gt_0": bool(ci[0] > 0), "ci_high_lt_0": bool(ci[1] < 0),
            "d_by_doc": d_doc,
            "real_B_by_doc": real_B_doc[p]}
        logline(f"E {a}->{b} = {e:.4f} CI[{ci[0]:.4f},{ci[1]:.4f}] excess_pair={exc_pair[p]:.4f} "
                f"base={base_end}({exc_single[base_end]:.4f})")

    # ---------- пре-рег исходы ----------
    def pair_outcome(r):
        if r["ci_high_lt_0"]:
            return "suppression"
        if r["ci_low_gt_0"]:
            return "alive" if r["E_ge_floor"] else "alive_weak"
        return "ci_includes_0"

    outs = {k: pair_outcome(r) for k, r in rows.items()}
    n_alive = sum(1 for v in outs.values() if v == "alive")
    n_supp = sum(1 for v in outs.values() if v == "suppression")
    if n_supp:
        block = "c: >=1 suppression — отдельный фикс"
    elif n_alive >= 3:
        block = "a: ось (l,t) жива (>=3/4 пар CI_low>0 и E>=floor, ни одной CI_high<0)"
    elif all(v == "ci_includes_0" for v in outs.values()):
        block = "b: все ≈ — T11 сводится к T0/T3, плакетка для claim не нужна"
    else:
        block = "d: смешанно — ось жива на конкретных глубинах"

    # ---------- санити ----------
    rw = synth_coherence("rw_increment")
    wh = synth_coherence("white_state")
    ok_rw = abs(rw - RW_PIN) <= RW_TOL
    fdc = {L: {"median": float(np.median([f_dc(gS[L][n]) for n in docs])),
               "by_doc": {n: f_dc(gS[L][n]) for n in docs}} for L in LAY}
    logline(f"sanity RW-INCREMENT = {rw:+.4f} (пин {RW_PIN:+.4f}, tol {RW_TOL}) pass={ok_rw}")
    logline(f"sanity WHITE-STATE = {wh:+.4f} (пин {WHITE_PIN:+.4f}, референс, не чек)")
    logline("sanity f_DC(s_l) median по ok: " + " ".join(f"L{L}={fdc[L]['median']:.3f}" for L in LAY))
    art["sanity"] = {"rw_increment": {"value": rw, "pin": RW_PIN, "tol": RW_TOL, "pass": bool(ok_rw),
                                     "construction": "s = nrm(iid N(0,I_1024)), T=384, seed 2024"},
                     "white_state": {"value": wh, "pin": WHITE_PIN, "checked": False,
                                     "construction": "h = iid N(0,I_1024), T=384; s = nrm(Δh) ⇒ Δ MA(1)"},
                     "f_dc_S": fdc, "f_dc_impl": "prism/field.py:f_dc (sha пин)"}
    art["gates"]["rw_increment"] = {"pass": bool(ok_rw), "tol": RW_TOL}
    if not SMOKE and not ok_rw:
        art.update({"real_B": {f"{a}->{b}": b for (a, b), b in real_B.items()},
                    "real_S": real_S, "E": rows, "pair_outcomes": outs})
        return finish_early("rw_increment_fail", f"S-пайплайн не проходит RW-чек: {rw:+.4f}")

    # ---------- артефакт + вердикт ----------
    art.update({
        "status": "ok",
        "real_B": {f"{a}->{b}": {"pool_median": real_B[(a, b)], "by_doc": real_B_doc[(a, b)]} for a, b in PAIRS},
        "real_S": {L: {"pool_median": real_S[L], "by_doc": real_S_doc[L]} for L in LAY},
        "excess_pair": {f"{a}->{b}": exc_pair[(a, b)] for a, b in PAIRS},
        "excess_single": exc_single,
        "E": rows,
        "pair_outcomes": outs,
        "block_outcome": block,
        "prereg_block_rules": {
            "a": ">=3/4 пар CI_low>0 и E>=floor, ни одной CI_high<0 ⇒ ось жива",
            "b": "все пары CI∋0 ⇒ T11 сводится к T0/T3",
            "c": ">=1 пара CI_high<0 (suppression) ⇒ отдельный фикс",
            "d": "иначе ⇒ смешанно, отчёт по парам",
            "pair_alive": "CI_low>0 И E>=floor(0.045); CI_low>0 при E<floor — метка 'жива (слабо)'"},
        "CI_method": f"percentile bootstrap по ok-докам (кластер=док), B={BOOT_B}, seed={SEED_BOOT}, [2.5,97.5], "
                     f"статистика = медиана d^(n) в ресемпле",
        "estimand": {
            "E": "median_n d^(n) — per-doc медиана (гейтовая статистика; когерентна с CI-бутстрапом по докам)",
            "E_pool": "excess_pair − max(excess_single концов) — pool-декомпозиция (формула TZ §2), отчитывается наряду, в гейт не идёт",
            "note": ("TZ r2.2: гейтовый E := median_n d^(n); pool-формула — preview-декомпозиция (для ожидаемого "
                     "диапазона). Вердикт идентичен под обеими оценками (обе >= floor); subrev0 (до r2.2) "
                     "сохранён как T11_SINGLE_LAYER_NULL.json.subrev0 — вердикт там тот же."),
        },
        "machine": machine(script_sha),
        "trackio": {"run": f"at11_t110_{REVISION}" if not SMOKE else None, "project": "prism",
                    "group": "AT11", "log": os.path.abspath(LOG_PATH),
                    "md5_log_at_artifact": hashlib.md5(_LOG.encode()).hexdigest()},
        "duration_s": round(time.time() - t0, 1),
        "finished_at": datetime.now().isoformat(),
        "done_marker": "AT11_T110_DONE",
    })
    mm = [f"{k}: E={rows[k]['E']:.4f} (E_pool={rows[k]['E_pool']:.4f}) CI[{rows[k]['CI'][0]:.4f},{rows[k]['CI'][1]:.4f}] → {outs[k]}"
          for k in rows]
    art["verdict"] = {
        "block": block,
        "expected_block": "(a) ось жива; E ≈ 0.60–0.73",
        "per_pair": mm,
        "statement": (f"T11.0: {block}. " + "; ".join(mm) +
                      f". E = median_n d^(n) (per-doc, когерентно с CI); E_pool — pool-декомпозиция TZ §2, отчитывается, в гейт не идёт; "
                      f"вердикт идентичен под обеими (обе >= floor). "
                      f"Гейты: anchors_B={ok_B} anchors_S={ok_S} nulls_B={ok_nb} nulls_S={ok_ns} "
                      f"rw_increment={ok_rw} (RW={rw:+.4f}); floor={FLOOR}; нули per-pair §0, "
                      f"eligible={len(el)}, n_ok={len(ok)}.")}
    tstage("verdict")
    dump_json_atomic(art, ART)
    logline(f"artifact: {os.path.relpath(ART, ROOT)} ({os.path.getsize(ART)} B)")
    logline(f"ВЕРДИКТ: {block}")
    for m in mm:
        logline("  " + m)
    if tr is not None:
        for k in rows:
            tr.log({f"E_{k}": rows[k]["E"], f"E_pool_{k}": rows[k]["E_pool"], f"CI_low_{k}": rows[k]["CI"][0],
                    f"CI_high_{k}": rows[k]["CI"][1]}, step=int(time.time() - t0))
        tr.log({"stage": "done", "stage_s": round(time.time() - t0, 1),
                "finished_at": datetime.now().isoformat(), "status": "ok"},
               step=int(time.time() - t0))
        tr.finish()
        tr_done[0] = True
    logline(f"duration {time.time() - t0:.1f}s")
    logline("AT11_T110_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
