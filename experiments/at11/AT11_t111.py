#!/usr/bin/env python3
"""AT11 / T11.1 — разведение определений: A (raw-Δh) / A-F (ΔF) / A-perp (ΔF⊥EΔx) / B (нить_Г).

Канон: docs/dynamic/TZ_AT11_r2.md §2 + патч r2.3 (sha bc3cfbf38d4aa97d…); exec-спека PROMPT_AT11_T111_EXEC.md.
Корпус A-колонок: 16 math (NPZ_EXT: слои {1,4,5,10,11,16,17,22,23} — соседние 4/10/16/22 нужны для ΔF);
B: ok-пул 36 (NPZ). Δh_0 := EΔx (эмбеддинг-инкремент, слоя 0 в npz нет).
Гейты ДО вердикта: ext-npz (meta ok_all + маркер), D4 ±1e-3, якоря real_B ±1e-3,
дрейф B-нулей ≤1e-6 vs T11.0 + пины нулей ±0.01.
Запуск: `python3 experiments/at11/AT11_t111.py` (системный python3 — носитель пинов);
смоук: `--smoke` (2 math-дока, гейты не проверяются).
"""
import atexit
import hashlib
import importlib.util
import json
import os
import subprocess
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
NPZ_EXT = "/data/prism_kernels/exp62/gen_layers_qwen_ext.npz"
NPZ_EXT_META = "/data/prism_kernels/exp62/gen_layers_qwen_ext_meta.json"
EXT_MARK_LOG = "/tmp/at11_t111_npz_ext.log"
EXT_MARK = "AT11_T111_NPZ_EXT_DONE"
EMBED = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMB_KEY = "model.language_model.embed_tokens.weight"
T25 = os.path.join(ROOT, "results", "e63", "t25_ekurve.json")
A4 = os.path.join(ROOT, "experiments", "e61_70", "exp64_A1246.py")
FA = os.path.join(ROOT, "prism", "core", "field.py")
D4S = os.path.join(ROOT, "experiments", "at11", "d4_synth_ref.py")
TZ = os.path.join(ROOT, "docs", "dynamic", "TZ_AT11_r2.md")
ART10 = os.path.join(ROOT, "results", "AT11", "T11_SINGLE_LAYER_NULL.json")
OUTDIR = os.path.join(ROOT, "results", "AT11")
ART = os.path.join(OUTDIR, "T11_THREAD_SPLIT_smoke.json" if SMOKE else "T11_THREAD_SPLIT.json")
LOG_PATH = os.path.join(OUTDIR, "at11_t111_smoke.log" if SMOKE else "at11_t111.log")

SHA = {
    TZ: "bc3cfbf38d4aa97ddbaf73e463219e87c1ce20223aec40da9b793b188dc0dfb2",
    NPZ: "f142f297ec16209d1520cf6f4ee46fdd2543b0d73f566a69d93c26771349fdd7",
    NPZ_EXT: "783f3247f76de5428e5968a00918db9e2aa386419f77d76ce581a843c8e558a4",
    T25: "b7f865bc74378abcb1637811d7c09bddde246309cc3bcb68fc99f17cca7a5e6a",
    A4: "d673c587d19ac0441fd1c3da00dd1b49f8b5729a3260d7e0e244f2ce6a2d81e2",
    FA: "bcc607c561f95e3ed7aaf07677d088159aeb572b804c2f32fc9c5f4c26396532",
    D4S: "cb1ced6ff37dc39f3167603dab770a464326e07fa7fdf8511b2460b27b71641e",
    ART10: "69004e10413d3ec33eac1cf164e1582a7d51f9ca804c6062bc3be19bdad5dbf8",
}

LAY = ["1", "5", "11", "17", "23"]          # общие слои orig/ext
LAY_EXT = ["1", "4", "5", "10", "11", "16", "17", "22", "23"]
PAIRS = [("1", "5"), ("5", "11"), ("11", "17"), ("17", "23")]
READINGS = ["A", "A-F", "A-perp"]
MATH16 = [f"math_{i}" for i in range(16)]
ANCH_B = {("1", "5"): 0.350, ("5", "11"): 0.518, ("11", "17"): 0.608, ("17", "23"): 0.548}
PIN_NULL_B = {("1", "5"): (0.0688, 0.1090), ("5", "11"): (0.0615, 0.1032),
              ("11", "17"): (0.1503, 0.2204), ("17", "23"): (0.0948, 0.1988)}
D4_PINS = {"1->5": 0.4456, "5->11": 0.6723, "11->17": 0.8044, "17->23": 0.8599}
ANCH_TOL, NULL_TOL, DRIFT_TOL, D4_TOL, FLOOR = 1e-3, 0.01, 1e-6, 1e-3, 0.045
SEED_ACD, SEED_ABS, SEED_BB, SEED_BOOT = 2024, 2025, 2024, 2024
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


_sp = importlib.util.spec_from_file_location("prism_field_t111", FA)
_pf = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_pf)      # f_dc; минуя prism/__init__ (importlib, не from prism.field — тянет matplotlib)
f_dc = _pf.f_dc


def H(z, n, L):
    """h = u·hn (f16→f64), как A4-код/T11.0."""
    return (np.asarray(z[f"{n}_L{L}_u"], dtype=np.float64)
            * np.asarray(z[f"{n}_L{L}_hn"], dtype=np.float64)[:, None])


def nrm(g):
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def med_cos(a, b):
    """median_t cos — ОДНА форма оценщика для real и обоих нулей (a,b уже единичные)."""
    return float(np.median(np.einsum("ij,ij->i", a, b)))


def curve_coh(v):
    """median_t cos(v(t), v(t+1)), v — единичные строки (T,D) -> T-1 пар."""
    return med_cos(v[:-1], v[1:])


def loopy(n):
    """Фильтр A4 дословно (exp64_A1246.py:15)."""
    return bool(max(T25J["curves_k1_96"]["real"][n][1:]) > 0.95) or n in ("wiki_0", "wiki_4")


def nulls2(v1s, v2s, el, alls, rng_cd, rng_bs, reps=REPS, nidx=NIDX):
    """Конструкция A4/T11.0 для ДВУХ серий (v1 — сторона l, v2 — сторона l').

    crossdoc: m ~ U(eligible∩dom(n)\\{n}), off ~ U(0,len), 300 idx; cos(v1_n[idx], v2_m[(idx+off)%len]).
    bigshift: s ~ U(40,len−100), idx из [0,len−s−50); cos(v1_n[idx], v2_n[idx+s]).
    Порядок вызовов rng = пин-код T11.0 (rep-major, доки в порядке пула; m, off, idx / s, idx).
    """
    cd, sh = [], []
    for _ in range(reps):
        for n in el:
            pool = [m for m in alls if DOM[m] == DOM[n] and m != n]
            m = pool[int(rng_cd.integers(len(pool)))]
            off = int(rng_cd.integers(len(v1s[n])))
            idx = rng_cd.integers(0, len(v1s[n]), nidx)
            cd.append(med_cos(v1s[n][idx], v2s[m][(idx + off) % len(v2s[m])]))
    for _ in range(reps):
        for n in alls:
            g1, g2 = v1s[n], v2s[n]
            s = int(rng_bs.integers(40, len(g1) - 100))
            idx = rng_bs.integers(0, len(g1) - s - 50, nidx)
            sh.append(med_cos(g1[idx], g2[idx + s]))
    return {"crossdoc": float(np.median(cd)), "bigshift": float(np.median(sh)),
            "n_cd": len(cd), "n_sh": len(sh)}


def boot_ci(vals, B=BOOT_B, seed=SEED_BOOT):
    """Percentile-бутстрап по докам (кластер = док), медиана d^(n) в ресемпле."""
    v = np.asarray(vals, dtype=np.float64)
    r = np.random.default_rng(seed)
    med = [float(np.median(v[r.integers(0, len(v), len(v))])) for _ in range(B)]
    return [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]


def project_out(dF, e):
    """p = ΔF − (ΔF·ê)ê, ê = e/‖e‖; ‖e‖ < 1e-8 ⇒ строка без проекции + счётчик (TZ-дословно)."""
    ne = np.linalg.norm(e, axis=1)
    ok = ne >= 1e-8
    P = dF.copy()
    if ok.any():
        eh = e[ok] / ne[ok][:, None]
        P[ok] = dF[ok] - np.einsum("ij,ij->i", dF[ok], eh)[:, None] * eh
    return P, int((~ok).sum())


def ext_gate(meta, marker_ok):
    """HARD-ГЕЙТ ext-npz: ok_all=True на всех 16 math + маркер шага регенерации."""
    bad = [n for n in MATH16 if not (isinstance(meta.get(n), dict) and meta[n].get("ok_all") is True)]
    return {"pass": bool(marker_ok and not bad), "bad_docs": bad, "marker": bool(marker_ok),
            "n_checked": len(MATH16)}


def d4_gate(refs, sha_ok=True):
    """HARD-ГЕЙТ D4: 4 reference-пина ±1e-3 (арифметические базы, не нули)."""
    rows = {k: {"ref": refs.get(k), "pin": v, "abs_diff": abs(refs.get(k, -9.0) - v)}
            for k, v in D4_PINS.items()}
    return {"pass": bool(sha_ok and all(r["abs_diff"] <= D4_TOL for r in rows.values())),
            "tol": D4_TOL, "pairs": rows, "script_sha": None}


def machine(script_sha):
    """Версия машины (AGENTS п.10): disk-only, torch в пайплайне только для тензора эмбеддинга."""
    try:
        import torch
        torch_v = torch.__version__
    except Exception:
        torch_v = "not_imported"
    return {"script_sha": script_sha, "python": sys.executable, "numpy": np.__version__,
            "torch": torch_v, "machine_subrevision": 0}


def load_edx(ze, docs):
    """EΔx_t = E[full[t+1]] − E[full[t]], t=0..382; full = [prompt_last] + tok (385), x_t = full[t].

    Грузится ТОЛЬКО тензор эмбеддинга (bfloat16: numpy bf16 не понимает ⇒ safe_open(framework="pt") → .float()).
    """
    import torch
    from safetensors import safe_open
    full = {n: np.concatenate([[int(ze[f"{n}_prompt_last"])],
                               np.asarray(ze[f"{n}_tok"], dtype=np.int64)]) for n in docs}
    for n in docs:
        if len(full[n]) != T_EXP + 1:
            raise SystemExit(f"LOAD FAIL: len(full[{n}])={len(full[n])} != {T_EXP + 1}")
    ids = np.unique(np.concatenate([full[n][:T_EXP] for n in docs]))
    with safe_open(EMBED, framework="pt", device="cpu") as fh:
        W = fh.get_tensor(EMB_KEY)
        W = W[torch.as_tensor(ids)]
    E = W.float().numpy().astype(np.float64)
    out = {}
    for n in docs:
        pos = np.searchsorted(ids, full[n][:T_EXP])
        x = E[pos]
        out[n] = x[1:] - x[:-1]                 # (383, D)
    return out, full


def main():
    global Z, ZE, T25J, DOM
    os.makedirs(OUTDIR, exist_ok=True)
    open(LOG_PATH, "w").close()
    t0 = time.time()
    started_at = datetime.now().isoformat()
    script_sha = sha256_file(os.path.abspath(__file__))
    logline(f"AT11 T11.1 ({REVISION}) start smoke={SMOKE} python={sys.executable}")
    tr, tr_done = None, [False]
    if not SMOKE:
        try:
            import trackio
        except Exception as e:                      # AGENTS: trackio обязателен для CPU-прогонов
            raise SystemExit(f"trackio не установлен — прогон остановлен: {e}")
        tr = trackio.init(project="prism", name=f"at11_t111_{REVISION}", group="AT11", config={
            "device": "cpu", "model": "Qwen3.5-0.8B (gen_layers_qwen{,_ext})",
            "log": os.path.abspath(LOG_PATH),
            "md5_at_init": hashlib.md5(_LOG.encode()).hexdigest(),  # md5 cumulative-лога в момент init (одна строка); полный провенанс — trackio.md5_log_at_artifact
            "revision": REVISION, "script_sha": script_sha, "seed": SEED_ACD,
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

    # ---------- пины файлов (fail-loud до расчёта) ----------
    for p, exp in SHA.items():
        got = sha256_file(p)
        if got != exp:
            raise SystemExit(f"PIN FAIL: sha {p} = {got} != {exp}")
    logline("pins: TZ/npz/npz_ext/t25/A4/field.py/d4_synth/T11.0-artifact sha OK (8/8)")

    # ---------- load ----------
    tstage("load")
    T25J = json.load(open(T25, encoding="utf-8"))
    meta = json.load(open(NPZ.replace(".npz", "_meta.json"), encoding="utf-8"))
    ext_meta = json.load(open(NPZ_EXT_META, encoding="utf-8"))
    DOM = {n: meta[n]["dom"] for n in meta}
    Z = np.load(NPZ, allow_pickle=True)
    ZE = np.load(NPZ_EXT, allow_pickle=True)
    order = ["wiki", "math", "code", "chat"]
    names = sorted(meta, key=lambda n: (order.index(DOM[n]), int(n.rsplit("_", 1)[-1])))
    ok = [n for n in names if not loopy(n)]
    el = [n for n in ok if any(DOM[m] == DOM[n] and m != n for m in ok)]
    math_ok = [n for n in ok if DOM[n] == "math"]

    # ---------- HARD-ГЕЙТ ext-npz (до любого расчёта) ----------
    tstage("ext_gate")
    marker_txt = open(EXT_MARK_LOG, encoding="utf-8", errors="replace").read() if os.path.exists(EXT_MARK_LOG) else ""
    EG = ext_gate(ext_meta, EXT_MARK in marker_txt)
    ext_missing = [n for n in MATH16 if f"{n}_L1_u" not in ZE]
    EG["missing_in_npz"] = ext_missing
    EG["pass"] = bool(EG["pass"] and not ext_missing)
    logline(f"gate ext_npz pass={EG['pass']} marker={EG['marker']} bad_docs={EG['bad_docs']} "
            f"missing={ext_missing} meta_docs={len(ext_meta)}")
    if not SMOKE and len(ok) != 36:
        raise SystemExit(f"POOL FAIL: n_ok={len(ok)} != 36")
    if not SMOKE and len(el) != 35:
        raise SystemExit(f"POOL FAIL: eligible={len(el)} != 35")
    if not SMOKE and math_ok != MATH16:
        raise SystemExit(f"POOL FAIL: math-корпус {math_ok} != 16 math_ok-доков")

    a_docs = math_ok[:2] if SMOKE else math_ok          # A-колонки: 16 math
    b_docs = a_docs if SMOKE else ok                    # B: ok-пул 36
    rep_, nidx_ = (2, 20) if SMOKE else (REPS, NIDX)

    # ---------- артефакт-каркас (пишется и при STOP по гейту) ----------
    art = {"exp": "AT11 / T11.1 — разведение определений (A / A-F / A-perp / B), disk-only",
           "revision": REVISION, "smoke": SMOKE,
           "prereg": f"docs/dynamic/TZ_AT11_r2.md (патч r2.3, sha {SHA[TZ]}), TZ r2 §2; exec PROMPT_AT11_T111_EXEC.md",
           "seeds": {"A_crossdoc": SEED_ACD, "A_bigshift": SEED_ABS, "B_nulls": SEED_BB,
                     "bootstrap": SEED_BOOT},
           "pins": {"npz_sha": SHA[NPZ], "npz_ext_sha": SHA[NPZ_EXT], "t25_sha": SHA[T25],
                    "a4_script_sha": SHA[A4], "field_py_sha": SHA[FA], "d4_synth_sha": SHA[D4S],
                    "t11_0_artifact_sha": SHA[ART10], "script_sha": script_sha, "tz_sha": SHA[TZ]},
           "corpus": {"A_docs": a_docs, "A_n": len(a_docs), "B_docs": b_docs, "B_n": len(b_docs),
                      "B_eligible_n": len(el), "B_eligible": el,
                      "B_excluded_from_crossdoc": [n for n in b_docs if n not in el],
                      "math_in_ok_pool": math_ok,
                      "filter": "A4 loopy(n): max(curves_k1_96.real[n][1:]) > 0.95 or n in {wiki_0,wiki_4}"},
           "readings": {
               "A": "median_t cos(Δh_l(t), Δh_l'(t)); Δh_l(t)=h_l(t+1)−h_l(t), t=0..382; корпус 16 math (NPZ_EXT)",
               "A-F": "median_t cos(ΔF_l(t), ΔF_l'(t)); ΔF_l=Δh_l−Δh_{l−1}; Δh_0 := EΔx (эмбеддинг-инкремент); корпус 16 math",
               "A-perp": "median_t cos(p_l(t), p_l'(t)); p_l=ΔF_l−(ΔF_l·ê_t)ê_t, ê_t=EΔx_t/‖EΔx_t‖; ‖EΔx‖<1e-8 ⇒ без проекции (счётчик); проекция ТОЛЬКО ΔF (TZ §2 колонка 3); корпус 16 math",
               "B": "median_t cos(g(t), g(t+1)); g=nrm(h_l'−h_l), t=0..383; корпус ok-пул 36 (NPZ)"},
           "nulls_construction": {
               "A": ("crossdoc: rng default_rng(2024) ОДИН на 3 колонки × 4 пары, порядок пары→колонки [A,A-F,A-perp]→"
                     "репы→доки корпуса; m ~ U(15 math\\{n}), off ~ U(0,383), 300 idx; cos(v1_n[idx], v2_m[(idx+off) mod 383]); "
                     "bigshift: ОТДЕЛЬНЫЙ rng default_rng(2025), тот же порядок; s ~ U(40,283), 300 idx из [0,383−s−50); "
                     "cos(v1_n[idx], v2_n[idx+s]). v1 — серия слоя l дока n, v2 — серия слоя l' (A-perp: проекция по токенам СВОЕГО дока)"),
               "B": "дословно T11.0: один default_rng(2024) на 4 пары (внутри пары crossdoc-блок, затем bigshift-блок), eligible 35, alls 36",
               "reps": rep_, "n_idx": nidx_}}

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
        print(f"AT11_T111_STOP_{status}")
        return 2

    art["gates"] = {"ext_npz": EG}
    if not SMOKE and not EG["pass"]:
        return finish_early("ext_npz_unverified",
                            f"ext-npz: bad={EG['bad_docs']} marker={EG['marker']} missing={ext_missing}")

    # ---------- HARD-ГЕЙТ D4 (арифметические базы, не нули) ----------
    tstage("D4")
    d4refs, d4err, pr_out, pr_err = {}, "", "", ""
    try:
        pr = subprocess.run([sys.executable, D4S], capture_output=True, text=True, timeout=300, cwd=ROOT)
        pr_out, pr_err = pr.stdout, pr.stderr
    except Exception as e:
        d4err = f"{type(e).__name__}: {e}"
    if "{" in pr_out:
        d4json, _ = json.JSONDecoder().raw_decode(pr_out[pr_out.index("{"):])
        d4refs = {k: float(v["ref"]) for k, v in d4json["pairs"].items()}
    DG = d4_gate(d4refs, sha256_file(D4S) == SHA[D4S])
    DG["script_sha"] = sha256_file(D4S)
    DG["stdout_marker"] = "D4_SYNTH_OK" if "D4_SYNTH_OK" in pr_out else "D4_SYNTH_FAIL/absent"
    DG["stderr_tail"] = d4err or pr_err[-400:]
    DG["cmd"] = f"{sys.executable} experiments/at11/d4_synth_ref.py (timeout 300s)"
    art["gates"]["d4"] = DG
    art["d4"] = {"ref": d4refs, "pins": D4_PINS, "tol": D4_TOL, "pass": DG["pass"], "script_sha": DG["script_sha"]}
    logline(f"gate d4 pass={DG['pass']} refs={ {k: round(v, 4) for k, v in d4refs.items()} } err={d4err}")
    if not SMOKE and not DG["pass"]:
        return finish_early("d4_mismatch", "D4-референсы не воспроизвели пины ±1e-3")

    # ---------- EΔx + A-серии (A / A-F / A-perp) ----------
    tstage("A")
    for n in a_docs:
        for L in LAY_EXT:
            if np.asarray(ZE[f"{n}_L{L}_u"]).shape != (T_EXP, D_EXP):
                raise SystemExit(f"LOAD FAIL: ext {n} L{L} shape {ZE[f'{n}_L{L}_u'].shape}")
    Edx, full = load_edx(ZE, a_docs)
    zero_e = {n: int((np.linalg.norm(Edx[n], axis=1) < 1e-8).sum()) for n in a_docs}
    rep_tok = {n: int((full[n][:T_EXP - 1] == full[n][1:T_EXP]).sum()) for n in a_docs}
    if rep_tok != zero_e:      # ‖EΔx‖=0 ⟺ повтор токена: иначе рассинхрон выравнивания x_t ↔ full[t]
        return finish_early("edx_align_mismatch", f"zero-norm EΔx {zero_e} != повтор токенов {rep_tok}")
    dh = {(n, L): np.diff(H(ZE, n, L), axis=0) for n in a_docs for L in LAY_EXT}   # +4/10/16/22 для ΔF
    dF = {}
    for n in a_docs:
        dF[(n, "1")] = dh[(n, "1")] - Edx[n]                 # Δh_0 := EΔx (эмбеддинг-слой)
        for L in ("5", "11", "17", "23"):
            dF[(n, L)] = dh[(n, L)] - dh[(n, str(int(L) - 1))]
    S = {r: {n: {} for n in a_docs} for r in READINGS}
    for n in a_docs:
        for (a, b) in PAIRS:
            S["A"][n][(a, b)] = (nrm(dh[(n, a)]), nrm(dh[(n, b)]))
            S["A-F"][n][(a, b)] = (nrm(dF[(n, a)]), nrm(dF[(n, b)]))
            p1, z1 = project_out(dF[(n, a)], Edx[n])         # проекция — по токенам СВОЕГО дока
            p2, z2 = project_out(dF[(n, b)], Edx[n])
            if z1 != z2:
                raise SystemExit(f"PERP FAIL: {n} {a}->{b}: z1={z1} z2={z2}")
            S["A-perp"][n][(a, b)] = (nrm(p1), nrm(p2))
    realA = {r: {p: {} for p in PAIRS} for r in READINGS}
    for r in READINGS:
        for p in PAIRS:
            for n in a_docs:
                u1, u2 = S[r][n][p]
                realA[r][p][n] = med_cos(u1, u2)
    logline(f"A: Edx ‖·‖<1e-8 rows={sum(zero_e.values())} (per-doc {zero_e}); "
            f"realA(1->5) A={np.median(list(realA['A'][('1','5')].values())):.4f} "
            f"A-F={np.median(list(realA['A-F'][('1','5')].values())):.4f} "
            f"A-perp={np.median(list(realA['A-perp'][('1','5')].values())):.4f}")

    # ---------- B (нить_Г, ok-пул) + HARD-ГЕЙТ якорей ----------
    tstage("B")
    gB = {p: {n: nrm(H(Z, n, p[1]) - H(Z, n, p[0])) for n in b_docs} for p in PAIRS}
    realB_doc = {p: {n: curve_coh(gB[p][n]) for n in b_docs} for p in PAIRS}
    realB = {p: float(np.median(list(realB_doc[p].values()))) for p in PAIRS}
    gateB = {f"{a}->{b}": {"pin": ANCH_B[(a, b)], "got": realB[(a, b)],
                           "abs_diff": abs(realB[(a, b)] - ANCH_B[(a, b)])} for (a, b) in PAIRS}
    ok_B = all(g["abs_diff"] <= ANCH_TOL for g in gateB.values())
    art["gates"]["anchors_B"] = {"pass": bool(ok_B), "tol": ANCH_TOL, "per_pair": gateB}
    art["edx"] = {"zero_norm_by_doc": zero_e, "repeated_token_by_doc": rep_tok,
                "zero_norm_total": sum(zero_e.values()),
                "rule": "‖EΔx_t‖ < 1e-8 ⇒ проекция НЕ применяется (TZ §2 дословно), счётчик per-doc; "
                        "‖EΔx_t‖=0 ⟺ full[t]==full[t+1] (повтор токена), проверено равенством счётчиков",
                "disclaimer": ("Δh_0 := EΔx проверено ТОЛЬКО структурно (равенство счётчиков ‖EΔx_t‖=0 и повторов токена); "
                               "прямой forward-чек hidden_states[0] vs embedding-lookup не делался (модель не грузится по exec-спеке). "
                               "Если между embed_tokens и hidden_states[0] есть линейный масштаб/норм — затронула бы ТОЛЬКО пару 1->5 "
                               "(через ΔF_1); пары 5->11/11->17/17->23 от этого свободны")}
    logline("gate anchors_B pass=%s max|d|=%.2e vals=%s" % (
        ok_B, max(g["abs_diff"] for g in gateB.values()),
        {f"{a}->{b}": round(realB[(a, b)], 6) for (a, b) in PAIRS}))
    if not SMOKE and not ok_B:
        return finish_early("anchor_mismatch", "real_B не воспроизвёл пре-рег-пины ±1e-3")

    # ---------- нули A (crossdoc rng 2024 / bigshift rng 2025; порядок пары→колонки) ----------
    tstage("nulls_A")
    rng_cdA = np.random.default_rng(SEED_ACD)
    rng_bsA = np.random.default_rng(SEED_ABS)
    NA = {}
    for (a, b) in PAIRS:
        for r in READINGS:
            v1s = {n: S[r][n][(a, b)][0] for n in a_docs}
            v2s = {n: S[r][n][(a, b)][1] for n in a_docs}
            NA[(r, (a, b))] = nulls2(v1s, v2s, a_docs, a_docs, rng_cdA, rng_bsA, rep_, nidx_)
    n_cd_A = {NA[k]["n_cd"] for k in NA}
    n_sh_A = {NA[k]["n_sh"] for k in NA}
    if not SMOKE and (len(n_cd_A) != 1 or len(n_sh_A) != 1):
        return finish_early("null_mismatch", f"n_cd/n_sh не uniform: {sorted(n_cd_A)}/{sorted(n_sh_A)}")
    for (a, b) in PAIRS:
        logline("nullA %s->%s " % (a, b) + " ".join(
            f"{r}: cd={NA[(r, (a, b))]['crossdoc']:+.4f} bs={NA[(r, (a, b))]['bigshift']:+.4f}" for r in READINGS))

    # ---------- нули B (дословно T11.0: ОДИН rng 2024 на 4 пары, eligible 35/all 36) ----------
    tstage("nulls_B")
    rngB = np.random.default_rng(SEED_BB)
    el_run = el if not SMOKE else b_docs
    NB = {}
    for p in PAIRS:
        NB[p] = nulls2(gB[p], gB[p], el_run, b_docs, rngB, rngB, rep_, nidx_)
        logline(f"nullB {p[0]}->{p[1]} cd={NB[p]['crossdoc']:.6f} bs={NB[p]['bigshift']:.6f} "
                f"n_cd={NB[p]['n_cd']} n_sh={NB[p]['n_sh']}")

    # ---------- HARD-ГЕЙТ b_nulls_drift (равенство T11.0 ≤1e-6) + пины ±0.01 ----------
    art10 = json.load(open(ART10, encoding="utf-8"))
    drift = {}
    for (a, b) in PAIRS:
        ref = art10["nulls_B"][f"{a}->{b}"]
        drift[f"{a}->{b}"] = {"cd_t110": ref["crossdoc"], "bs_t110": ref["bigshift"],
                              "cd": NB[(a, b)]["crossdoc"], "bs": NB[(a, b)]["bigshift"],
                              "d_cd": abs(NB[(a, b)]["crossdoc"] - ref["crossdoc"]),
                              "d_bs": abs(NB[(a, b)]["bigshift"] - ref["bigshift"]),
                              "pin_cd": PIN_NULL_B[(a, b)][0], "pin_bs": PIN_NULL_B[(a, b)][1]}
        drift[f"{a}->{b}"]["d_pin_cd"] = abs(NB[(a, b)]["crossdoc"] - PIN_NULL_B[(a, b)][0])
        drift[f"{a}->{b}"]["d_pin_bs"] = abs(NB[(a, b)]["bigshift"] - PIN_NULL_B[(a, b)][1])
    ok_drift = all(r["d_cd"] <= DRIFT_TOL and r["d_bs"] <= DRIFT_TOL for r in drift.values())
    ok_pin = all(r["d_pin_cd"] <= NULL_TOL and r["d_pin_bs"] <= NULL_TOL for r in drift.values())
    art["gates"]["b_nulls_drift"] = {"pass": bool(ok_drift), "tol": DRIFT_TOL, "vs": "results/AT11/T11_SINGLE_LAYER_NULL.json", "per_pair": drift}
    art["gates"]["nulls_B_pins"] = {"pass": bool(ok_pin), "tol": NULL_TOL,
                                    "max_abs_diff": max(max(r["d_pin_cd"], r["d_pin_bs"]) for r in drift.values())}
    logline(f"gate b_nulls_drift pass={ok_drift} max|d|={max(max(r['d_cd'], r['d_bs']) for r in drift.values()):.2e}; "
            f"nulls_B_pins pass={ok_pin} max|d|={art['gates']['nulls_B_pins']['max_abs_diff']:.2e}")
    if not SMOKE and not ok_drift:
        return finish_early("b_nulls_drift", "B-нули не совпали с артефактом T11.0 ≤1e-6")
    if not SMOKE and not ok_pin:
        return finish_early("null_mismatch", "B-нули не воспроизвели пины §0 ±0.01")

    # ---------- d^(n) = real − max(null_cd, null_bs) → пул-медиана + CI по докам ----------
    def row_of(real_doc, pdf, null, docs):
        d = {n: float(real_doc[n] - max(null["crossdoc"], null["bigshift"])) for n in docs}
        dv = [d[n] for n in docs]
        pool = float(np.median(dv))
        if not np.isfinite(pool):
            raise SystemExit(f"NaN в пул-медиане d^(n) [{pdf}] — fail-loud")
        ci = boot_ci(dv) if not SMOKE else [pool, pool]
        return {"real_pool": float(np.median([real_doc[n] for n in docs])), "real_by_doc": real_doc,
                "null_cd": null["crossdoc"], "null_bs": null["bigshift"],
                "n_cd": null["n_cd"], "n_sh": null["n_sh"],
                "d_pool": pool, "excess": pool, "d_by_doc": d,
                "CI": ci, "ci_low": ci[0], "ci_high": ci[1], "floor": FLOOR,
                "alive": bool(pool > 0 and ci[0] > 0 and pool >= FLOOR),
                "ci_low_gt_0": bool(ci[0] > 0), "ci_high_lt_0": bool(ci[1] < 0),
                "e_ge_floor": bool(pool >= FLOOR)}

    rows = {}
    for r in READINGS:
        for p in PAIRS:
            rows[f"{r}|{p[0]}->{p[1]}"] = row_of(realA[r][p], f"{r}|{p[0]}->{p[1]}", NA[(r, p)], a_docs)
    for p in PAIRS:
        rows[f"B|{p[0]}->{p[1]}"] = row_of(realB_doc[p], f"B|{p[0]}->{p[1]}", NB[p], b_docs)
    for k, rw in rows.items():
        logline(f"{k:18s} real={rw['real_pool']:+.4f} nulls=({rw['null_cd']:+.4f},{rw['null_bs']:+.4f}) "
                f"d={rw['d_pool']:+.4f} CI[{rw['ci_low']:+.4f},{rw['ci_high']:+.4f}] alive={rw['alive']}")

    # ---------- пре-рег исходы блока (по A-чтениям; B — контекст, в блок не входит) ----------
    n3 = {r: sum(1 for p in PAIRS if rows[f"{r}|{p[0]}->{p[1]}"]["alive"]) for r in READINGS}
    alive_by = {r: [f"{p[0]}->{p[1]}" for p in PAIRS if rows[f"{r}|{p[0]}->{p[1]}"]["alive"]] for r in READINGS}
    cand = [r for r in READINGS if n3[r] >= 3]
    if len(cand) == 1 and all(n3[o] == 0 for o in READINGS if o != cand[0]):
        block = f"object_is_reading: {cand[0]} (живо >=3/4 пар, остальные A-чтения мертвы всюду)"
    elif len(cand) >= 2:
        block = "two_objects: " + " + ".join(cand) + " (>=2 A-чтения живы на >=3/4 пар)"
    elif sum(len(v) for v in alive_by.values()) == 0:
        block = "no_excess: избытка нет — A-семейство не несёт"
    else:
        block = "mixed: смешанно — отчёт по парам"
    logline(f"n3 alive по чтениям {n3}; block = {block}")

    # ---------- f_DC межслойного тангенса (D11, отчёт, не гейт) ----------
    fdc = {f"{a}->{b}": {"median": float(np.median([f_dc(gB[(a, b)][n]) for n in b_docs])),
                         "by_doc": {n: float(f_dc(gB[(a, b)][n])) for n in b_docs}} for (a, b) in PAIRS}
    logline("f_DC(g) median по ok: " + " ".join(f"{k}={v['median']:.3f}" for k, v in fdc.items()))

    # ---------- артефакт + вердикт ----------
    # ---------- ref_check: D4-референсы (базы, не нули) против пре-рег ожидания ----------
    rc_pp, rc_above, rc_below = {}, [], []
    for (a, b) in PAIRS:
        ra = float(rows[f"A|{a}->{b}"]["real_pool"])
        rb = float(d4refs[f"{a}->{b}"])
        rc_pp[f"{a}->{b}"] = {"above_base": bool(ra > rb), "a_minus_ref": float(round(ra - rb, 6))}
        (rc_above if ra > rb else rc_below).append(f"{a}->{b} ({ra - rb:+.4f})")
    # Интерпретационная строка — только если замер её подтверждает (guard, AGENTS п.11):
    # выше базы ровно 1->5 и A-F/A-perp(1->5) мертвы (подавление).
    interpret = ""
    if [k for k, v in rc_pp.items() if v["above_base"]] == ["1->5"] \
            and not rows["A-F|1->5"]["alive"] and not rows["A-perp|1->5"]["alive"]:
        interpret = (f" На паре 1->5 raw-Δh живёт ровно на вложенном члене "
                     f"(A-F/A-perp(1->5) = {rows['A-F|1->5']['real_pool']:.4f}/{rows['A-perp|1->5']['real_pool']:.4f}, "
                     f"подавление с CI вне 0); на остальных парах — D4-фон.")
    rc_note = ("D4-референсы — арифметические базы (аддитивная глубина даёт √(l/l')), не нули. "
               "Пре-рег ожидание «raw-A ниже базы на всех парах»: "
               + ("выполнено (все 4 пары ниже)." if not rc_above else
                  f"НЕ выполнено: выше базы — {', '.join(rc_above)}; ниже — {', '.join(rc_below)}." + interpret)
               + " Вердикт — по избытку над нулями, не по референсам.")
    art["ref_check"] = {"per_pair": rc_pp, "prereg_expectation_all_pairs_below": bool(not rc_above),
                        "note": rc_note}

    art.update({
        "status": "ok",
        "nulls_A": {f"{r}|{a}->{b}": NA[(r, (a, b))] for r in READINGS for (a, b) in PAIRS},
        "rows": rows,
        "ref_pair": {"d4_ref": d4refs,
                     "real_A": {f"{a}->{b}": {r: rows[f"{r}|{a}->{b}"]["real_pool"] for r in READINGS}
                                for (a, b) in PAIRS},
                     "note": f"референсы D4 — арифметические базы (√(l/l')), НЕ нули; см. ref_check (пререг all_below={not rc_above})"},
        "f_dc": fdc,
        "f_dc_impl": "prism/field.py:f_dc (sha пин) по g(t) — 384 точки, ok-пул",
        "n3_alive_by_reading": n3, "alive_pairs_by_reading": alive_by,
        "block_outcome": block,
        "prereg_rules": {
            "pair_alive": "d_pool > 0 И ci_low > 0 И excess(=d_pool) >= floor 0.045 (те же пороги, что T11.0)",
            "block_object_is_reading": "ровно одно A-чтение живо на >=3/4 пар, остальные мертвы на всех ⇒ объект — это чтение",
            "block_two_objects": ">=2 A-чтения живы на >=3/4 пар ⇒ два объекта",
            "block_no_excess": "ни одно A-чтение не живо ни на одной паре ⇒ избытка нет, A-семейство не несёт",
            "block_mixed": "иначе ⇒ отчёт по парам",
            "B_role": "B-контроль (T11.0: 4/4 живы) — контекст, в блок-вердикт НЕ входит",
            "reading_over_nulls": "вердикт по избытку над нулями, не по референсам √(l/l')"},
        "CI_method": f"percentile bootstrap по докам корпуса (кластер=док; A: {len(a_docs)}, B: {len(b_docs)}), "
                     f"B={BOOT_B}, seed={SEED_BOOT}, [2.5,97.5]; статистика = медиана d^(n) в ресемпле",
        "estimand": {"d_n": "real^(n) − max(null_cd, null_bs) (нули — константы по докам)",
                     "pool": "median_n d^(n) = excess (одна форма на все чтения)"}})

    art["nulls_construction"].update({
        "n_cd_A_per_column": sorted({v["n_cd"] for v in NA.values()}),
        "n_sh_A_per_column": sorted({v["n_sh"] for v in NA.values()}),
        "n_cd_B_per_pair": sorted({v["n_cd"] for v in NB.values()}),
        "n_sh_B_per_pair": sorted({v["n_sh"] for v in NB.values()}),
        "A_targets": len(a_docs), "B_targets_eligible": len(el_run),
        "note": ("A-нули: цели = все 16 math-доков (у каждого 15 партнёров в math-пуле), reps=20 ⇒ n_cd=20×16=320 "
                 "на (чтение, пара), n_sh=320. В первой редакции exec-спеки стояло 300/3600 — опечатка "
                 "(подтверждено супервизором; спека исправлена); фактические счётчики — поля выше.")})
    art.update({
        "machine": machine(script_sha),
        "trackio": {"run": f"at11_t111_{REVISION}" if not SMOKE else None, "project": "prism",
                    "group": "AT11", "log": os.path.abspath(LOG_PATH),
                    "md5_log_at_artifact": hashlib.md5(_LOG.encode()).hexdigest()},
        "duration_s": round(time.time() - t0, 1),
        "finished_at": datetime.now().isoformat(),
        "done_marker": "AT11_T111_DONE",
    })

    mm = [f"{k}: real={rw['real_pool']:+.4f} nulls=({rw['null_cd']:+.4f},{rw['null_bs']:+.4f}) "
          f"d={rw['d_pool']:+.4f} CI[{rw['ci_low']:+.4f},{rw['ci_high']:+.4f}] → "
          f"{'alive' if rw['alive'] else ('suppression' if rw['ci_high_lt_0'] else ('ci_includes_0' if not rw['ci_low_gt_0'] else 'alive_weak'))}"
          for k, rw in rows.items()]
    art["verdict"] = {
        "block": block, "n3_alive_by_reading": n3, "per_reading_pair": mm,
        "statement": (
            f"T11.1: {block}. Живых пар по чтениям: {n3}. "
            f"d^(n) = real^(n) − max(null_cd, null_bs); alive ⇔ d_pool>0 И ci_low>0 И d_pool>=floor({FLOOR}); "
            f"пороги как в T11.0. B-контроль (контекст, в блок не входит): "
            + "; ".join(f"{p[0]}->{p[1]}: d={rows[f'B|{p[0]}->{p[1]}']['d_pool']:+.4f}"
                        f" CI[{rows[f'B|{p[0]}->{p[1]}']['ci_low']:+.4f},{rows[f'B|{p[0]}->{p[1]}']['ci_high']:+.4f}]" for p in PAIRS) + ". "
            f"Референсы √(l/l') — арифметические базы, не нули: пре-рег ожидание «все пары ниже» выполнено={not rc_above} "
            f"(см. ref_check). Вердикт — по избытку над нулями. "
            f"Гейты: ext_npz={EG['pass']} d4={DG['pass']} anchors_B={ok_B} b_nulls_drift={ok_drift} nulls_B_pins={ok_pin}. "
            f"Нули: A — новые (crossdoc seed {SEED_ACD}, bigshift seed {SEED_ABS}, цели 16 math, n_cd/n_sh="
            f"{art['nulls_construction']['n_cd_A_per_column']}/{art['nulls_construction']['n_sh_A_per_column']}); "
            f"B — дословно T11.0 (seed {SEED_BB}, eligible {len(el_run)}/{len(b_docs)}, "
            f"n_cd/n_sh={art['nulls_construction']['n_cd_B_per_pair']}/{max(v['n_sh'] for v in NB.values())}).")}
    tstage("verdict")
    dump_json_atomic(art, ART)
    logline(f"artifact: {os.path.relpath(ART, ROOT)} ({os.path.getsize(ART)} B)")
    logline(f"ВЕРДИКТ: {block}")
    for m in mm:
        logline("  " + m)
    if tr is not None:
        for k, rw in rows.items():
            tr.log({f"d|{k}": rw["d_pool"], f"ci_low|{k}": rw["ci_low"], f"ci_high|{k}": rw["ci_high"]},
                   step=int(time.time() - t0))
        tr.log({"stage": "done", "stage_s": round(time.time() - t0, 1),
                "finished_at": datetime.now().isoformat(), "status": "ok"}, step=int(time.time() - t0))
        tr.finish()
        tr_done[0] = True
    logline(f"duration {time.time() - t0:.1f}s")
    logline("AT11_T111_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
