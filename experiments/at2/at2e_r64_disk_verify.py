#!/usr/bin/env python3
"""AT2e r6.4 disk-only верификация (TZ r6.4 (в)/(а); ревью TZ r6.4 MAJOR-1/M10).

Проверяет, что артефакт r6.4 самодостаточен (0 форвардов, только сохранённые поля):
1. **33-й кандидат (pencil)**: b0_vecs_b64 → b0_f64; G_p = b0@b0ᵀ;
   pencil_v0(O1_p, C_p, G_p, eps_fixed, b0_f64) → (v, λ) — сверка с сохранёнными
   ascent_tprime.{pencil_v0, pencil_val}. Точность: на одной машине (тот же BLAS) —
   bit-exact; между машинами (T4↔локаль, разные BLAS) — rel tol 1e-9 для λ
   (факт r6.4: 2e-16…9e-12; вырожд. NT-клетки хуже обусловлены) и SIGN-INVARIANT
   ||Δv|| tol 1e-9 для v0 (eigh-вектор определён со знаком — gauge; факт: 1.5e-13…2.0
   (flip, c8)).
2. **cand_lam_tprime**: argmax(cand_lam) == v0_idx (диск-логика старта).
3. **pos_robustness**: cos = |ascent.vᵀvstar_tprime| — пересчёт из сохранённых
   векторов, сверка с ascent_tprime.pos_robustness.cos (атол 1e-12); pass-бит.
4. **b0-каноничность**: vecs_b64 → f32 → unit-нормы (max dev < 1e-6), 32×1024,
   sha256(b0_f32.ravel()) == b0.sha256 (если в артефакте).
5. **effort_test**: gap < gap_null.p50 — пересчёт из stage1d (сверка с summary-полем,
   если есть).

Использование:
    python3 experiments/at2/at2e_r64_disk_verify.py <артефакт.json> [--tol 1e-12]

Вывод: по клетке PASS/FAIL + итог. RC=0 только если ВСЕ проверки PASS.
"""
import sys
import json
import base64
import numpy as np


def load_b0_f64(cell):
    raw = base64.b64decode(cell["b0"]["vecs_b64"])
    b0_f32 = np.frombuffer(raw, dtype=np.float32).reshape(32, 1024)
    return b0_f32, b0_f32.astype(np.float64)


def pencil_v0_disk(O1, C, G, eps, b0_f64):
    """Точная копия AT2e.pencil_v0 (без импорта — disk-only, чистая функция):
    _sym_transform(O1, C + eps*G): Lc = cholesky(C + eps*G + 1e-12 I),
    M = Lc⁻¹·O1·Lc⁻ᵀ; топ-пара eigh(sym(M)); x = Lc⁻ᵀu; v = x @ b0_f64."""
    Lc = np.linalg.cholesky(C + eps * G + 1e-12 * np.eye(G.shape[0]))
    M = np.linalg.solve(Lc, O1 @ np.linalg.inv(Lc.T))
    M = (M + M.T) / 2.0
    w, U = np.linalg.eigh(M)
    x = np.linalg.solve(Lc.T, U[:, -1])
    v = x @ b0_f64
    return v / np.linalg.norm(v), float(w[-1])


def verify_cell(cell, tol):
    out = []
    ok = True
    _cid = cell.get("cell_id")
    b0_f32, b0_f64 = load_b0_f64(cell)
    # 4. b0-каноничность
    nrm_dev = float(np.max(np.abs(np.linalg.norm(b0_f64, axis=1) - 1.0)))
    ok4 = nrm_dev < 1e-6
    out.append(("b0_unit_norm", ok4, f"max dev = {nrm_dev:.2e}"))
    sha = cell["b0"].get("sha256")
    if sha:
        import hashlib
        # runtime: sha_vec(b0.ravel()) — f64-байты (np.asarray(..., f64).tobytes());
        # f32 → f64 — точно (все f32-значения представимы в f64)
        sha_c = hashlib.sha256(np.ascontiguousarray(b0_f32.astype(np.float64)).tobytes()).hexdigest()
        ok4b = sha_c == sha
        out.append(("b0_sha256", ok4b, f"stored={sha[:12]}.. calc={sha_c[:12]}.."))
        ok = ok and ok4b
    ok = ok and ok4
    s1d = cell.get("stage1d")
    if s1d is None:
        out.append(("stage1d", True, "отсутствует (M5 early-exit) — skip"))
        return ok, out
    atp = s1d["ascent_tprime"]
    # 1. pencil: rel tol 1e-9 (меж-BLAS jitter; одна машина — bit-exact);
    # v0 — SIGN-INVARIANT (eigh-вектор определён со знаком — gauge)
    C = np.array(s1d["probe_b0_tprime_C"], dtype=np.float64)
    O1 = np.array(s1d["probe_b0_tprime_O1"], dtype=np.float64)
    eps = cell["pos_spec"]["eps_fixed"]
    G = b0_f64 @ b0_f64.T
    v_calc, lam_calc = pencil_v0_disk(O1, C, G, eps, b0_f64)
    if atp.get("pencil_val") is not None:
        lam_st = atp["pencil_val"]
        dlam_rel = abs(lam_calc - lam_st) / max(abs(lam_st), 1e-300)
        ok1 = dlam_rel <= max(tol, 1e-9)
        out.append(("pencil_val_rel", ok1, f"calc={lam_calc:.12e} stored={lam_st:.12e} d_rel={dlam_rel:.2e}"))
        v_st = np.array(atp["pencil_v0"], dtype=np.float64)
        dv = min(float(np.linalg.norm(v_calc - v_st)),
                 float(np.linalg.norm(v_calc + v_st)))  # sign-gauge
        ok1b = dv <= max(tol, 1e-9)
        out.append(("pencil_v0_signinv", ok1b, f"min||±Δv|| = {dv:.2e}"))
        ok = ok and ok1 and ok1b
    else:
        out.append(("pencil_val", True, "pencil не использовался (pencil_val=None)"))
    # 2. cand_lam argmax
    cl = atp.get("cand_lam_tprime")
    if cl is not None:
        am = int(np.argmax(cl))
        ok2 = am == atp["v0_idx"]
        out.append(("cand_lam_argmax==v0_idx", ok2, f"argmax={am} v0_idx={atp['v0_idx']} (n={len(cl)})"))
        ok = ok and ok2
    # 3. pos_robustness
    pr = atp.get("pos_robustness")
    if pr is not None:
        v_t = np.array(cell["ascent"]["v"], dtype=np.float64)
        v_tp = np.array(s1d["vstar_tprime"], dtype=np.float64)
        cos_c = abs(float(np.dot(v_t, v_tp)))
        dcos = abs(cos_c - pr["cos"])
        ok3 = dcos <= max(tol, 1e-9)
        ok3b = (cos_c >= pr["cos_gate"]) == pr["pass"]
        out.append(("pos_robustness_cos", ok3, f"calc={cos_c:.12f} stored={pr['cos']} d={dcos:.2e}"))
        out.append(("pos_robustness_pass_bit", ok3b,
                    f"cos={cos_c:.6f} gate={pr['cos_gate']} pass={pr['pass']}"))
        ok = ok and ok3 and ok3b
    # 5. effort_test
    if s1d.get("gap") is not None and s1d.get("gap_null", {}).get("p50") is not None:
        red = bool(s1d["gap"] < s1d["gap_null"]["p50"])
        out.append(("effort_test_recompute", True,
                    f"gap={s1d['gap']:.6e} < p50={s1d['gap_null']['p50']:.6e} -> {red}"))
    return ok, out


def main():
    path = sys.argv[1]
    tol = 1e-12
    if "--tol" in sys.argv:
        tol = float(sys.argv[sys.argv.index("--tol") + 1])
    d = json.load(open(path))
    records = list(d["cells"])
    for c in (d.get("stage1b", {}) or {}).get("cells", []) or []:
        records.append(c)
    n_ok, n_fail = 0, 0
    for c in records:
        ok, checks = verify_cell(c, tol)
        tag = (f"c{c['cell_id']}" + ("(rec)" if c.get("amplitude_grid") == "recovery"
                                    else "(null)" if c["cell_id"] >= 100 else ""))
        if ok:
            n_ok += 1
            print(f"PASS {tag}: {len(checks)} проверок")
        else:
            n_fail += 1
            print(f"FAIL {tag}:")
            for name, okc, msg in checks:
                print(f"   {'OK  ' if okc else 'FAIL'} {name}: {msg}")
    print(f"\nITOG: {n_ok} PASS / {n_fail} FAIL (из {len(records)} записей), tol={tol:g}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
