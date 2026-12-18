#!/usr/bin/env python
"""T4.1-1 — кросс-член C_dot/C_cos на u (disk-only, TZ_add_4-8.md v1.6 §4.5).

Клетка T4.1 §4.5 «Кросс-член: три клетки (disk-only)» — вторая подклетка:
  T4.1-1: C_dot и C_cos на u, per-doc, W∈{4,16}, k=1..24, k≠W; G8′ (грам-бюджет).

Определения зафиксированы в TZ v1.6 (до кода) — см. §4.5 T4.1-1:
  объект  : u_unit L23 = строки gen_layers_qwen.npz[f"{doc}_L23_u"], row-renorm
  сплит   : s_t = smooth_ma(u, W) (AST-сплайн из exp64_A5_thread.py, G1′), r_t = u_t − s_t
  C(k,W)  = Σ_{t=0}^{T−k−1} [⟨s_t,r_{t+k}⟩ + ⟨s_{t+k},r_t⟩]   (полный симметричный кросс)
  C_dot   = C(k,W)/(T−k)
  C_cos   = (1/(T−k)) Σ [cos(s_t,r_{t+k}) + cos(s_{t+k},r_t)]   (cos каждой пары)
  G8′     : |R(k)−R_s(k)−R_r(k)−C(k,W)| / max(|R|,|R_s|,|R_r|,|C|,R(0)) < 1e-12
            (тождество R = R_s + R_r + C точно ⇒ гейт проверяет счёт, не данные)

Измерение-only: исходы (i)-(iv) пре-рега интерпретируются в T4.1-2 (фильтр-нуль),
здесь публикуются профили + статус G8′.

Исходные файлы — только чтение: gen_layers_qwen.npz, t25_ekurve.json,
exp64_A5_thread.py (AST-сплайн smooth_ma), A5_thread.json (контекст якоря T4.1-0).
"""
import ast
import atexit
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from prism.infra.explog import ExpLog  # noqa: E402

_log = ExpLog()
logline = _log

# ---------------------------------------------------------------------------
# Пины (G1′/G7) — значения из manifests/доски, не из прозы
# ---------------------------------------------------------------------------
NPZ = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
NPZ_SHA = "f142f297ec16209d1520cf6f4ee46fdd2543b0d73f566a69d93c26771349fdd7"
NPZ_META = NPZ.replace(".npz", "_meta.json")
T25 = os.path.join(_REPO, "results", "e63", "t25_ekurve.json")
T25_SHA = "b7f865bc74378abcb1637811d7c09bddde246309cc3bcb68fc99f17cca7a5e6a"
A5_SCRIPT = os.path.join(_REPO, "experiments", "e61_70", "exp64_A5_thread.py")
A5_SCRIPT_SHA = "c9ecd4e6c6e5a44239777c26552f9baab652db3b848f89ca72d02106568f94f4"
A5_ARTIFACT = os.path.join(_REPO, "results", "e64", "A5_thread.json")
A5_ARTIFACT_SHA = "c5a50dd508d4afaa5ac1035c7d53f9d50c15c5f21b530445fefc356676d814ce"
OUT = os.path.join(_REPO, "results", "e64", "T4_1_CROSS.json")
LOG = os.path.join(_REPO, "logs", "e64", "t4_1_cross.log")

MACHINE = "t4_1-cross-r1"
MACHINE_SUBREVISION = "1.3"  # 1.1: self-test (b) критерий абс. <1e-14 → относительный 1e-13;
                              # 1.2: ревью R1 (docs/dynamic/T4_1_REVIEW_R1.md, PASS, 4 MINOR):
                              # F1 meta k_range=1→"1..24"; F2 known-answer assert (T,D)=(384,1024);
                              # F3 латинское K→кириллическое К; F4 allow_pickle снят.
                              # 1.3: фикс порядка аргументов dump_json_atomic(art, OUT)
                              # (первый лонч крашился в финальной записи; чисел не было).
SEED = None  # детерминированный disk-only прогон; сиды только в self-test

W_LIST = [4, 16]
KMAX = 24
G8_TOL = 1e-12
SELFTEST_REL_TOL = 1e-13  # TZ v1.6-1.1 (измерение: макс. относит. разн. vec/naive = 6.02e-16)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pins():
    """G1′: все входные файлы на месте, shas совпадают. STOP иначе."""
    for p, sha, label in [
        (NPZ, NPZ_SHA, "gen_layers_qwen.npz"),
        (T25, T25_SHA, "t25_ekurve.json"),
        (A5_SCRIPT, A5_SCRIPT_SHA, "exp64_A5_thread.py"),
        (A5_ARTIFACT, A5_ARTIFACT_SHA, "A5_thread.json"),
    ]:
        got = sha256_file(p)
        if got != sha:
            raise SystemExit(f"STOP G1′: {label} sha256 {got[:16]}… != пин {sha[:16]}…")
    logline(f"pins: 4/4 OK (npz {NPZ_SHA[:8]}, t25 {T25_SHA[:8]}, "
            f"a5_script {A5_SCRIPT_SHA[:8]}, a5_artifact {A5_ARTIFACT_SHA[:8]})")


def splin_smooth_ma():
    """G1′ AST-сплайн: функция smooth_ma дословно из exp64_A5_thread.py.
    Default-аргумент `w=WIN` ⇒ в exec-namespace нужен WIN (=16, как в файле)."""
    src = open(A5_SCRIPT, encoding="utf-8").read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "smooth_ma")
    code = compile(ast.Module(body=[fn], type_ignores=[]), A5_SCRIPT, "exec")
    import numpy as np
    ns = {"np": np, "WIN": 16}
    exec(code, ns)  # noqa: S102 — pinned file, G1′
    return ns["smooth_ma"]


# ---------------------------------------------------------------------------
# Статистики (векторизованная реализация — объект проверки)
# ---------------------------------------------------------------------------
def pair_stats(u, s, r, kmax=KMAX):
    """Для данных u (=s+r) вернуть per-k: R, R_s, R_r, C (суммы), C_dot, C_cos.
    cos(a,b) = ⟨a,b⟩ / max(‖a‖·‖b‖, 1e-12) — попарно."""
    import numpy as np
    T = len(u)
    out = {}
    for k in range(1, kmax + 1):
        R = float(np.sum(u[:-k] * u[k:]))
        Rs = float(np.sum(s[:-k] * s[k:]))
        Rr = float(np.sum(r[:-k] * r[k:]))
        C = float(np.sum(s[:-k] * r[k:]) + np.sum(r[:-k] * s[k:]))
        a1 = s[:-k] * r[k:]
        a2 = r[:-k] * s[k:]
        dot1 = a1.sum(axis=1)
        dot2 = a2.sum(axis=1)
        n1 = np.maximum(
            np.linalg.norm(s[:-k], axis=1) * np.linalg.norm(r[k:], axis=1), 1e-12)
        n2 = np.maximum(
            np.linalg.norm(r[:-k], axis=1) * np.linalg.norm(s[k:], axis=1), 1e-12)
        ccos = float((dot1 / n1).sum() + (dot2 / n2).sum()) / (T - k)
        out[k] = dict(R=R, R_s=Rs, R_r=Rr, C=C, C_dot=C / (T - k), C_cos=ccos)
    return out


def naive_pair_stats(u, s, r, kmax=10):
    """Наивная реализация (независимый код для self-test b): двойные циклы."""
    import numpy as np
    T = len(u)
    out = {}
    for k in range(1, kmax + 1):
        R = Rs = Rr = C = 0.0
        cc1 = cc2 = 0.0
        for t in range(T - k):
            R += float(np.dot(u[t], u[t + k]))
            Rs += float(np.dot(s[t], s[t + k]))
            Rr += float(np.dot(r[t], r[t + k]))
            C += float(np.dot(s[t], r[t + k]) + np.dot(s[t + k], r[t]))
            d1 = float(np.dot(s[t], r[t + k]))
            n1 = max(float(np.linalg.norm(s[t]) * np.linalg.norm(r[t + k])), 1e-12)
            cc1 += d1 / n1
            d2 = float(np.dot(r[t], s[t + k]))
            n2 = max(float(np.linalg.norm(r[t]) * np.linalg.norm(s[t + k])), 1e-12)
            cc2 += d2 / n2
        out[k] = dict(R=R, R_s=Rs, R_r=Rr, C=C, C_dot=C / (T - k),
                      C_cos=(cc1 + cc2) / (T - k))
    return out


def g8_prime(u, s, r, st, tol=G8_TOL):
    """G8′ per k: относительная невязка тождества R = R_s + R_r + C.
    Возвращает max по k (для дока) + словарь."""
    import numpy as np
    R0 = float(np.sum(u * u))
    worst = 0.0
    res = {}
    for k, v in st.items():
        resid = abs(v["R"] - v["R_s"] - v["R_r"] - v["C"])
        denom = max(abs(v["R"]), abs(v["R_s"]), abs(v["R_r"]), abs(v["C"]), R0)
        rel = resid / denom
        res[k] = rel
        worst = max(worst, rel)
    return worst, res


# ---------------------------------------------------------------------------
# Known-answer self-test (правило 11d) — отдельная функция, падает до чисел
# ---------------------------------------------------------------------------
def selftest(smooth_ma):
    import numpy as np
    logline("== self-test (правило 11d) ==")

    # (a) постоянный ряд: s ≡ x, r ≡ 0, C ≡ 0
    T_a = 64
    xa = np.tile(np.array([2.0] + [0.0] * 3), (T_a, 1))  # x_t = 2·e1
    sa = smooth_ma(xa, 4)
    ra = xa - sa
    sta = pair_stats(xa, sa, ra, kmax=5)
    max_r = float(np.max(np.abs(ra)))
    max_C = max(v["C"] for v in sta.values())
    logline(f"(a) constant: max|r|={max_r:.3e}, max|C|={max_C:.3e}")
    if max_r > 1e-15 or max_C > 1e-12:
        raise SystemExit(f"SELFTEST FAIL (a): constant ряд дал r≠0/C≠0 "
                         f"(max|r|={max_r}, max|C|={max_C})")

    # (b) случайный ряд T=50, R^3, default_rng(0): векторизация vs naive
    #     Критерий (TZ v1.6-1.1): относит. разн. < SELFTEST_REL_TOL.
    #     Абс. <1e-14 из v1.6 исходного текста недостижим по построению:
    #     порядок сложения np.pairwise vs последовательный отличается на
    #     ULP-шум (измерено: макс. относит. разн. 6.02e-16 при магнитуде 17.7,
    #     где 1 ULP = 3.5e-15). Объект гейта = эквивалентность реализаций.
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((50, 3))
    for W in (4, 16):
        sb = smooth_ma(xb, W)
        rb = xb - sb
        vec = pair_stats(xb, sb, rb, kmax=10)
        nav = naive_pair_stats(xb, sb, rb, kmax=10)
        rel_diff = max(abs(vec[k][f] - nav[k][f]) /
                       max(abs(vec[k][f]), abs(nav[k][f]), 1e-30)
                       for k in vec for f in ("R", "R_s", "R_r", "C", "C_dot", "C_cos"))
        # G8′ на случайных данных тоже обязан пройти (тождество)
        worst, _ = g8_prime(xb, sb, rb, vec)
        logline(f"(b) W={W}: max относит.|vec−naive|={rel_diff:.3e}, "
                f"G8′ worst={worst:.3e}")
        if rel_diff > SELFTEST_REL_TOL:
            raise SystemExit(f"SELFTEST FAIL (b): W={W} векторизация vs naive "
                             f"относит. разн {rel_diff:.3e} > {SELFTEST_REL_TOL}")
        if worst > G8_TOL:
            raise SystemExit(f"SELFTEST FAIL (b): W={W} G8′ worst={worst}")

    # (c) нулевой ряд: C ≡ 0, без NaN/inf
    xc = np.zeros((32, 3))
    sc = smooth_ma(xc, 4)
    rc = xc - sc
    stc = pair_stats(xc, sc, rc, kmax=5)
    vals = [v[f] for v in stc.values() for f in ("R", "R_s", "R_r", "C",
                                                 "C_dot", "C_cos")]
    if any(not np.isfinite(v) for v in vals) or max(abs(v) for v in vals) > 0.0:
        raise SystemExit(f"SELFTEST FAIL (c): нулевой ряд дал NaN/inf или C≠0: "
                         f"{vals[:4]}…")
    logline(f"(c) zero: max|статистика|={max(abs(v) for v in vals):.3e} — OK")
    logline("== self-test PASS ==")


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------
def load_docs():
    import numpy as np
    meta = json.load(open(NPZ_META))
    dom = {n: meta[n]["dom"] for n in meta}
    names = sorted(meta, key=lambda n: (
        ["wiki", "math", "code", "chat"].index(dom[n]),
        int(n.rsplit("_", 1)[-1])))
    z = np.load(NPZ)  # чисто числовые массивы, allow_pickle не нужен (ревью R1 F4)
    docs = {}
    for n in names:
        u = np.asarray(z[f"{n}_L23_u"], dtype=np.float64)
        # known-answer (TZ v1.6 §4.5: «T = 384 строк; 64 дока»): ревью R1 F2 —
        # без этого сдвиг T двигал бы R(0) в знаменателе G8′ молча.
        if u.shape != (384, 1024):
            raise SystemExit(f"STOP: {n} shape {u.shape} != (384, 1024) "
                             f"(TZ v1.6: T=384, D=1024)")
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        docs[n] = u
    return names, dom, docs


def loopy_pool(names):
    """loopy-функция ДОСЛОВНО из A5 (exp64_A5_thread.py:28) + пул ok."""
    t25 = json.load(open(T25))
    def loopy(n):
        return bool(max(t25["curves_k1_96"]["real"][n][1:]) > 0.95) \
            or n in ("wiki_0", "wiki_4")
    ok = [n for n in names if not loopy(n)]
    logline(f"pool: all={len(names)}, ok(non-loopy)={len(ok)}, "
            f"loopy={len(names) - len(ok)}")
    return ok


# ---------------------------------------------------------------------------
# trackio
# ---------------------------------------------------------------------------
_TR = {"tr": None, "t0": None, "active": False}


def init_trackio(t0):
    try:
        import trackio
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без трекинга")
        return None
    try:
        trackio.init(project="prism", name="expT4_1cross_r2",
                     config=dict(device="cpu", model="none(disk-only)",
                                 log=LOG,
                                 md5=hashlib.md5(open(LOG, "rb").read()
                                                  ).hexdigest()
                                 if os.path.exists(LOG) else "",
                                 revision="r2",
                                 script_sha=sha256_file(__file__),
                                 seed=SEED,
                                 machine=MACHINE,
                                 machine_subrevision=MACHINE_SUBREVISION,
                                 npz_sha256=NPZ_SHA,
                                 started_at=datetime.now(timezone.utc).isoformat()))
        _TR["tr"] = trackio
        _TR["active"] = True
        _TR["t0"] = t0
        trackio.log({"stage": "start", "stage_s": 0.0}, step=0)
        return trackio
    except Exception as e:  # noqa: BLE001
        logline(f"trackio: init упал ({e}) — прогон без трекинга")
        return None


def tstage(name):
    if not _TR["active"]:
        return
    try:
        _TR["tr"].log({"stage": name, "stage_s": round(time.time() - _TR["t0"], 1)},
                      step=int(time.time() - _TR["t0"]))
    except Exception:  # noqa: BLE001
        pass


def finish_trackio(status):
    if not _TR["active"]:
        return
    try:
        tr, t0 = _TR["tr"], _TR["t0"]
        dur = time.time() - t0
        tr.log({"status": status, "finished_at": datetime.now(timezone.utc).isoformat(),
                "duration_s": round(dur, 1)}, step=int(dur))
        tr.finish()
        _TR["active"] = False
    except Exception:  # noqa: BLE001
        pass


def _crash_handler():
    if _TR["active"]:
        logline("!! прогон оборван до финиша — trackio status=crash")
        finish_trackio("crash")


atexit.register(_crash_handler)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logline(f"=== T4.1-1 cross-член C_dot/C_cos start "
            f"{datetime.now(timezone.utc).isoformat()} machine={MACHINE} ===")
    init_trackio(t0)

    check_pins()
    tstage("pins")
    smooth_ma = splin_smooth_ma()
    logline("smooth_ma: AST-сплайн из exp64_A5_thread.py (G1′ OK)")
    tstage("splin")

    selftest(smooth_ma)
    tstage("selftest")

    import numpy as np
    names, dom, docs = load_docs()
    tstage("load")
    ok = loopy_pool(names)
    # Пре-рег (TZ v1.6 §4.5) фиксирует ok-пул = 36 доков; входы sha-пинены ⇒
    # размер пула — known answer. Расхождение = ошибка транскрипции loopy().
    if len(ok) != 36:
        raise SystemExit(f"STOP: ok-пул = {len(ok)} ≠ 36 (пре-рег TZ v1.6 §4.5; "
                         f"входы sha-пинены — проверить loopy-функцию)")

    per_doc = {}
    g8_worst_overall = 0.0
    for n in names:
        u = docs[n]
        row = {"dom": dom[n]}
        for W in W_LIST:
            s = smooth_ma(u, W)
            r = u - s
            st = pair_stats(u, s, r, kmax=KMAX)
            worst, rel = g8_prime(u, s, r, st)
            g8_worst_overall = max(g8_worst_overall, worst)
            row[f"W{W}"] = {
                "C_dot": [float(st[k]["C_dot"]) for k in range(1, KMAX + 1)],
                "C_cos": [float(st[k]["C_cos"]) for k in range(1, KMAX + 1)],
                "C_sum": [float(st[k]["C"]) for k in range(1, KMAX + 1)],
                "g8_rel": [float(rel[k]) for k in range(1, KMAX + 1)],
            }
        per_doc[n] = row
    logline(f"G8′: max относительная невязка по всем (doc,k,W) = "
            f"{g8_worst_overall:.3e} (tol {G8_TOL})")
    if g8_worst_overall >= G8_TOL:
        raise SystemExit(f"STOP G8′: невязка {g8_worst_overall:.3e} >= {G8_TOL} — "
                         f"баг счёта")
    tstage("per_doc")

    def pool_median(pool):
        agg = {}
        for W in W_LIST:
            m_cdot = [float(np.median([per_doc[n][f"W{W}"]["C_dot"][k - 1]
                                       for n in pool]))
                      for k in range(1, KMAX + 1)]
            m_ccos = [float(np.median([per_doc[n][f"W{W}"]["C_cos"][k - 1]
                                       for n in pool]))
                      for k in range(1, KMAX + 1)]
            agg[f"W{W}"] = dict(n_docs=len(pool),
                                C_dot_median=[round(x, 6) for x in m_cdot],
                                C_cos_median=[round(x, 6) for x in m_ccos])
        return agg

    summary = dict(full64=pool_median(names), ok36=pool_median(ok))
    logline("summary: C_dot_median W16 k=1..8 (ok pool): "
            f"{[summary['ok36']['W16']['C_dot_median'][i] for i in range(8)]}")
    logline("summary: C_dot_median W4  k=1..8 (ok pool): "
            f"{[summary['ok36']['W4']['C_dot_median'][i] for i in range(8)]}")
    tstage("summary")

    meta = dict(
        experiment="T4.1-1", machine=MACHINE, machine_subrevision=MACHINE_SUBREVISION,
        tz="docs/TZ_add_4-8.md (v1.6, §4.5 T4.1-1)",
        mode="disk-only",
        script=os.path.abspath(__file__), script_sha=sha256_file(__file__),
        git_commit=os.popen("git rev-parse HEAD").read().strip(),
        pins=dict(npz_sha256=NPZ_SHA, t25_sha256=T25_SHA,
                  a5_script_sha256=A5_SCRIPT_SHA, a5_artifact_sha256=A5_ARTIFACT_SHA),
        definition=dict(object="u_unit L23 (row-renorm)", split="smooth_ma(W) "
                         "AST-splined from exp64_A5_thread.py",
                        k_range="1..24", k_max=KMAX, W_list=W_LIST,
                        k_primary=[k for k in range(1, KMAX + 1)
                                   if k not in W_LIST],
                        k_descriptor=sorted(set(W_LIST) &
                                             set(range(1, KMAX + 1))),
                        k_descriptor_note="k=W — особый MA-lag (TZ §4.4 п.8): "
                        "считается, публикуется как дескриптор, в исходы не входит",
                        C_dot="C(k,W)/(T-k)", C_cos="mean_t cos per pair"),
        g8_prime=dict(tol=G8_TOL, worst_relative_resid=float(g8_worst_overall),
                      status="pass"),
        pool=dict(all=len(names), ok=len(ok),
                  loopy_count=len(names) - len(ok)),
        started_at=datetime.now(timezone.utc).isoformat(),
        finished_at=None, wall_s=None, status="ok", done_marker="T4_1_CROSS_DONE",
    )
    art = dict(meta=meta, summary=summary, per_doc=per_doc)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    meta["wall_s"] = round(time.time() - t0, 1)

    from prism.infra.artifact_io import dump_json_atomic
    dump_json_atomic(art, OUT)
    logline(f"артефакт: {OUT} (sha256 {sha256_file(OUT)[:16]}…)")
    _log.write_to(LOG)
    logline("T4_1_CROSS_DONE")
    finish_trackio("ok")


if __name__ == "__main__":
    main()
