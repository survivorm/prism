#!/usr/bin/env python3
"""AT2f — «слабо-сейчас / сильно-потом»: подпространство, а не направление.

ТЗ: docs/dynamic/TZ_AT2f_subspace.md (r2 + §10 r2a — уточнения реализации до прогона).
Машина: at2f r2a. Стадии: A (ID) -> B (SUB) -> C (CAUSAL) -> D (ADDR); STOP после A при
NOT_IDENTIFIABLE (ТЗ §3-A).

Почему так: AT2e r6.7 идентифицировал НАПРАВЛЕНИЕ v*, но при зазоре λ₁−λ₂ ≈ 0.9 % σ₁
собственный вектор статистически не определён (cos между двумя подъёмами 0.002–0.299).
AT2f меняет объект на ПОДПРОСТРАНСТВО Π_r пучка (O, C_t + εG) и проверяет его
идентифицируемость ДО любых утверждений о переносе.

Механика (та же, что AT2e, скопирована осознанно — импорт at2e_t4_main запускает
T4-bootstrap с pip install):
  патч выхода слоя L в позиции t: h_t <- h_t + a·v (hook), центральные разности;
  q_s(v) = ‖P_s J_s v‖², P_s = diag(p_s) − p_s p_sᵀ;
  C_t = Gram(J_t) в базисе B₀, O = Σ_{k∈K1} Gram(J_{t+k}).

Режимы:
  AT2F_SMOKE=1   — 2 клетки, стадии A+B (механика/гейты, не вердикты);
  (без флагов)   — main: 16 клеток.

Число форвардов main: A 16×65 + C 16×8 + D 8×3 ≈ 1200 (замер: 4.1 с/форвард CPU => ~85 мин).
"""
from __future__ import annotations

import sys

sys.modules["fla"] = None  # инвариант AT2e: fla 0.5.x CUDA-only; guard ДО импортов

import os  # noqa: E402
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import atexit  # noqa: E402
import base64  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(6)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.environ.get("AT2F_MODEL_DIR", "/data/Qwen/Qwen3.5-0.8B")
POOL = os.environ.get("AT2F_POOL", "/data/prism_kernels/exp27b/results/exp27b_pool_ids_L23.pt")
POOL_SHA = "ded634f7d16cf33a9bb565de5cbc3faa288cfc90b15cdfa3e42365695fec4e03"
REF_AT2E = os.path.join(ROOT, "results/kaggle_out/at2e-t4-main/results/AT2e/at2e_s1_r6_7.json")
REF_MANIFEST = os.path.join(ROOT, "results/kaggle_out/at2e-t4-main/results/AT2e/at2e_s1_r6_7.manifest.json")
PREREG = "docs/dynamic/TZ_AT2f_subspace.md"

RESULTS = os.path.join(ROOT, "results", "AT2f")
SMOKE = os.environ.get("AT2F_SMOKE", "0") == "1"
RUN_NAME = os.environ.get("AT2F_RUN", "at2f_smoke_r2a" if SMOKE else "at2f_r2a")
OUT = os.path.join(RESULTS, "at2f_smoke.json" if SMOKE else "at2f_r2.json")
MACHINE = "at2f"
MACHINE_SUBREV = "r2a"

# ---- пре-рег константы (ТЗ §3, §5; §10 r2a — уточнения реализации) ----
D = 1024
S_LEN = 128
H = 8
LAYERS = (11, 12)          # L11 full_attention -> ADDR; L12 GDN -> report-only
T_POS = (32, 96)
DOCS = ("wiki", "math", "code", "chat")
K1 = (1, 2)                # O = O_1 + O_2 (канон AT2e)
K_FUT = (1, 2, 4, 8)       # окно будущего для CAUSAL
K_NEED = (0, 1, 2, 4, 5, 6, 8)   # какие k обязаны сохраняться из probe-батча
R_GRID = (16, 32)
EPS_REL = (1e-6, 1e-4, 1e-2, 1.0)
A_REL = (3e-4, 1e-3)       # объявленные амплитуды патча
A_PROBE_REL = 1e-3         # амплитуда B₀-батча (как a_hi в AT2e: лучший SNR при линейности)
N_NULL_SUB = 200           # случайных r-мерных подпространств в R^D (SUB/TRANSPORT)
N_NULL_PERM = 200          # перестановок будущего окна (CAUSAL) / позиций внимания (ADDR)
SEED_NULL = 1234
N_RANDOM_CTRL = 64         # кандидатов v_ctrl для попадания в band по q_t
ALPHA = 0.05
HOLM_FAMILY = ("SUB", "CAUSAL", "ADDR")   # ID — гейт с калиброванными порогами, не тест (§10.3)
CALIB_R = 16               # калибровка порогов при r = 16 (первичный r сетки)
CALIB_SEP = (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
CALIB_NOISE = (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0)
CALIB_N = 40
CALIB_SEED = 77
RECOVERY_DEG = 15.0        # «восстановлено»: θ₁ ≤ 15° между оценкой и истиной
RECOVERY_TARGET = 0.80
N_NULL_ID = 400            # «нет подпространства» — для FPR гейта ID

_LOG: list[str] = []
_T0 = time.time()
_TRACK = None


def logline(s: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - _T0:.0f}s] {s}"
    print(line, flush=True)
    _LOG.append(line)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_vec(v) -> str:
    """sha256 f64 вектора/массива (конвенция AT2e: sha_vec)."""
    return hashlib.sha256(np.asarray(v, dtype=np.float64).tobytes()).hexdigest()


def _f(x):
    """float() c None-пропуском и отсечением не-finite (json.dump allow_nan=False)."""
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _san(o):
    """Рекурсивная замена numpy-типов и не-finite -> None/float (артефакт != stdout)."""
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return _f(o)
    if isinstance(o, (np.integer, int)) and not isinstance(o, bool):
        return int(o)
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    return o


def dump_json(obj, path: str) -> None:
    """Атомарная запись (AGENTS: tools/artifact_io, allow_nan=False). sys.path[0] у скрипта
    из experiments/at2 — ROOT в путь добавляется явно, иначе `tools` не импортируется."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from tools.artifact_io import dump_json_atomic
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump_json_atomic(_san(obj), path)


# ============================================================ trackio (правило 7.2)
def trackio_start(cfg: dict):
    try:
        import trackio
        run = trackio.init(project="prism", name=RUN_NAME, config=cfg)
        run.log({"stage": "start", "stage_s": 0.0}, step=0)
        return run
    except Exception as e:                                    # noqa: BLE001
        logline(f"TRACKIO_UNAVAILABLE: {type(e).__name__}: {e}")
        return None


def tlog(metrics: dict, step: float | None = None):
    if _TRACK is None:
        return
    try:
        _TRACK.log(metrics, step=int(step if step is not None else time.time() - _T0))
    except Exception:                                          # noqa: BLE001
        pass


def trackio_finish(status: str):
    if _TRACK is None:
        return
    try:
        _TRACK.log({"status": status, "finished_at": datetime.now().isoformat(),
                    "duration_s": time.time() - _T0}, step=int(time.time() - _T0))
        import trackio
        trackio.finish()
    except Exception:                                          # noqa: BLE001
        pass


def _crash(status="crash"):
    try:
        trackio_finish(status)
    except Exception:                                          # noqa: BLE001
        pass


# ============================================================ модель и форварды
def load_model():
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32,
                                                 attn_implementation="eager")
    model.eval()
    model.requires_grad_(False)
    logline(f"model: {model.config.model_type}, layers={len(model.model.layers)}, "
            f"vocab={model.config.vocab_size}, {time.time() - t0:.1f}s")
    lt = getattr(model.config, "layer_types", None)
    if lt is not None:
        full = [i for i, x in enumerate(lt) if x == "full_attention"]
        logline(f"layer_types: full_attention = {full}")
    return model


def load_pool():
    pool = torch.load(POOL, map_location="cpu", weights_only=False)
    ids = {dom: torch.as_tensor(np.asarray(pool["ids"][dom][0], dtype=np.int64))
           for dom in DOCS}
    return pool, ids


class Fwd:
    """baseline + патч-форварды (механика AT2e: hook на выход слоя L, позиция t)."""

    def __init__(self, model, input_ids, mask):
        self.model = model
        self.input_ids = input_ids
        self.mask = mask

    def baseline(self, need_hidden: bool = True):
        with torch.no_grad():
            out = self.model(input_ids=self.input_ids, attention_mask=self.mask,
                             output_hidden_states=need_hidden)
        z0 = out.logits[0]
        hs = {L: out.hidden_states[L + 1][0] for L in LAYERS} if need_hidden else {}
        return z0, hs

    def fwd(self, L_idx, t_pos, delta, want_attn: bool = False):
        def hook(_m, _i, o):
            if isinstance(o, (tuple, list)):
                out = list(o)
                out[0] = out[0].clone()
                out[0][:, t_pos, :] = out[0][:, t_pos, :] + delta
                return tuple(out)
            oo = o.clone()
            oo[:, t_pos, :] = oo[:, t_pos, :] + delta
            return oo

        h = self.model.model.layers[L_idx].register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = self.model(input_ids=self.input_ids, attention_mask=self.mask,
                                 output_attentions=want_attn)
        finally:
            h.remove()
        if want_attn:
            return out.logits[0], out.attentions
        return out.logits[0]

    def probe(self, L_idx, t_pos, v, a, pwin):
        """Центральные разности: dz_k = (z⁺_{t+k} − z⁻_{t+k})/2, q_k = dz^T P dz.
        В v — np f32 unit-направление, амплитуда a (относительная: a = ε·‖h‖)."""
        d = torch.as_tensor(np.asarray(a * v, dtype=np.float32))
        zp = self.fwd(L_idx, t_pos, d)
        zm = self.fwd(L_idx, t_pos, -d)
        out = {}
        for k in K_NEED:
            s = t_pos + k
            dz = (zp[s].double().cpu().numpy() - zm[s].double().cpu().numpy()) / 2.0
            p = pwin[k]
            q = max(0.0, float(p @ (dz * dz) - (p @ dz) ** 2))
            out[k] = {"dz": dz.astype(np.float32), "q": q}
        return out


# ============================================================ матрицы пучка
def matrices_from_Z(Z, pwin, a):
    """Z[k] = (32, V) dz; C = Z_0 P Z_0ᵀ/a², O = Σ_{k∈K1} Z_k P Z_kᵀ/a².
    Умножение: (Z P) Zᵀ, P = diag(p) − p pᵀ (P не идемпотентен — проверено в AT2e)."""
    C = np.zeros((Z[0].shape[0], Z[0].shape[0]))
    Om = np.zeros_like(C)
    for k in K_NEED:
        if k not in (0,) + K1:
            continue
        Zk = Z[k].astype(np.float64)
        p = pwin[k]
        A = Zk * p - (Zk @ p)[:, None] * p
        M = (A @ Zk.T) / (a * a)
        if k == 0:
            C = M
        else:
            Om = Om + M
    return (C + C.T) / 2.0, (Om + Om.T) / 2.0


def _sym_transform(C, G):
    """M = L^{-1} C L^{-T}, L = chol(G): собственные значения = корни C x = λ G x."""
    Lc = np.linalg.cholesky(G + 1e-12 * np.eye(G.shape[0]))
    M = np.linalg.solve(Lc, C @ np.linalg.inv(Lc.T))
    return Lc, (M + M.T) / 2.0


def pencil(Om, C, G, eps):
    """Обобщённая задача (O, C + εG): собственные числа по убыванию и векторы в
    КООРДИНАТАХ B₀ (столбец j = координаты j-го собственного вектора)."""
    Lc, M = _sym_transform(Om, C + eps * G)
    w, U = np.linalg.eigh(M)                    # по возрастанию
    order = np.argsort(w)[::-1]
    w = w[order]
    U = U[:, order]
    X = np.linalg.solve(Lc.T, U)                # (32, 32) координаты: v = x @ B0
    return w, X


def gap_at(w, r):
    """gap_pencil для ПОДПРОСТРАНСТВА размерности r (ТЗ §3-A в редакции §10.1):
    (λ_r − λ_{r+1})/λ_r — различимость r-й границы. Для r = 32 зазора нет
    (Π_r = всё пространство) => None, r = 32 публикуется описательно, в гейт ID не входит.
    Исходное определение ТЗ (λ₁−λ₂)/λ₁ при r = 16 измеряет различимость ОДНОГО
    направления внутри найденного подпространства, а не самого подпространства."""
    w = np.asarray(w, dtype=np.float64)
    if r >= w.size or w[r - 1] <= 0:
        return None
    return float((w[r - 1] - w[r]) / w[r - 1])


def eps0_of(C, G):
    """ε₀ = λ_max(G^{-1/2} C G^{-1/2})."""
    w = np.linalg.eigvalsh(_sym_transform(C, G)[1])
    return float(max(w.max(), 0.0))


def qhat(x, C, G):
    """q_t на единичной амплитуде: xᵀCx / xᵀGx (нормировка ‖v‖ = 1)."""
    return float((x @ C @ x) / (x @ G @ x))


def span_angle_deg(A, B):
    """Наибольший главный угол между span(столбцов A) и span(столбцов B) в R^D."""
    Qa = np.linalg.qr(A)[0]
    Qb = np.linalg.qr(B)[0]
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(s.min(), -1.0, 1.0))))


def principal_angle_deg(Xa, Xb, B0):
    """Главный угол между подпространствами, заданными КООРДИНАТАМИ в базисе B0."""
    return span_angle_deg(B0.T @ Xa, B0.T @ Xb)


def orth_basis(M):
    """Ортонормированный базис span(столбцов M) в R^D (D, k)."""
    Q, R = np.linalg.qr(M)
    keep = np.abs(np.diag(R)) > 1e-10 * max(1.0, np.abs(R).max())
    return Q[:, keep]


# ============================================================ калибровка на синтетике
def _synth_pair(rng, r, sep, noise, V):
    """Синтетическая пара (C, O) в координатах с базисом V (ортогональный 32×32):
    истинное r-мерное подпространство = первые r столбцов V.
    C = V diag(c) Vᵀ: c = 1/(1+sep) ВНУТРИ истинного (канон T2.2: слабое = малое q_t),
    c = 1 снаружи; O = V diag(o) Vᵀ: o = 1+sep внутри, 0 снаружи (сильное будущее).
    Шум — PSD той же шкалы (иначе C+εG теряет положительную определённость)."""
    n = V.shape[0]
    c = np.ones(n)
    c[:r] = 1.0 / (1.0 + sep)
    o = np.zeros(n)
    o[:r] = 1.0 + sep
    C = (V * c) @ V.T
    Om = (V * o) @ V.T

    def psd_noise(scale):
        W = rng.standard_normal((n, n))
        N = W @ W.T / n
        return N * (scale / max(1e-12, float(np.linalg.eigvalsh(N).max())))

    C = C + psd_noise(noise)
    Om = Om + psd_noise(noise)
    return (C + C.T) / 2.0, (Om + Om.T) / 2.0


def calibrate(r: int = CALIB_R, n: int = CALIB_N, seed: int = CALIB_SEED) -> dict:
    """Калибровка порогов гейта ID (ТЗ §3-A, §10.4) — до прогона, на синтетике.

    Синтетика повторяет процедуру буквально: два независимых «фолда» (свои шумы) с
    ОДНИМ вложенным r-мерным подпространством; на фолде A — gap_pencil и восстановление
    θ₁(Π_r, истина) ≤ 15°, между A и B — θ₁ (та же статистика, что в гейте ID).

    Правило выбора порогов (детерминированное, без круглых чисел):
      1) для каждого узла шума `noise` из сетки: `g80(noise)` = НАИМЕНЬШАЯ медиана
         gap_pencil среди узлов (по sep) с долей восстановления ≥ 0.80;
         `null_p95(noise)` = p95 gap в том же узле БЕЗ вложенного подпространства (sep=0);
      2) рабочий шум = наибольший `noise`, где g80(noise) > null_p95(noise);
      3) gap_min = g80(рабочий шум), theta_max = p90 θ₁(A,B) в узле, давшем g80;
      4) FPR гейта в рабочем шуме публикуется (доля null-петель с gap ≥ gap_min).
    Круглых чисел нет: оба порога — измеренные квантили.
    """
    rng = np.random.RandomState(seed)
    B0 = np.linalg.qr(rng.standard_normal((D, 32)))[0].T.copy()
    G = B0 @ B0.T

    def one(sep, noise):
        V = np.linalg.qr(rng.standard_normal((32, 32)))[0]
        Xt = V[:, :r]                      # истинное подпространство — ОДНО для обоих фолдов
        Ca, Oa = _synth_pair(rng, r, sep, noise, V)
        Cb, Ob = _synth_pair(rng, r, sep, noise, V)
        eps = 1e-2 * eps0_of(Ca, G)
        wa, Xa = pencil(Oa, Ca, G, eps)
        wb, Xb = pencil(Ob, Cb, G, eps)
        gap = gap_at(wa, r) or 0.0
        return (gap, principal_angle_deg(Xa[:, :r], Xt, B0),
                principal_angle_deg(Xa[:, :r], Xb[:, :r], B0))

    grid = []
    for sep in CALIB_SEP:
        for noise in CALIB_NOISE:
            rows = [one(sep, noise) for _ in range(n)]
            grid.append({"sep": sep, "noise": noise,
                         "recovery": float(np.mean([x[1] <= RECOVERY_DEG for x in rows])),
                         "gap_med": float(np.median([x[0] for x in rows])),
                         "gap_p90": float(np.percentile([x[0] for x in rows], 90)),
                         "ang_ab_p90": float(np.percentile([x[2] for x in rows], 90))})
    null = {}
    for noise in CALIB_NOISE:
        gs = [one(0.0, noise)[0] for _ in range(N_NULL_ID)]
        null[noise] = {"p95": float(np.percentile(gs, 95)),
                       "frac_ge": None, "gaps": gs}
    per_noise = []
    for noise in CALIB_NOISE:
        nodes = [g for g in grid if g["noise"] == noise and g["recovery"] >= RECOVERY_TARGET]
        if not nodes:
            per_noise.append({"noise": noise, "g80": None, "null_p95": null[noise]["p95"],
                              "separable": False})
            continue
        best = min(nodes, key=lambda g: g["gap_med"])       # самый свободный узел с 80 %
        per_noise.append({"noise": noise, "g80": best["gap_med"],
                          "sep_at_g80": best["sep"], "ang_ab_p90": best["ang_ab_p90"],
                          "null_p95": null[noise]["p95"],
                          "separable": bool(best["gap_med"] > null[noise]["p95"])})
    sep_ok = [x for x in per_noise if x["separable"]]
    if not sep_ok:
        return {"ok": False, "grid": grid, "per_noise": per_noise,
                "reason": ("ни на одном шумовом узле g80 не превзошёл p95 нуля — "
                           "порог ID не калибруется (гейт NOT_TESTABLE, публикуется)")}
    pick = max(sep_ok, key=lambda x: x["noise"])
    gap_min = pick["g80"]
    theta_max = pick["ang_ab_p90"]
    fpr = float(np.mean([g >= gap_min for g in null[pick["noise"]]["gaps"]]))
    return {"ok": True, "r": r, "n_per_point": n, "seed": seed,
            "recovery_target": RECOVERY_TARGET, "recovery_deg": RECOVERY_DEG,
            "gap_min": float(gap_min), "theta_max_deg": float(theta_max),
            "operating_noise": pick["noise"], "sep_at_g80": pick["sep_at_g80"],
            "null_p95_at_operating_noise": pick["null_p95"],
            "fpr_null_frac_gap_ge": fpr,
            "per_noise": per_noise, "grid": grid,
            "rule": ("g80(noise) = минимальная медиана gap_pencil среди узлов с восстановлением "
                     "≥ 0.80; рабочий шум = наибольший, где g80 > p95(null); gap_min = g80 там, "
                     "theta_max = p90 θ₁(A,B) в узле g80; FPR публикуется; сетка sep×noise, "
                     "n=40, seed=77")}


# ============================================================ статистика
def auc_perm_p(obs: float, null: np.ndarray) -> float:
    """Односторонний MC-p: P(null ≥ obs) с псевдо-отсчётом (как в AT0_15)."""
    null = np.asarray(null, dtype=np.float64)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def binom_p(k: int, n: int, p0: float = ALPHA) -> float:
    """P(X ≥ k) при X ~ Bin(n, p0) — хвост по z-шкале (n ≤ 8, точная сумма)."""
    from math import comb
    if n == 0:
        return 1.0
    return float(sum(comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(k, n + 1)))


def holm(pvals: dict, family, alpha: float = ALPHA) -> dict:
    """Хольм по объявленному семейству; возвращает {name: (p, reject)}."""
    items = [(k, pvals[k]) for k in family if pvals.get(k) is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, alive = {}, True
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        rej = bool(alive and p <= thr)     # Хольм отклоняет префикс: после первого
        alive = alive and rej              # неотклонения остальные не отклоняются
        out[k] = {"p": p, "thr": thr, "reject": rej}
    for k in family:
        out.setdefault(k, {"p": None, "thr": None, "reject": False})
    return out


# ============================================================ клетка: стадия A (ID)
def decode_b0(cell_ref) -> np.ndarray:
    b = np.frombuffer(base64.b64decode(cell_ref["b0"]["vecs_b64"]), dtype=np.float32).reshape(32, D)
    assert sha_vec(b.ravel()) == cell_ref["b0"]["sha256"], "b0 sha mismatch (ТЗ §8)"
    return b.astype(np.float64)


def floor_at(cell_ref, a) -> dict:
    """floor_t в единицах объявленной амплитуды: q ∝ a². AT2e измерял floor при
    a_floor = 1e-9·‖h‖ (поле floor.at_t.a_floor) => floor_t(a) = measured·(a/a_floor)².
    `used` — значение при амплитуде проб (a = 1e-3·‖h‖); обе нормировки публикуются."""
    ft = cell_ref["floor"]["at_t"]
    out = {"measured": _f(ft["measured"]), "a_floor": _f(ft["a_floor"]),
           "used": _f(ft["measured"] * (a / ft["a_floor"]) ** 2)}
    for rel in A_REL:
        out[f"at_a_rel_{rel:g}"] = _f(ft["measured"] * (rel * cell_ref["hnorm"] / ft["a_floor"]) ** 2)
    return out


def probe_batch(fwd, L, t, B0, a, pwin) -> dict:
    """B₀-батч: 32 направления × 2 форварда (центральные разности). Z[k] — (32, V),
    V = словарь (248320), а не размерность h (1024) — ошибка ловилась смоуком."""
    Z, q = None, {k: np.zeros(32) for k in K_NEED}
    for j in range(32):
        pr = fwd.probe(L, t, B0[j], a, pwin)
        if Z is None:
            Z = {k: np.zeros((32, pr[k]["dz"].size), dtype=np.float32) for k in K_NEED}
        for k in K_NEED:
            Z[k][j] = pr[k]["dz"]
            q[k][j] = pr[k]["q"]
    return {"Z": Z, "q": q, "pwin": pwin}


def _gram(Zk, p, a) -> np.ndarray:
    Z64 = Zk.astype(np.float64)
    A = Z64 * p - (Z64 @ p)[:, None] * p
    M = (A @ Z64.T) / (a * a)
    return (M + M.T) / 2.0


def stage_A_cell(cell_ref, pb, B0, G, a, floor_t, calib, seed) -> dict:
    """ID: пучок (O, C + εG) на двух фолдах, зазор на r-й границе, главный угол A↔B,
    инвариантность по масштабу и базису. Фолды (§10.2): A = позиция t (C_0, O_1+O_2),
    B = позиция t+4 (C_4, O_5+O_6) — две половины окна проб, 0 доп. форвардов."""
    Z, q = pb["Z"], pb["q"]
    p = {k: pb["pwin"][k] for k in K_NEED}
    CA = _gram(Z[0], p[0], a)
    OA = _gram(Z[1], p[1], a) + _gram(Z[2], p[2], a)
    CB = _gram(Z[4], p[4], a)
    OB = _gram(Z[5], p[5], a) + _gram(Z[6], p[6], a)
    eps0 = eps0_of(CA, G)
    grid = []
    for eps_rel in EPS_REL:
        eps = eps_rel * eps0
        for r in R_GRID:
            wA, XA = pencil(OA, CA, G, eps)
            wB, XB = pencil(OB, CB, G, eps)
            gap = gap_at(wA, r)
            ang = (principal_angle_deg(XA[:, :r], XB[:, :r], B0) if r < 32 else None)
            grid.append({"eps_rel": eps_rel, "eps": _f(eps), "r": r,
                         "gap_pencil": _f(gap), "theta_ab_deg": _f(ang),
                         "lam_top3": [_f(x) for x in wA[:3]],
                         "lam_boundary": ([_f(wA[r - 1]), _f(wA[r])] if r < 32 else None)})
    cand = [g for g in grid if g["gap_pencil"] is not None]
    if not cand:
        return {"status": "NOT_TESTABLE", "reason": "в сетке (ε, r) нет r < 32", "grid": grid}
    # пре-рег отбор: максимальный зазор на фолде A (единственный критерий), §10.2
    best = max(cand, key=lambda g: (g["gap_pencil"], -g["eps_rel"], -g["r"]))
    r, eps = best["r"], best["eps"]
    wA, XA = pencil(OA, CA, G, eps)
    wB, XB = pencil(OB, CB, G, eps)
    # инвариантность (ТЗ §3-A): масштаб и замена базиса
    inv = {}
    for c in (1e-3, 1.0, 1e3):
        w_s, _ = pencil(OA * c, CA * c, G, eps * c)
        inv[f"scale_{c:g}"] = _f(gap_at(w_s, r))
    rng = np.random.RandomState(seed)
    S = rng.standard_normal((32, 32)) + 2.0 * np.eye(32)
    w_b, X_b = pencil(S.T @ OA @ S, S.T @ CA @ S, S.T @ G @ S, eps)
    inv["basis_gap"] = _f(gap_at(w_b, r))
    # физический span: span(B0ᵀX) и span((SᵀB0)ᵀ X_b) обязаны совпасть (инвариантность)
    inv["basis_theta_deg"] = _f(span_angle_deg(B0.T @ XA[:, :r], (S.T @ B0).T @ X_b[:, :r]))
    inv_ok = bool(all(v is not None and abs(v - best["gap_pencil"]) <= 1e-6 * max(1.0, abs(v))
                      for k, v in inv.items() if k.startswith("scale")))
    inv_ok = bool(inv_ok and inv["basis_gap"] is not None
                  and abs(inv["basis_gap"] - best["gap_pencil"]) <= 1e-6 * max(1.0, best["gap_pencil"]))
    # W_ε = Π_r ∩ null_ε(C): координаты топ-r, у которых q_t ≤ floor_t (в единицах a²)
    qs = np.array([qhat(XA[:, j], CA, G) for j in range(r)])
    q_abs = a * a * qs                     # q_t при объявленной амплитуде a
    in_null = q_abs <= floor_t["used"]
    W_idx = [int(j) for j in range(r) if in_null[j]]
    verdict = "IDENTIFIABLE"
    if not calib.get("ok"):
        verdict = "NOT_TESTABLE"
    elif best["gap_pencil"] < calib["gap_min"]:
        verdict = "NOT_IDENTIFIABLE"
    elif best["theta_ab_deg"] is None or best["theta_ab_deg"] > calib["theta_max_deg"]:
        verdict = "NOT_IDENTIFIABLE"
    elif not inv_ok:
        verdict = "NOT_TESTABLE"
    return {"status": "ok", "grid": grid, "eps0": _f(eps0), "r": r, "eps": _f(eps),
            "eps_over_a": _f(eps / a) if a else None, "a": _f(a),
            "floor_t": floor_t, "gap_pencil": best["gap_pencil"],
            "theta_ab_deg": best["theta_ab_deg"], "lam": [_f(x) for x in wA],
            "lam_fold_b": [_f(x) for x in wB],
            "invariance": dict(inv, ok=inv_ok),
            "q_t_hat_top_r": [_f(x) for x in qs], "q_t_abs_top_r": [_f(x) for x in q_abs],
            "W_eps_idx": W_idx, "n_W_eps": len(W_idx), "W_eps_empty": len(W_idx) == 0,
            "q_t_b0_by_class": {"top_pca": [_f(x) for x in q[0][:8]],
                                "sample_null_space": [_f(x) for x in q[0][8:16]],
                                "gqr": [_f(x) for x in q[0][16:]]},
            "C_t": CA.tolist(), "O_t": OA.tolist(), "C_fold_b": CB.tolist(),
            "O_fold_b": OB.tolist(),
            "X_coords_top32": XA.tolist(),   # (32,32): Позволяет disk-реанализ SUB/CAUSAL
            "verdict": verdict}


# ============================================================ стадия B (SUB)
def frac_in(Q, u, nu) -> float:
    """Доля энергии u внутри span(столбцов Q): ‖Qᵀu‖²/‖u‖² — ОДНА функция для
    наблюдаемой стороны и для всех нулей (само-аудит п.1)."""
    return float(np.sum((Q.T @ u) ** 2) / nu)


def stage_B_cell(W_idx, X, r: int, B0: np.ndarray, dh: np.ndarray,
                 seed: int, basis_B0: np.ndarray | None = None) -> dict:
    """f = ‖P_{W_ε} P_B Δh‖²/‖P_B Δh‖²; нуль — случайное r-мерное подпространство
    в R^D (НЕ внутри span(B₀): внутри при r=32 f≡1, при r=16 E[f]=0.5 — ТЗ §3-B MAJOR P3)."""
    Bb = B0 if basis_B0 is None else basis_B0
    Qb = orth_basis(Bb.T)                              # (D, k) базис span(B₀)
    u = Qb @ (Qb.T @ dh)
    nu = float(u @ u)
    nd = float(dh @ dh)
    out = {"dh_norm2": _f(nd), "P_B_dh_norm2": _f(nu),
           "denom_frac": _f(nu / nd) if nd > 0 else None}
    if nd <= 0 or nu <= 0:
        return dict(out, status="NOT_TESTABLE", reason="Δh_t = 0 или P_BΔh_t = 0")
    if nu < 0.1 * nd:                                  # гейт знаменателя (ТЗ §3-B)
        return dict(out, status="NOT_TESTABLE",
                    reason="‖P_B Δh_t‖² < 0.1·‖Δh_t‖² (гейт знаменателя)")

    f_obs = 0.0
    if W_idx:
        f_obs = frac_in(orth_basis(Bb.T @ X[:, W_idx]), u, nu)
    r_eff = max(1, len(W_idx)) if W_idx else r
    rng = np.random.RandomState(seed)
    f_null = np.empty(N_NULL_SUB)
    for b in range(N_NULL_SUB):
        Qr = np.linalg.qr(rng.standard_normal((D, r_eff)))[0]
        f_null[b] = frac_in(Qr, u, nu)
    # разложение энергии по классам B₀ (приборный артефакт, ТЗ §3-B P6)
    cls = {"top_pca": B0[:8], "sample_null_space": B0[8:16], "gqr": B0[16:]}
    energy = {}
    for name, rows in cls.items():
        energy[name] = _f(frac_in(orth_basis(rows.T), u, nu))
    out.update({"f": _f(f_obs), "f_null_p50": _f(np.percentile(f_null, 50)),
                "f_null_p99": _f(np.percentile(f_null, 99)),
                "f_null_spectrum": {"B": N_NULL_SUB, "mean": _f(f_null.mean()),
                                    "p95": _f(np.percentile(f_null, 95)),
                                    "p99": _f(np.percentile(f_null, 99))},
                "r_eff": r_eff,
                "ref_r_over_32": _f(r_eff / 32.0), "ref_r_over_D": _f(r_eff / D),
                "energy_by_class": energy,
                "p_perm": _f(auc_perm_p(f_obs, f_null)),
                "passes": bool(f_obs > np.percentile(f_null, 99))})
    return dict(out, status="ok")


def equal_class_control(pb, B0, dh, a, seed, floor_used) -> dict:
    """Равноклассовый контроль (ТЗ §3-B P6): базис только gqr (столбцы 16..31).
    r = 8: в 16-мерном базисе r = 16 зазора не имеет (Π_r = всё пространство),
    поэтому контроль идёт при r = 8 (уточнение §10.5)."""
    sub = B0[16:]
    Gs = sub @ sub.T
    Z, p = pb["Z"], pb["pwin"]
    Cs_all = _gram(Z[0], p[0], a)
    Os_all = _gram(Z[1], p[1], a) + _gram(Z[2], p[2], a)
    sl = np.arange(16, 32)
    Cs, Os = Cs_all[np.ix_(sl, sl)], Os_all[np.ix_(sl, sl)]
    eps0 = eps0_of(Cs, Gs)
    r = 8
    w, X = pencil(Os, Cs, Gs, 1e-2 * eps0)
    qs = np.array([qhat(X[:, j], Cs, Gs) for j in range(r)])
    W_idx = [int(j) for j in range(r) if (a * a) * qs[j] <= floor_used]
    res = stage_B_cell(W_idx, X, r, sub, dh, seed + 1, basis_B0=sub)
    return {"gap_pencil_r8": _f(gap_at(w, r)), "theta_ab_deg": None,
            "n_W_eps": len(W_idx), "f": res.get("f"), "f_null_p99": res.get("f_null_p99"),
            "passes": res.get("passes"), "status": res.get("status"),
            "reason": res.get("reason")}


# ============================================================ стадия C (CAUSAL)
def _unit_coords(x, B0):
    v = x @ B0
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def make_v_weak(st, B0) -> dict | None:
    """v_weak = топ-1 из W_ε = Π_r ∩ null_ε(C): минимальный q_t среди топ-r координат."""
    if not st["W_eps_idx"]:
        return None
    j = min(st["W_eps_idx"], key=lambda i: st["q_t_abs_top_r"][i])
    X = np.asarray(st["X_coords_top32"], dtype=np.float64)
    return {"j": int(j), "v": _unit_coords(X[:, j], B0),
            "q_t_abs": st["q_t_abs_top_r"][j]}


def make_v_ctrl(st, B0, G, eps, rng, n_try=N_RANDOM_CTRL, band_ln=0.5 * np.log(3.0)):
    """Контроль на множестве уровня q_t (ТЗ §3-C): y = (C+εG)^{-1/2} u, u ⊥ Π_r,
    |ln q_t(v_ctrl) − ln q_t(v_weak)| ≤ ½·ln 3; пустой band ⇒ None (NOT_TESTABLE)."""
    C = np.asarray(st["C_t"], dtype=np.float64)
    r = st["r"]
    X = np.asarray(st["X_coords_top32"], dtype=np.float64)[:, :r]
    w, U = np.linalg.eigh(C + eps * G)
    Mh = (U / np.sqrt(np.maximum(w, 1e-30))) @ U.T           # (C+εG)^{-1/2}
    q_weak = st["q_t_abs_top_r"][st["W_eps_idx"][0]]
    Qp = np.linalg.qr(X)[0]
    best, best_d = None, None
    for _ in range(n_try):
        u = rng.standard_normal(32)
        u = u - Qp @ (Qp.T @ u)                              # ⊥ Π_r в координатах
        if np.linalg.norm(u) < 1e-9:
            continue
        y = Mh @ u
        qv = qhat(y, C, G)
        if qv <= 0 or q_weak <= 0:
            continue
        d = abs(np.log(qv) - np.log(q_weak))
        if d <= band_ln and (best_d is None or d < best_d):
            best, best_d = {"q_over_G": _f(qv), "ln_band": _f(d), "y": y}, d
    if best is None:
        return None
    best["v"] = _unit_coords(best["y"], B0)
    return best


def stage_C_cell(fwd, L, t, hnorm, v_weak, v_ctrl, seed) -> dict:
    """Патч вдоль v_weak / v_ctrl при объявленных амплитудах a = ε_a·‖h‖; читаем
    s_s = ‖z⁺_s − z⁻_s‖/(2a) в t, t+k (k ∈ K_FUT) и в случайных позициях (позиционный нуль)."""
    rng = np.random.RandomState(4000 + seed)
    cand = list(range(t + H + 2, min(S_LEN, t + 60)))
    null_pos = sorted(rng.choice(cand, size=min(20, len(cand)), replace=False).tolist())
    positions = [t] + [t + k for k in K_FUT] + [int(p) for p in null_pos]
    out = {"null_positions": [int(p) for p in null_pos], "by_amp": {}}
    for a_rel in A_REL:
        a = a_rel * hnorm
        rec = {}
        for name, vv in (("v_weak", v_weak), ("v_ctrl", v_ctrl)):
            if vv is None:
                rec[name] = None
                continue
            d = torch.as_tensor(np.asarray(a * vv["v"], dtype=np.float32))
            zp = fwd.fwd(L, t, d)
            zm = fwd.fwd(L, t, -d)
            s = {}
            for pos in positions:
                diff = (zp[pos].double() - zm[pos].double()).numpy()
                s[pos] = float(np.linalg.norm(diff) / (2.0 * a))
            null_d = [s[p] - s[t] for p in null_pos]
            rec[name] = {"s_t": _f(s[t]),
                         "s_fut": {str(k): _f(s[t + k]) for k in K_FUT},
                         "delta_t1": _f(s[t + 1] - s[t]),
                         "null_p99_of_diff": _f(np.percentile(null_d, 99)),
                         "null_spectrum_diff": {"n": len(null_d), "p50": _f(np.percentile(null_d, 50)),
                                                "p95": _f(np.percentile(null_d, 95)),
                                                "p99": _f(np.percentile(null_d, 99))},
                         "passes": bool(abs(s[t]) <= 0.02
                                        and (s[t + 1] - s[t]) > np.percentile(null_d, 99))}
        out["by_amp"][f"{a_rel:g}"] = rec
    return out


# ============================================================ стадия D (ADDR)
def stage_D_cell(fwd, L, t, hnorm, v_weak, v_ctrl, seed) -> dict:
    """ADDR (ТЗ §3-D, уточнение §10.6): патч на ВХОД слоя L (выход L-1), внимание
    читается у слоя L — иначе внимание L не взаимодействует с патчем на выходе L.
    Доля внимания из t+k на t; отношение v_weak/v_ctrl; нуль — перестановка ключей
    (симметрично для обеих сторон: переставляем ключи в обоих attention-тензорах)."""
    if v_weak is None or v_ctrl is None:
        return {"status": "NOT_TESTABLE", "reason": "нет v_weak или v_ctrl"}
    a = A_REL[0] * hnorm
    att = {}
    for name, vv in (("v_weak", v_weak), ("v_ctrl", v_ctrl)):
        d = torch.as_tensor(np.asarray(a * vv["v"], dtype=np.float32))
        _z, aw = fwd.fwd(L - 1, t, d, want_attn=True)
        if aw is None or len(aw) <= L or aw[L] is None:
            return {"status": "NOT_TESTABLE", "reason": f"нет attention для слоя {L}"}
        att[name] = aw[L][0].double().numpy()               # (heads, q, k)
    qs = [t + k for k in K_FUT if t + k < att["v_ctrl"].shape[1]]
    if not qs:
        return {"status": "NOT_TESTABLE", "reason": "будущее окно вне длины attention"}
    shares = {k: float(np.mean([A[:, q, t].mean() for q in qs])) for k, A in att.items()}
    if shares["v_ctrl"] <= 0:
        return {"status": "NOT_TESTABLE", "reason": "доля внимания под контролем = 0"}
    ratio = shares["v_weak"] / shares["v_ctrl"]
    rng = np.random.RandomState(4000 + seed)
    null = []
    for _ in range(N_NULL_PERM):
        vals = {}
        for name, A in att.items():
            perm = rng.permutation(A.shape[2])
            vals[name] = float(np.mean([A[:, q, perm[t]].mean() for q in qs]))
        if vals["v_ctrl"] > 0:
            null.append(vals["v_weak"] / vals["v_ctrl"])
    if not null:
        return {"status": "NOT_TESTABLE", "reason": "нуль вырожден"}
    p99 = float(np.percentile(null, 99))
    return {"status": "ok", "share_weak": _f(shares["v_weak"]),
            "share_ctrl": _f(shares["v_ctrl"]), "ratio": _f(ratio),
            "null_p99_ratio": _f(p99),
            "null_spectrum": {"B": len(null), "p50": _f(np.percentile(null, 50)),
                              "p95": _f(np.percentile(null, 95)), "p99": _f(p99)},
            "passes": bool(ratio > p99)}


# ============================================================ вердикты
def decide(cells: list[dict], calib: dict) -> dict:
    """Машинные вердикты (ТЗ §2, §5; §10.3 — Holm по 3 тестируемым).
    Единица счёта — 8 независимых баз B₀ (уникальные sha); NOT_TESTABLE исключаются
    из числителя И знаменателя и перечисляются поимённо."""
    tested = [c for c in cells if c.get("id", {}).get("status") == "ok"]
    id_verdicts = {c["cell_id"]: c["id"].get("verdict") for c in tested}
    n_id = sum(1 for v in id_verdicts.values() if v == "IDENTIFIABLE")
    n_id_testable = sum(1 for v in id_verdicts.values() if v in ("IDENTIFIABLE", "NOT_IDENTIFIABLE"))
    out = {"ID": {"n_cells": len(tested), "n_testable": n_id_testable,
                  "n_identifiable": n_id,
                  "verdict": ("IDENTIFIABLE" if n_id_testable and n_id > n_id_testable / 2
                              else "NOT_IDENTIFIABLE" if n_id_testable else "NOT_TESTABLE"),
                  "per_cell": id_verdicts,
                  "gap_min": calib.get("gap_min"), "theta_max_deg": calib.get("theta_max_deg")}}
    if out["ID"]["verdict"] != "IDENTIFIABLE":
        out["STOP"] = ("стадия A не дала IDENTIFIABLE — по ТЗ §3-A стадии B–D не запускаются")
        return out
    # --- единицы счёта: уникальные базисы B₀
    bases = {}
    for c in tested:
        bases.setdefault(c["b0_sha256"], []).append(c["cell_id"])
    base_ids = sorted(bases)
    def per_base(key_filter):
        pos = 0
        detail = {}
        for b in base_ids:
            cs = [c for c in tested if c["b0_sha256"] == b]
            ok = any(key_filter(c) for c in cs)
            detail[b[:12]] = {"cells": bases[b], "positive": bool(ok)}
            pos += int(ok)
        return pos, detail
    # SUB
    _sub_cells = [c for c in tested if c.get("sub", {}).get("status") == "ok"
                 and c["sub"].get("equal_class_ok") is not None]
    sub_pos, sub_det = per_base(lambda c: c.get("sub", {}).get("passes") is True
                                and c["sub"].get("equal_class_ok") is True)
    n_sub = len(base_ids)
    p_sub = binom_p(sub_pos, n_sub)
    # CAUSAL
    caus_pos, caus_det = per_base(lambda c: c.get("causal", {}).get("passes") is True)
    p_caus = binom_p(caus_pos, n_sub)
    # ADDR (только L11)
    l11_bases = sorted({c["b0_sha256"] for c in tested if c["L"] == 11})
    addr_pos, addr_det = per_base(lambda c: c.get("addr", {}).get("passes") is True)
    p_addr = binom_p(addr_pos, len(l11_bases))
    holm_res = holm({ "SUB": p_sub, "CAUSAL": p_caus, "ADDR": p_addr}, HOLM_FAMILY)
    out["SUB"] = {"n_tested": n_sub, "n_positive_bases": sub_pos, "p": p_sub,
                  "verdict": ("MODEL_USES_WEAK_CONE"
                              if holm_res["SUB"]["reject"] and sub_pos >= 3
                              else "INSTRUMENT_ARTIFACT" if sub_pos > 0
                              else "MODEL_IGNORES_WEAK_CONE"),
                  "per_base": sub_det}
    out["CAUSAL"] = {"n_tested": n_sub, "n_positive_bases": caus_pos, "p": p_caus,
                     "verdict": ("CAUSAL_ASYM" if holm_res["CAUSAL"]["reject"] and caus_pos >= 3
                                 else "NO_CAUSAL"),
                     "per_base": caus_det}
    out["ADDR"] = {"n_tested": len(l11_bases), "n_positive_bases": addr_pos, "p": p_addr,
                   "verdict": ("ADDRESSABLE" if holm_res["ADDR"]["reject"] and addr_pos >= 3
                               else "NOT_ADDRESSABLE"),
                   "per_base": addr_det, "layer": 11}
    out["holm"] = holm_res
    out["SCRATCHPAD_SUBSPACE"] = bool(
        out["ID"]["verdict"] == "IDENTIFIABLE"
        and out["SUB"]["verdict"] == "MODEL_USES_WEAK_CONE"
        and out["CAUSAL"]["verdict"] == "CAUSAL_ASYM"
        and out["ADDR"]["verdict"] == "ADDRESSABLE")
    return out


# ============================================================ main
def main() -> int:
    global _TRACK
    os.makedirs(RESULTS, exist_ok=True)
    t_start = time.time()
    atexit.register(_crash)

    src = {"at2e_artifact": {"path": REF_AT2E, "sha256": sha256_file(REF_AT2E)},
           "at2e_manifest": ({"path": REF_MANIFEST, "sha256": sha256_file(REF_MANIFEST)}
                             if os.path.exists(REF_MANIFEST) else None),
           "pool": {"path": POOL, "sha256": sha256_file(POOL)},
           "prereg": {"path": os.path.join(ROOT, PREREG),
                      "sha256": sha256_file(os.path.join(ROOT, PREREG))}}
    assert src["pool"]["sha256"] == POOL_SHA, "pool sha mismatch (это не тот пул)"
    logline(f"at2e artifact sha={src['at2e_artifact']['sha256'][:12]} pool ok")
    ref = json.load(open(REF_AT2E))
    if src["at2e_manifest"]:
        man = json.load(open(REF_MANIFEST))
        artsha = man.get("artifact_sha")
        src["at2e_manifest"]["artifact_sha_matches"] = (
            None if artsha is None else bool(artsha == src["at2e_artifact"]["sha256"]))
        src["at2e_manifest"]["artifact_sha"] = artsha

    # ---- G4: калибровка порогов ДО прогона (ТЗ §3-A; §10.4)
    t0 = time.time()
    calib = calibrate()
    calib["t_s"] = _f(time.time() - t0)
    logline(f"калибровка: ok={calib.get('ok')} gap_min={calib.get('gap_min')} "
            f"theta_max={calib.get('theta_max_deg')} ({calib['t_s']:.0f}s)")
    gates = {"G_calib": {"ok": bool(calib.get("ok")), "summary": {
        k: calib.get(k) for k in ("gap_min", "theta_max_deg", "operating_noise",
                                  "fpr_null_frac_gap_ge", "recovery_target")}}}

    cfg = {"machine": MACHINE, "machine_subrevision": MACHINE_SUBREV, "device": "cpu",
           "model": MODEL_DIR, "revision": MACHINE_SUBREV, "seed": SEED_NULL,
           "script_sha": sha256_file(os.path.abspath(__file__)),
           "prereg_sha256": src["prereg"]["sha256"], "started_at": datetime.now().isoformat(),
           "smoke": SMOKE, "log": os.environ.get("AT2F_LOG")}
    _TRACK = trackio_start(cfg)

    model = load_model()
    pool, ids = load_pool()
    fwds, base = {}, {}
    for doc in DOCS:
        t0 = time.time()
        ids_t = ids[doc][None]
        mask = torch.ones((1, S_LEN), dtype=torch.long)
        fwd = Fwd(model, ids_t, mask)
        z0, hs = fwd.baseline()
        fwds[doc], base[doc] = fwd, {"z0": z0, "hs": hs}
        logline(f"baseline {doc}: {time.time() - t0:.1f}s")
        tlog({"stage": f"baseline_{doc}", "stage_s": time.time() - t_start})

    cells_ref = ref["cells"]
    if SMOKE:
        cells_ref = [c for c in cells_ref if c["cell_id"] in (0, 5)]
    cells_out = []
    stage_s = {"baseline": _f(time.time() - t_start)}
    for cref in cells_ref:
        cid, doc, L, t = cref["cell_id"], cref["doc"], cref["L"], cref["t"]
        t0 = time.time()
        fwd, bz, bhs = fwds[doc], base[doc]["z0"], base[doc]["hs"]
        hL = bhs[L].double().numpy()
        hnorm = float(np.linalg.norm(hL[t]))
        B0 = decode_b0(cref)
        G = B0 @ B0.T
        a = A_PROBE_REL * hnorm
        pwin = {k: torch.softmax(bz[t + k].double(), dim=0).cpu().numpy() for k in K_NEED}
        pb = probe_batch(fwd, L, t, B0, a, pwin)
        floor_t = floor_at(cref, a)
        st = stage_A_cell(cref, pb, B0, G, a, floor_t, calib, seed=100 + cid)
        cell = {"cell_id": cid, "doc": doc, "L": L, "t": t, "t_prime": cref["t_prime"],
                "b0_sha256": cref["b0"]["sha256"], "b0_labels": cref["b0"]["labels"],
                "hnorm": _f(hnorm), "hnorm_ref": _f(cref["hnorm"]),
                "hnorm_rel_dev": _f(abs(hnorm - cref["hnorm"]) / cref["hnorm"]),
                "id": st, "b0_b64": cref["b0"]["vecs_b64"]}
        if st.get("status") == "ok":
            dh = hL[t + 1] - hL[t]
            cell["sub"] = stage_B_cell(st["W_eps_idx"],
                                       np.asarray(st["X_coords_top32"], dtype=np.float64),
                                       st["r"], B0, dh, seed=SEED_NULL + cid)
            eq = equal_class_control(pb, B0, dh, a, seed=SEED_NULL + cid, floor_used=floor_t["used"])
            cell["sub"]["equal_class"] = eq
            cell["sub"]["equal_class_ok"] = bool(eq.get("passes") is True)
            vw = make_v_weak(st, B0)
            rngc = np.random.RandomState(7000 + cid)
            vc = make_v_ctrl(st, B0, G, st["eps"], rngc) if vw is not None else None
            cell["v_weak"] = ({"j": vw["j"], "q_t_abs": vw["q_t_abs"],
                               "sha256": sha_vec(vw["v"])} if vw else None)
            cell["v_ctrl"] = ({"q_over_G": vc["q_over_G"], "ln_band": vc["ln_band"],
                               "sha256": sha_vec(vc["v"])} if vc else None)
            if st["verdict"] == "IDENTIFIABLE" and vw is not None and vc is not None:
                cell["causal"] = stage_C_cell(fwd, L, t, hnorm, vw, vc, seed=cid)
                cell["causal_passes"] = bool(
                    cell["causal"]["by_amp"][f"{A_REL[0]:g}"].get("v_weak", {}) and
                    cell["causal"]["by_amp"][f"{A_REL[0]:g}"]["v_weak"].get("passes") and
                    not cell["causal"]["by_amp"][f"{A_REL[0]:g}"]["v_ctrl"].get("passes"))
                cell["causal"]["passes"] = cell["causal_passes"]
                if L == 11:
                    cell["addr"] = stage_D_cell(fwd, L, t, hnorm, vw, vc, seed=cid)
                else:
                    cell["addr"] = {"status": "report_only",
                                    "reason": "L12 = GDN (linear_attention): весов по позициям нет"}
            else:
                cell["causal"] = {"status": "NOT_TESTABLE",
                                  "reason": ("ID не IDENTIFIABLE или W_ε/band пусты: "
                                             f"W_eps={st.get('n_W_eps')} vc={'ok' if vc else 'none'}")}
                cell["addr"] = {"status": "NOT_TESTABLE", "reason": "нет стадии C"}
        cells_out.append(cell)
        logline(f"cell {cid} ({doc} L{L} t{t}): ID={st.get('verdict')} "
                f"gap={st.get('gap_pencil')} theta={st.get('theta_ab_deg')} "
                f"f={cell.get('sub', {}).get('f')} caus={cell.get('causal', {}).get('status')} "
                f"addr={cell.get('addr', {}).get('status')} [{time.time() - t0:.0f}s]")
        tlog({"stage": f"cell_{cid}", "stage_s": time.time() - t_start,
              "gap": st.get("gap_pencil"), "f": cell.get("sub", {}).get("f")})
        if cell.get("id", {}).get("status") == "ok":
            # чекпойнт после каждой клетки (долгий прогон)
            dump_json({"machine": MACHINE, "machine_subrevision": MACHINE_SUBREV,
                       "status": "partial", "cells": cells_out, "gates": gates}, OUT + ".partial")

    stage_s["cells"] = _f(time.time() - t_start)
    verdicts = decide(cells_out, calib)
    gates["G_cells"] = {"ok": True, "n_cells": len(cells_out),
                        "n_id_ok": sum(1 for c in cells_out if c.get("id", {}).get("status") == "ok")}
    gates["G_hnorm"] = {"ok": bool(all((c["hnorm_rel_dev"] or 0) < 1e-3 for c in cells_out)),
                        "max_rel_dev": _f(max(c["hnorm_rel_dev"] or 0 for c in cells_out))}
    payload = {"experiment": "AT2f", "machine": MACHINE, "machine_subrevision": MACHINE_SUBREV,
               "marker": "AT2F_DONE", "smoke": SMOKE, "status": "ok",
               "prereg": PREREG, "config": cfg, "sources": src, "gates": gates,
               "calibration": calib, "verdicts": verdicts, "cells": cells_out,
               "stages_s": stage_s, "duration_s": _f(time.time() - t_start),
               "finished_at": datetime.now().isoformat(),
               "pool_rule": ("единица счёта — 8 независимых B₀ (уникальные sha256); "
                             "клеточный счёт описательный; NOT_TESTABLE вне числителя и знаменателя"),
               "holm_family": list(HOLM_FAMILY),
               "seeds": {"null": SEED_NULL, "calib": CALIB_SEED, "perm_base": 4000, "ctrl_base": 7000}}
    dump_json(payload, OUT)
    logline(f"вердикты: ID={verdicts['ID']['verdict']} SUB={verdicts.get('SUB', {}).get('verdict')} "
            f"CAUSAL={verdicts.get('CAUSAL', {}).get('verdict')} "
            f"ADDR={verdicts.get('ADDR', {}).get('verdict')} "
            f"SCRATCHPAD_SUBSPACE={verdicts.get('SCRATCHPAD_SUBSPACE')}")
    logline(f"артефакт {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB), "
            f"duration {time.time() - t_start:.0f}s")
    print("AT2F_DONE", flush=True)
    trackio_finish("ok")
    atexit.unregister(_crash)
    return 0


if __name__ == "__main__":
    sys.exit(main())
