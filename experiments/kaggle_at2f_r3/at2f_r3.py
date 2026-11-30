#!/usr/bin/env python3
"""at2f_r3.py — AT2f r3 (новая машина) — T4 kernel (Kaggle).

Машина: at2f, machine_subrevision = r3 (пре-рег docs/dynamic/TZ_AT2f_r3_subspace.md
с addendum §13; prereg_sha256 — sha256 того файла, инжектится билдером).
Артефакт самообъясняющий: все исполняемые правила, сиды, источники — в артефакте.

Стадии:
  S0   — screen: 15 (L,t) = 5 слоёв x 3 позиции x 256 направлений (первые 256 столбцов
         B1(wiki,L,t)) x K-набор; статистики R1, T16; N1-screen бутстреп; existence-гейт;
  L23  — архитектурный нуль: 96 направлений; device-гейт max_{dir,k>=1} ||dz_k|| <= 10*floor_fut;
  S1   — full-field: топ-2 (L,t) x 4 дока x 1024 направлений (B1+B2) + floor-пара + линейность;
         ID (канон. пучок O_8^fut), WRITE/READ/SUB + выбор CAUSAL-направлений (0 доп. форвардов);
  S2   — CAUSAL 72 форварда/клетку + ADDR 4 форварда/клетку (только при CAUSAL на доке);
  вердикты (per-cell Holm {SUB,CAUSAL,ADDR}, агрегация >=3 из 4 доков) + артефакт.

Прибор: Qwen3.5-0.8B fp32, eager attention, TF32 ВЫКЛ, fla=None (GDN на чистом torch).
Патч: forward-hook на ВЫХОД слоя L (TZ §13.1): out[:, t, :] += d, d = ±a*v.
ADDR: патч на ВХОД слоя L (выход L-1), внимание слоя L (§13.2).
Батч: 16 строк (8 ±-пар, mixed ±) — эквивалентность-ассерт (1e-5, уровень логитов) на
первой клетке S0; сбой -> batch=1 (бюджет 26144 reference-форвардов сохраняется).
Trackio на kernel off (правило проекта); провенанс = JSON-лог (stdout) + артефакт.
Маркер конца: AT2F_R3_DONE.
"""
import os, sys, math, json, time, gc, hashlib, atexit, traceback
sys.modules["fla"] = None  # инвариант: GDN на чистом torch (AT2e T4 / r2a)

import numpy as np
import torch
from transformers import AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ============================================================ конфиг (TZ r3 + addendum §13)
D = 1024
T_LEN = 128
K_ALL = (0, 1, 2, 4, 5, 6, 8, 16)    # полный K-набор (k=0 — «сейчас»)
K_FUT = (1, 2, 4, 5, 6, 8)           # канонический O_8^fut (гейт)
K_REF = (1, 2, 4, 8, 16)             # одиночные пучки — референс
K_READ, K_CONFIRM = 4, 8
LAYERS_SCREEN = (3, 7, 11, 15, 19)
T_POS = (32, 64, 96)
L23 = 23
DOCS = ("wiki", "math", "code", "chat")
A_FULL, A_TINY, A_X2, A_CAUSAL = 1e-3, 1e-9, 1e-8, 3e-4
BATCH = 16                           # строк в батче (8 ±-пар)
N_SCREEN, N_FULL, N_L23 = 256, 1024, 96
N_BOOT = 2000
ALPHA = 0.05
R_GRID = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
          17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
BONF_ID = ALPHA / 32                 # гейт (i): Bonferroni по r
BONF_EXIST = ALPHA / (15 * 32)       # existence-гейт (b): 15 клеток x 32 r
FLOOR_WARN, FLOOR_NOTTESTABLE = 1e-10, 1e-9
POOL_SHA = "ded634f7d16cf33a9bb565de5cbc3faa288cfc90b15cdfa3e42365695fec4e03"
PREREG_SHA = "__PREREG_SHA__"        # билдер: sha256 TZ_AT2f_r3_subspace.md
SCRIPT_SHA = "__SCRIPT_SHA__"        # билдер: sha256 этого файла
REF_R2 = os.path.join(os.environ.get("PRISM_KAGGLE_ROOT", "."),
                      "results", "AT2f", "at2f_r2.json")
REF_AT2E = os.path.join(os.environ.get("PRISM_KAGGLE_ROOT", "."),
                        "results", "kaggle_out", "at2e-t4-main",
                        "results", "AT2e", "at2e_s1_r6_7.json")

MODEL_DIR = os.environ.get("AT2F_R3_MODEL_DIR", "/data/Qwen/Qwen3.5-0.8B")
POOL = os.environ.get("AT2F_R3_POOL",
                      "/data/prism_kernels/exp27b/results/exp27b_pool_ids_L23.pt")
ROOT = os.environ.get("PRISM_KAGGLE_ROOT", ".")
RESULTS = os.path.join(ROOT, "results", "AT2f")
DATA_DIR = os.path.join(ROOT, "data")
ART = os.path.join(RESULTS, "at2f_r3.json")
SMOKE = os.environ.get("AT2F_R3_SMOKE", "0") == "1"    # canary (TZ §13.7)

T_IDX = {32: 0, 64: 1, 96: 2}
DOC_IDX = {d: i for i, d in enumerate(DOCS)}
BATCH_MODE = 16                          # 16 = mixed ±-батч; 1 = референсный режим


def seed_B1(doc, L, t):
    """TZ §13.4 (фикс 2026-11-29): явная функция (doc, L, t), ДО отбора."""
    return 20000 + DOC_IDX[doc] * 1000 + L * 10 + T_IDX[t]


def logline(s):
    print(f"[at2f-r3] {s}", flush=True)


def _f(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def sanitize(o):
    """numpy -> python; NaN/Inf -> None (dump с allow_nan=False)."""
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return [sanitize(v) for v in o.tolist()]
    return o


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump_artifact(art, stage):
    """Атомарный dump артефакта (частичный на границе стадии)."""
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = ART + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sanitize(art), f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(tmp, ART)
    logline(f"artifact checkpoint: stage={stage} -> {ART}")


# ============================================================ модель и форварды
class Model:
    def __init__(self):
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager")
        model.eval()
        model.requires_grad_(False)
        tc = model.config.text_config if hasattr(model.config, "text_config") else model.config
        lt = tc.layer_types
        self.full = [i for i, x in enumerate(lt) if x == "full_attention"]
        assert self.full == [3, 7, 11, 15, 19, 23], f"layer_types расходятся с пре-рег: {self.full}"
        self.model = model
        logline(f"model loaded in {time.time()-t0:.0f}s, full_attention={self.full}")

    def baseline(self, ids, mask):
        """Базлайный форвард: z0 (128,V) f32 CPU + hidden_states (GPU tensor)."""
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        z0 = out.logits[0].float().cpu().numpy()
        return z0, out.hidden_states

    def patch_logits(self, ids, mask, L, t, d):
        """Патч на ВЫХОД слоя L (TZ §13.1): out[:, t, :] += d. d: (B,1024) f32.
        Возвращает logits (B,128,V) — GPU tensor (извлечение строк делает вызывающий)."""
        def hook(_m, _i, o):
            if isinstance(o, (tuple, list)):
                oo = list(o)
                oo[0] = oo[0].clone()
                oo[0][:, t, :] = oo[0][:, t, :] + d
                return tuple(oo)
            oo = o.clone()
            oo[:, t, :] = oo[:, t, :] + d
            return oo
        h = self.model.model.layers[L].register_forward_hook(hook)
        try:
            with torch.no_grad():
                o = self.model(input_ids=ids, attention_mask=mask)
        finally:
            h.remove()
        return o.logits.float()

    def patch_attn(self, ids, mask, L, t, d):
        """ADDR (§13.2): патч на ВХОД слоя L (= выход L-1), внимание слоя L.
        Возвращает A (8, 128, 128) f64 CPU с sanity-ассертами."""
        def hook(_m, _i, o):
            if isinstance(o, (tuple, list)):
                oo = list(o)
                oo[0] = oo[0].clone()
                oo[0][:, t, :] = oo[0][:, t, :] + d
                return tuple(oo)
            oo = o.clone()
            oo[:, t, :] = oo[:, t, :] + d
            return oo
        h = self.model.model.layers[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                o = self.model(input_ids=ids, attention_mask=mask, output_attentions=True)
        finally:
            h.remove()
        aw = o.attentions
        assert len(aw) == len(self.full), f"attentions={len(aw)} != full={len(self.full)}"
        aL = aw[self.full.index(L)]
        assert aL is not None, f"attention слоя {L} = None"
        aLn = aL[0].double().cpu().numpy()
        assert aLn.shape == (8, T_LEN, T_LEN), f"attention shape {aLn.shape}"
        rs = aLn.sum(axis=-1)
        assert abs(float(rs.min()) - 1.0) < 1e-3 and abs(float(rs.max()) - 1.0) < 1e-3, \
            f"attention row-sums != 1: [{rs.min()}, {rs.max()}]"
        return aLn


def batched_dz(M, ids, mask, L, t, dirs, a, batch_mode):
    """dirs: (1024, n) f32, n кратно 8; a — амплитуда (абсолютная, a_rel*||h||).
    Возвращает {k: (n, V) f32} — dz_k(j) = (z+ - z-)/2 по направлениям.
    batch_mode=16: mixed ±-батчи (8 направлений на вызов, 16 строк);
    batch_mode=1: референсный — 1 строка на форвард (2 вызова на направление)."""
    n = dirs.shape[1]
    assert n % 8 == 0, f"n_dirs={n} не кратно 8"

    def one_row(sg, dvec):
        d = torch.as_tensor((sg * dvec)[None, :], dtype=torch.float32)
        lg = M.patch_logits(ids.expand(1, -1), mask.expand(1, -1), L, t, d)
        return {k: lg[0, t + k].double().cpu().numpy() for k in K_ALL}

    Zp, Zm = {}, {}
    for c in range(0, n, 8):
        m = min(8, n - c)                            # последний чанк может быть < 8
        d8 = (a * dirs[:, c:c + m].T).astype(np.float32)      # (m, 1024)
        if batch_mode == 16:
            d = torch.cat([torch.as_tensor(d8), torch.as_tensor(-d8)], dim=0)
            lg = M.patch_logits(ids1.expand(2 * m, -1) if ids1 is not None else None,
                                mask.expand(2 * m, -1) if mask is not None else None, L, t, d) if False else \
                M.patch_logits(ids.expand(2 * m, -1), mask.expand(2 * m, -1), L, t, d)
            for k in K_ALL:
                s = t + k
                Zp.setdefault(k, []).append(lg[:m, s].double().cpu().numpy())
                Zm.setdefault(k, []).append(lg[m:, s].double().cpu().numpy())
        else:
            for j in range(m):
                zp = one_row(1, d8[j])
                zm = one_row(-1, d8[j])
                for k in K_ALL:
                    Zp.setdefault(k, []).append(zp[k][None, :])
                    Zm.setdefault(k, []).append(zm[k][None, :])
    return {k: ((np.concatenate(Zp[k], 0) - np.concatenate(Zm[k], 0)) / 2.0).astype(np.float32)
            for k in K_ALL}


# ============================================================ базисы (TZ §13.4)
def gqr(seed, n_cols):
    """Гауссов QR-базис: столбцы — ортонормированные направления (1024, n_cols) f64."""
    r = np.random.RandomState(seed)
    X = r.standard_normal((D, n_cols))
    Q, _ = np.linalg.qr(X)
    return Q


def cell_basis(doc, L, t):
    """[B1|B2] — 1024x1024 ортогональная матрица (координатное пространство клетки)."""
    s1 = seed_B1(doc, L, t)
    return gqr(s1, 512), gqr(s1 + 512, 512)


def screen_frame(L, t):
    """Screen на (L,t) = первые 256 столбцов B1(wiki, L, t) (вложенное ограничение, §13.4-фикс)."""
    return gqr(seed_B1("wiki", L, t), 512)[:, :256]


def run_cell(M, doc, ctx, frame, n_dirs, do_floor=True, do_lin=False, lin_dirs=16,
             batch_mode=16):
    """Полный пер-клеточный механизм (baseline дока уже в ctx): floor-пара ->
    (линейность) -> main-field -> Грамы C_k (P_k-взвешенные) и C_k^ref (p_0-взвешенные)
    в координатах B-базиса. ctx: {L, t, hnorm, dh_t, pwin, a} (Doc.ctx).
    Возвращает dict; сырые ‖dz_k(j)‖ (для L23-гейта) — в "raw_dz_norms"."""
    L, t = ctx["L"], ctx["t"]
    ids1, mask = doc.ids, doc.mask
    hnorm, dh_t, pwin, a = ctx["hnorm"], ctx["dh_t"], ctx["pwin"], ctx["a"]
    V = doc.z0.shape[1]
    t0 = time.time()
    F = frame[:, :n_dirs]

    # ---------- floor-пара (TZ §2.2, §13.6): направление 0, a_tiny и a_x2
    floors = {}
    if do_floor:
        dir0 = F[:, 0]
        for amp_name, amp in (("a_tiny", A_TINY), ("a_x2", A_X2)):
            d = torch.as_tensor((amp * hnorm * dir0).astype(np.float32))[None, :]
            zp = M.patch_logits(ids1, mask, L, t, d)[0, :, :].double().cpu().numpy()
            zm = M.patch_logits(ids1, mask, L, t, -d)[0, :, :].double().cpu().numpy()
            for k in K_ALL:
                s = t + k
                dz = (zp[s] - zm[s]) / 2.0
                p = pwin[k]
                A = dz * p - (dz @ p) * p
                q = max(0.0, float(A @ A)) / (amp * hnorm) ** 2
                floors.setdefault(k, {})[amp_name] = q
    floor_k = {k: floors[k]["a_tiny"] for k in K_ALL}
    floor_fut = max(floor_k[k] for k in K_FUT)
    floor0 = floor_k[0]
    floor_monotonic = bool(all(
        floors[k]["a_x2"] <= 2.0 * floors[k]["a_tiny"] + 1e-30 for k in K_ALL)) if do_floor else True

    # ---------- линейность (S1, TZ §13.6): первые lin_dirs направлений, a и a/2
    lin = None
    if do_lin:
        d16 = F[:, :lin_dirs]
        dz_a = batched_dz(M, ids1, mask, L, t, d16, A_FULL * hnorm, batch_mode)
        dz_h = batched_dz(M, ids1, mask, L, t, d16, A_FULL * hnorm / 2, batch_mode)
        worst = 0.0
        ratios = {}
        for k in (1, 2, 4, 8):
            na = np.linalg.norm(dz_a[k], axis=1)
            nh = np.linalg.norm(dz_h[k], axis=1)
            r = na / np.maximum(nh, 1e-30)
            worst = max(worst, float(np.max(np.abs(r / 2.0 - 1.0))))
            ratios[str(k)] = [_f(x) for x in r[:4]]
        lin = {"max_dev_from_2": _f(worst), "pass": bool(worst <= 0.20),
               "ratios_sample": ratios, "n_dirs": int(lin_dirs),
               "amplitudes": [_f(A_FULL * hnorm), _f(A_FULL * hnorm / 2)]}

    # ---------- main-field: n_dirs направлений при a
    t1 = time.time()
    Z = batched_dz(M, ids1, mask, L, t, F, a, batch_mode)     # {k: (n, V) f32}
    raw_dz_norms = {k: np.linalg.norm(Z[k], axis=1).astype(np.float64) for k in K_ALL}
    n_f = n_dirs
    C, Cref, q = {}, {}, {}
    for k in K_ALL:
        Zk = Z[k].T                                # (V, n) f32
        p = pwin[k].astype(np.float32)
        proj = (Zk @ p).astype(np.float64)         # (n,)
        Ak = (Zk * p[None, :]) - (proj[:, None] * p[None, :]).astype(np.float32)
        G = Ak @ Zk.T
        Ck = ((G + G.T) / 2.0).astype(np.float64)
        C[k] = Ck
        q[k] = ((Ak.astype(np.float64) ** 2).sum(axis=0)) / (a * a)
        # PSD-ассерт (§9): min λ >= -1e-9 * trace
        tr = float(np.trace(Ck))
        if tr > 0:
            lmin = float(np.linalg.eigvalsh(Ck).min())
            assert lmin >= -1e-9 * tr, f"C_k({k}) не PSD: minλ={lmin}, trace={tr}"
        p0 = pwin[0].astype(np.float32)
        proj0 = (Zk @ p0).astype(np.float64)
        A0 = (Zk * p0[None, :]) - (proj0[:, None] * p0[None, :]).astype(np.float32)
        G0 = A0 @ Zk.T
        Cref[k] = ((G0 + G0.T) / 2.0).astype(np.float64)
        del Ak, A0, G, G0
    del Z
    gc.collect()
    logline(f"cell L{L}_t{t}: n={n_f} field={time.time()-t1:.0f}s total={time.time()-t0:.0f}s "
            f"floor_fut={floor_fut:.2e}")

    # ---------- энтропии pwin (провенанс, §2.3)
    pstat = {}
    for k in K_ALL:
        p = pwin[k]
        H = -float((p * np.log(p)).sum())
        supp = 1.0 / float((p * p).sum())
        pstat[str(k)] = {"H": _f(H), "eff_support": _f(supp)}

    return {"L": L, "t": t, "hnorm": hnorm, "a": a, "dh_t": dh_t,
            "pwin": pwin, "pstat": pstat, "floors": floors, "floor_k": floor_k,
            "floor_fut": floor_fut, "floor0": floor0,
            "floor_monotonic": floor_monotonic, "lin": lin, "C": C, "Cref": Cref,
            "q": q, "raw_dz_norms": raw_dz_norms, "n": n_f, "V": V,
            "zmax": _f(float(doc.z0.abs().max()))}


class Doc:
    """Док: baseline один раз (z0, hidden_states); ctx per (L,t)."""

    def __init__(self, M, name, ids):
        self.name = name
        self.ids = ids[None]
        self.mask = torch.ones((1, T_LEN), dtype=torch.long)
        z0, hs = M.baseline(self.ids, self.mask)
        self.z0 = z0
        self.hs = hs

    def ctx(self, L, t):
        hL = self.hs[L + 1][0].float().cpu().numpy()          # ВЫХОД слоя L (§13.1)
        hnorm = float(np.linalg.norm(hL[t].astype(np.float64)))
        dh_t = (hL[t + 1] - hL[t]).astype(np.float64)
        pwin = {}
        for k in K_ALL:
            p = torch.softmax(torch.from_numpy(self.z0[t + k].astype(np.float64)), dim=0).numpy()
            assert abs(float(p.sum()) - 1.0) < 1e-6 and bool((p > 0).all()), "pwin: Σp != 1"
            pwin[k] = p
        return {"L": L, "t": t, "hnorm": hnorm, "dh_t": dh_t, "pwin": pwin,
                "a": A_FULL * hnorm}


# ============================================================ статистика (TZ §4-5, §13.5)
def pencil_eig(O, Q):
    """(O)x = λQx, симм. обобщённая; λ по убыванию, векторы в координатах B-базиса."""
    from scipy.linalg import eigh as _eigh
    w, U = _eigh(O, Q)
    order = np.argsort(w)[::-1]
    return w[order].astype(np.float64), U[:, order].astype(np.float64)


def T_curve(w, r_max=32):
    """T(r) = (Σ_{i<=r} λ_i)/(r * med(λ_{33..n})); bulk = индексы [32:] (0-based).
    Одна функция на наблюдаемой и нулевой сторонах (M7)."""
    n = len(w)
    bulk = float(np.median(w[32:])) if n > 32 else float(np.median(w))
    out = {}
    for r in R_GRID:
        out[r] = _f(float(np.sum(w[:r]) / (r * bulk))) if bulk > 0 else None
    return out


def n1_bootstrap(w, n_boot=N_BOOT, seed=77):
    """N1 (§13.5): 2000 ресэмплингов, каждый = 1024 выборки с возвращением из bulk w[32:];
    T_i(r) той же функцией (ресэмплинг сортируется по убыванию; med по индексу [32:]).
    Возвращает (n_boot, 32)."""
    n = len(w)
    rng = np.random.RandomState(seed)
    res = rng.choice(w[32:], size=(n_boot, n), replace=True)
    srt = -np.sort(-res, axis=1)
    med = np.median(srt[:, 32:], axis=1)
    cs = np.cumsum(srt, axis=1)
    rs = np.array(R_GRID, dtype=np.float64)
    T = cs[:, :32] / (rs[None, :] * med[:, None])
    return T


def n3_curve(n, floor_fut, floor0, delta):
    """N3 (§13.5): оператор уровня пола (floor_fut*I + δ·u uᵀ) vs floor_0·I,
    u = e_0 (столбец 0 B1 в координатах B-базиса). Возвращает T-кривую."""
    I = np.eye(n)
    u = np.zeros(n)
    u[0] = 1.0
    O = floor_fut * I + max(delta, 0.0) * np.outer(u, u)
    Q = floor0 * I
    w, _ = pencil_eig(O + 1e-30 * I, Q + 1e-30 * I)
    return T_curve(w)


def overlap_count(Xa, Xb, deg=8.0):
    """Число пар (i, j) с |angle| < deg. Xa, Xb — координаты в B-базисе (D, k)."""
    A = Xa / np.linalg.norm(Xa, axis=0, keepdims=True)
    B = Xb / np.linalg.norm(Xb, axis=0, keepdims=True)
    C = np.abs(A.T @ B)
    ang = np.degrees(np.arccos(np.clip(C, 0.0, 1.0)))
    return int((ang < deg).sum())


def max_principal_angle_deg(A, B):
    """Наибольший главный угол между span(столбцов A) и span(столбцов B)."""
    ka, kb = A.shape[1], B.shape[1]
    Qa = np.linalg.qr(A)[0][:, :ka]
    Qb = np.linalg.qr(B)[0][:, :kb]
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(s[-1], -1.0, 1.0))))


def holm(pvals, family, alpha=ALPHA):
    """Хольм по семье (NOT_TESTABLE = p is None — исключаются, m = число присутствующих)."""
    items = [(k, pvals[k]) for k in family if pvals.get(k) is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, alive = {}, True
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        rej = bool(alive and p <= thr)
        alive = alive and rej
        out[k] = {"p": _f(p), "thr": _f(thr), "reject": rej}
    for k in family:
        out.setdefault(k, {"p": None, "thr": None, "reject": False})
    return out


def analyze_cell(cell, B, cell_idx, do_causal=True, causal_pool_n=32,
                 do_addr=True, n_full=1024):
    """ID-гейты (i)(ii)(iv) + D4 + WRITE/READ/SUB + выбор CAUSAL-направлений.
    Возвращает dict с результатами (форварды CAUSAL/ADDR — отдельно, stage_S2)."""
    C, Cref, q = cell["C"], cell["Cref"], cell["q"]
    n = cell["n"]
    ff, f0 = cell["floor_fut"], cell["floor0"]
    fk = cell["floor_k"]
    I = np.eye(n)

    # ---------- канонический пучок (полный оператор B1+B2)
    O = sum(C[k] for k in K_FUT) + ff * I
    Q0 = C[0] + f0 * I
    w, X = pencil_eig(O, Q0)
    # референсный (p_0-взвешивание, D4)
    Oref = sum(Cref[k] for k in K_FUT) + ff * I
    Q0ref = Cref[0] + f0 * I
    wref, Xref = pencil_eig(Oref, Q0ref)
    T_obs, T_ref = T_curve(w), T_curve(wref)
    # одиночные пучки (референс, §1): (Q_k + floor_k I, Q_0 + floor_0 I)
    wk = {}
    for k in K_REF:
        wk[k], _ = pencil_eig(C[k] + fk[k] * I, C[0] + f0 * I)

    # ---------- r* на B1-ограничении (N7: отбор в фолде, гейт — на полном)
    r_star = None
    T_b1 = None
    if n == n_full:
        w_b1, _ = pencil_eig(O[:512, :512], Q0[:512, :512])
        T_b1 = T_curve(w_b1)
        r_star = int(np.argmax([T_b1[r] for r in R_GRID]) + 1) if T_b1[1] is not None else None
    else:  # canary: нет отдельного B1-ограничения — r* на всём спектре
        r_star = int(np.argmax([T_obs[r] for r in R_GRID]) + 1) if T_obs[1] is not None else None

    # ---------- N1 (full) + гейт (i) с Bonferroni
    Tn1 = n1_bootstrap(w)
    p995_N1 = np.percentile(Tn1, 99.5, axis=0)
    p_r = (1 + int((Tn1[:, r_star - 1] >= T_obs[r_star]).sum())) / (1 + N_BOOT) if r_star else None
    # N3 (floor): δ = max_{k∈K_FUT}(q_k(dir0, a_tiny) - floor0)
    delta = max(cell["floors"][k]["a_tiny"] - f0 for k in K_FUT) if cell["floors"] else 0.0
    T3 = n3_curve(n, ff, f0, delta)
    thresh = max(float(p995_N1[r_star - 1]), T3[r_star]) if r_star else None
    gate_i = bool(T_obs[r_star] is not None and T_obs[r_star] > thresh) \
        and (p_r is not None and p_r <= BONF_ID) if r_star else False
    fpr_n3 = _f(float(np.mean([T3[r] > float(np.max(p995_N1)) for r in R_GRID])))

    # ---------- гейт (ii): медiana топ-r* λ > 1
    gate_ii = bool(np.median(w[:r_star]) > 1.0) if r_star else False

    # ---------- гейт (iv): персистентность 4 токена (фолды A/B, 0 доп. форвардов)
    foldA_O, foldA_Q = C[0] + f0 * I, (C[1] + C[2]) + max(fk[1], fk[2]) * I
    foldB_O, foldB_Q = C[4] + fk[4] * I, (C[5] + C[6]) + max(fk[5], fk[6]) * I
    wA, XA = pencil_eig(foldA_O, foldA_Q)
    wB, XB = pencil_eig(foldB_O, foldB_Q)
    ov = overlap_count(XA[:, :8], XB[:, :8])
    gate_iv = ov >= 2

    # ---------- D4: согласие весов (главный угол <= 30°, T_ratio <= 2)
    ang = max_principal_angle_deg(X[:, :r_star], Xref[:, :r_star]) if r_star else None
    t_ratio = None
    if r_star and T_ref[r_star] and T_ref[r_star] > 0 and T_obs[r_star] is not None:
        t_ratio = float(max(T_obs[r_star], T_ref[r_star]) / min(T_obs[r_star], T_ref[r_star]))
    d4_ok = bool(ang is not None and ang <= 30.0 and t_ratio is not None and t_ratio <= 2.0)
    id_verdict = ("P_WEIGHTED" if not d4_ok
                  else "IDENTIFIABLE" if (gate_i and gate_ii) else "NOT_IDENTIFIABLE")
    if id_verdict == "IDENTIFIABLE" and not gate_iv:
        id_verdict = "DYNAMIC_WORKSPACE"   # ID считается IDENTIFIABLE (§4-I)

    # ---------- WRITE / READ (топ-8 канон. пучка; 0 доп. форвардов)
    top8 = X[:, :8]
    q0_ref = q[0]                     # q_0 по 1024 направлениям клетки (диагональ C_0)
    q4_ref = q[4]
    q0v = np.array([float(top8[:, j] @ C[0] @ top8[:, j]) for j in range(8)])
    q4v = np.array([float(top8[:, j] @ C[4] @ top8[:, j]) for j in range(8)])
    q8v = np.array([float(top8[:, j] @ C[8] @ top8[:, j]) for j in range(8)])
    write_ok = 0
    write_detail = []
    for j in range(8):
        rf = float((q0_ref <= q0v[j]).sum()) / n
        ok = bool(rf <= 0.25 and q0v[j] >= 10.0 * f0)
        write_ok += int(ok)
        write_detail.append({"rank_frac": _f(rf), "q0": _f(q0v[j]), "ok": ok})
    write_pass = write_ok >= 6
    read_ok = 0
    read_detail = []
    read8_ok = 0
    for j in range(8):
        rf = float((q4_ref >= q4v[j]).sum()) / n
        ok = bool(rf >= 0.75 and q4v[j] >= 100.0 * fk[4])
        rf8 = float((q[8] >= q8v[j]).sum()) / n
        ok8 = bool(rf8 >= 0.75)
        read_ok += int(ok)
        read8_ok += int(ok8)
        read_detail.append({"rank_frac_q4": _f(rf), "q4": _f(q4v[j]), "ok": ok,
                            "rank_frac_q8": _f(rf8), "ok_q8_report": ok8})
    read_pass = read_ok >= 6

    # ---------- SUB (§4-IV): f = ||P_S Δh||²/||Δh||², S = span(топ-r*)
    S = X[:, :r_star]
    S_phys = B @ S                                    # (1024, r*) — ортонорм. в физ. пространстве
    dhn2 = float(dh_t @ dh_t)
    f_obs = float((S_phys.T @ dh_t) @ (S_phys.T @ dh_t) / dhn2)
    rng_sub = np.random.RandomState(1234 + cell_idx)
    fnull = []
    for _ in range(2000):
        Sr = np.linalg.qr(rng_sub.standard_normal((D, r_star)))[0][:, :r_star]
        fnull.append(float((Sr.T @ dh_t) @ (Sr.T @ dh_t) / dhn2))
    fnull = np.array(fnull)
    p_sub = (1 + int((fnull >= f_obs).sum())) / (1 + 2000)
    sub_pass = bool(f_obs > float(np.percentile(fnull, 99.5)))

    # ---------- CAUSAL: выбор направлений (0 доп. форвардов, Грамы S1)
    causal_sel = None
    causal_reason = None
    if do_causal:
        v_weak, v_ctrl, v_hi, pool_idx = None, None, None, None
        for j in range(min(16, n)):                  # топ-16 канон. пучка
            xj = X[:, j]
            q0x = float(xj @ C[0] @ xj)
            rf = float((q0_ref <= q0x).sum()) / n
            if rf <= 0.25:
                v_weak = xj
                v_weak_rank = rf
                v_weak_j = j
                break
        if v_weak is None:
            causal_reason = "нет направления с q_0 в нижнем квантиле среди топ-16 пучка"
        else:
            rng_c = np.random.RandomState(5000 + cell_idx)
            ranks = np.array([(q0_ref <= q0_ref[i]).sum() for i in range(n)]) / n
            cand = [i for i in range(n) if abs(ranks[i] - v_weak_rank) <= 0.10]
            v_ctrl_idx = int(rng_c.choice(cand))
            v_ctrl = np.zeros(n)
            v_ctrl[v_ctrl_idx] = 1.0
            v_hi_idx = int(np.argmax(q0_ref))
            v_hi = np.zeros(n)
            v_hi[v_hi_idx] = 1.0
            rng_pool = np.random.RandomState(1234 + cell_idx + 1)
            pool_idx = [int(x) for x in rng_pool.choice(n, size=causal_pool_n, replace=False)]
            causal_sel = {"v_weak_j": int(v_weak_j), "v_weak_rank": _f(v_weak_rank),
                          "v_ctrl_idx": v_ctrl_idx, "v_ctrl_rank": _f(float(ranks[v_ctrl_idx])),
                          "v_hi_idx": v_hi_idx, "pool": pool_idx,
                          "n_pool": int(causal_pool_n),
                          "vectors": {"v_weak": v_weak, "v_ctrl": v_ctrl, "v_hi": v_hi},
                          "v_weak_b64": _b64(v_weak), "v_ctrl_b64": _b64(v_ctrl),
                          "v_hi_b64": _b64(v_hi)}
    return {"w": w, "X": X, "wref": wref, "Xref": Xref, "T_obs": T_obs, "T_ref": T_ref,
            "wk": {k: [_f(x) for x in wk[k][:16]] for k in K_REF},
            "r_star": r_star, "T_b1": T_b1,
            "p995_N1": [_f(x) for x in p995_N1], "p_r_star": _f(p_r), "thresh": _f(thresh),
            "T3": T3, "fpr_n3": fpr_n3,
            "gate_i": gate_i, "gate_ii": gate_ii, "gate_iv": gate_iv, "overlap": ov,
            "wA": [_f(x) for x in wA[:16]], "wB": [_f(x) for x in wB[:16]],
            "d4": {"principal_angle_deg": _f(ang), "T_ratio": _f(t_ratio), "ok": d4_ok},
            "id_verdict": id_verdict,
            "write": {"pass": write_pass, "n_ok": write_ok, "detail": write_detail,
                      "guard": "rank<=p25 И q0>=10*floor0"},
            "read": {"pass": read_pass, "n_ok": read_ok, "n_ok_q8_report": read8_ok,
                     "detail": read_detail, "guard": "rank>=p75(q4) И q4>=100*floor4"},
            "sub": {"f_obs": _f(f_obs), "p": _f(p_sub), "pass": sub_pass,
                    "null_p995": _f(float(np.percentile(fnull, 99.5))),
                    "null_p50": _f(float(np.percentile(fnull, 50))),
                    "r_star": r_star},
            "causal_sel": causal_sel, "causal_reason": causal_reason,
            "top8_b64": [_b64(X[:, j]) for j in range(8)],
            "top8_coord_b64": "see top8_b64 (координаты в B-базисе; физ. = B @ x)"}


def _b64(x):
    import base64
    return base64.b64encode(np.asarray(x, dtype=np.float64).tobytes()).decode()


# ============================================================ S2: CAUSAL и ADDR (TZ §4-V, VI; §13.6)
def stage_causal(M, doc, ctx, sel, B, batch_mode, pool_n=32):
    """CAUSAL: (v_weak, v_ctrl, v_hi + пул) x 2 знака при a=3e-4 (2*(3+pool_n) форвардов)
    + v_weak при a=1e-3 (2 форварда, линейность амплитуд). Метрика s_{v,k} = ||P_k dz_k(v)||
    (M6: то же p-взвешивание, что I-III). Пул — 0 доп. форвардов ( Грамы S1 )."""
    L, t = ctx["L"], ctx["t"]
    ids1, mask = doc.ids, doc.mask
    hnorm = ctx["hnorm"]
    a_c = A_CAUSAL * hnorm
    vw = B @ sel["vectors"]["v_weak"]            # физическое направление (1024,)
    vc = B @ sel["vectors"]["v_ctrl"]
    vh = B @ sel["vectors"]["v_hi"]
    pool_phys = B[:, sel["pool"]]
    dirs35 = np.column_stack([vw, vc, vh, pool_phys])     # (1024, 3+pool_n)
    t0 = time.time()
    dz = batched_dz(M, ids1, mask, L, t, dirs35, a_c, batch_mode)
    p0, p4 = ctx["pwin"][0], ctx["pwin"][4]

    def svec(dzk, p):
        proj = dzk @ p
        A = dzk * p[None, :] - proj[:, None] * p[None, :]
        return np.linalg.norm(A, axis=1)

    s0 = svec(dz[0], p0)
    s4 = svec(dz[4], p4)
    s_raw = {k: [_f(float(x)) for x in np.linalg.norm(dz[k], axis=1)[:4]] for k in K_ALL}
    # линейность амплитуд: v_weak при a=1e-3 (2 форварда)
    dzf = batched_dz(M, ids1, mask, L, t, vw[:, None], A_FULL * hnorm, batch_mode)
    projf = dzf[4] @ p4
    A4f = dzf[4] * p4[None, :] - projf[None, :] * p4[None, :]
    ratio4 = float(np.linalg.norm(A4f)) / max(float(s4[0]), 1e-30)
    med_s0 = float(np.median(s0[3:]))
    p99_s4 = float(np.percentile(s4[3:], 99))
    ctrl_asym = bool(s0[1] <= med_s0 and s4[1] > p99_s4)
    n_pool = len(sel["pool"])
    p_causal = (1 + int((s4[3:] >= s4[0]).sum())) / (1 + n_pool)
    passes = bool(s0[0] <= med_s0 and s4[0] > p99_s4 and not ctrl_asym
                  and 2.7 <= ratio4 <= 3.7)
    logline(f"causal L{L}_t{t}: s0w={s0[0]:.2e} s4w={s4[0]:.2e} med_s0={med_s0:.2e} "
            f"p99_s4={p99_s4:.2e} ratio4={ratio4:.2f} ctrl_asym={ctrl_asym} "
            f"pass={passes} ({time.time()-t0:.0f}s)")
    return {"status": "ok",
            "s0_weak": _f(s0[0]), "s4_weak": _f(s4[0]),
            "s0_ctrl": _f(s0[1]), "s4_ctrl": _f(s4[1]),
            "s0_hi": _f(s0[2]), "s4_hi": _f(s4[2]),
            "med_pool_s0": _f(med_s0), "p99_pool_s4": _f(p99_s4),
            "ctrl_asymmetry": ctrl_asym,
            "linearity_ratio4": _f(ratio4),
            "raw_dz_sample": s_raw,
            "p": _f(p_causal), "passes": passes,
            "n_pool": int(n_pool)}


def stage_addr(M, doc, ctx, sel, B, cell_idx):
    """ADDR (§13.2): v_weak, v_ctrl x 2 знака при a=3e-4, патч ВХОДА слоя L, внимание L.
    share = mean по heads A[head, t+4, t]; null — перестановка ключей окна t+1..t+8
    (одной перестановкой для обоих тензоров), n=200, сид 4000+cell."""
    L, t = ctx["L"], ctx["t"]
    ids1, mask = doc.ids, doc.mask
    hnorm = ctx["hnorm"]
    a_c = A_CAUSAL * hnorm
    vw = B @ sel["vectors"]["v_weak"]
    vc = B @ sel["vectors"]["v_ctrl"]
    aw = {}
    for name, v in (("v_weak", vw), ("v_ctrl", vc)):
        for sg in (1, -1):
            d = torch.as_tensor((sg * a_c * v).astype(np.float32))[None, :]
            aw[f"{name}_{sg}"] = M.patch_attn(ids1, mask, L, t, d)
    kp_obs = t

    def share(name, kp):
        return 0.5 * (float(aw[f"{name}_1"][:, kp_obs, kp].mean())
                      + float(aw[f"{name}_-1"][:, kp_obs, kp].mean()))

    sw = share("v_weak", t)
    sc = share("v_ctrl", t)
    if sc <= 0:
        return {"status": "NOT_TESTABLE", "reason": "доля внимания под контролем = 0",
                "share_weak": _f(sw), "share_ctrl": _f(sc)}
    ratio = sw / sc
    W = [t + 1 + i for i in range(8)]
    rng = np.random.RandomState(4000 + cell_idx)
    null = []
    for _ in range(200):
        perm = rng.permutation(8)
        kp = W[perm[3]]                       # образ ключа t+4 в перестановке окна
        nw = share("v_weak", kp)
        nc = share("v_ctrl", kp)
        if nc > 0:
            null.append(nw / nc)
    null = np.array(null)
    if len(null) == 0:
        return {"status": "NOT_TESTABLE", "reason": "нуль ADDR вырожден",
                "share_weak": _f(sw), "share_ctrl": _f(sc)}
    p_addr = (1 + int((null >= ratio).sum())) / (1 + len(null))
    passes = bool(ratio > float(np.percentile(null, 99)))
    logline(f"addr L{L}_t{t}: share_w={sw:.2e} share_c={sc:.2e} ratio={ratio:.3f} "
            f"p99_null={float(np.percentile(null, 99)):.3f} pass={passes}")
    return {"status": "ok", "patch_site": "input_of_L (= output of L-1)",
            "share_weak": _f(sw), "share_ctrl": _f(sc), "ratio": _f(ratio),
            "null_p99": _f(float(np.percentile(null, 99))),
            "null_p50": _f(float(np.percentile(null, 50))),
            "n_null": int(len(null)), "p": _f(p_addr), "passes": passes}


# ============================================================ S0: screen-анализ (TZ §3, §13.5)
def analyze_screen(cell):
    """R1 = top1/med(λ_{33..n}), T16, N1-screen (n=2000, сид 77) + null R1,
    p(cell, r) = (1 + #{T_i(r) >= T_obs(r)})/2001 на r=1..32."""
    C = cell["C"]
    n = cell["n"]
    I = np.eye(n)
    O = sum(C[k] for k in K_FUT) + cell["floor_fut"] * I
    Q0 = C[0] + cell["floor0"] * I
    w, X = pencil_eig(O, Q0)
    T = T_curve(w)
    R1 = _f(float(w[0] / float(np.median(w[32:]))))
    Tn1 = n1_bootstrap(w)
    p995 = np.percentile(Tn1, 99.5, axis=0)
    R1_null = (Tn1.max(axis=1) / np.median(Tn1[:, 32:], axis=1))
    p_r = {}
    for r in R_GRID:
        p_r[r] = _f((1 + int((Tn1[:, r - 1] >= T[r]).sum())) / (1 + N_BOOT))
    return {"R1": R1, "T16": T[16], "T": T, "spectrum": [_f(x) for x in w],
            "p995_N1": [_f(x) for x in p995],
            "R1_null_p995": _f(float(np.percentile(R1_null, 99.5))),
            "p_r": p_r,
            "top8_b64": [_b64(X[:, j]) for j in range(min(8, n))],
            "wA": None, "wB": None}


def l23_gate(cell):
    """Device-гейт L23 (§13.5): max_{dir, k>=1} ||dz_k|| <= 10 * floor_fut(L23).
    ||dz_k|| — сырой (без p-веса); публикуется per-k max ‖dz_k‖ (формат gzero AT2e)."""
    raw = cell["raw_dz_norms"]
    per_k = {k: _f(float(np.max(raw[k]))) for k in K_ALL}
    mx = max(per_k[k] for k in K_FUT)
    floor_fut = cell["floor_fut"]
    ok = bool(mx <= 10.0 * floor_fut)
    return {"status": "ok" if ok else "DEVICE_BROKEN",
            "per_k_max_dz": per_k, "max_fut_dz": _f(mx),
            "floor_fut": _f(floor_fut), "gate": _f(10.0 * floor_fut),
            "passes": ok}


def batch_equivalence(M, doc, ctx, frame, z0):
    """TZ §13.3: первые 8 направлений: batch=1 (8 пар форвардов) vs batch=8
    (1 парный вызов, 16 строк). max_{j,k} |z_b8 - z_b1|_inf / max(1, |z0(t+k)|_inf) <= 1e-5."""
    L, t = ctx["L"], ctx["t"]
    ids1, mask = doc.ids, doc.mask
    a = ctx["a"]
    d8 = (a * frame[:, :8].T).astype(np.float32)
    z1 = {}
    for j in range(8):
        for sg in (1, -1):
            d = torch.as_tensor((sg * d8[j])[None, :], dtype=torch.float32)
            lg = M.patch_logits(ids1, mask, L, t, d)
            z1[(j, sg)] = {k: lg[0, t + k].double().cpu().numpy() for k in K_ALL}
    d = torch.cat([torch.as_tensor(d8), torch.as_tensor(-d8)], dim=0)
    lg8 = M.patch_logits(ids1.expand(16, -1), mask.expand(16, -1), L, t, d)
    worst = 0.0
    for k in K_ALL:
        s = t + k
        scale = max(1.0, float(np.abs(z0[s]).max()))
        for j in range(8):
            wplus = float(np.abs(lg8[j, s].double().cpu().numpy() - z1[(j, 1)][k]).max())
            wminus = float(np.abs(lg8[8 + j, s].double().cpu().numpy() - z1[(j, -1)][k]).max())
            worst = max(worst, max(wplus, wminus) / scale)
    return worst


# ============================================================ агрегация и вердикты (TZ §4, §10)
def aggregate_per_lt(cells4):
    """4 клетки (дока) одного (L,t): «>= 3 из 4 доков» на каждый вердикт;
    NOT_TESTABLE исключаются из числителя И знаменателя, перечислены поимённо."""
    out = {}
    for v in ("ID", "WRITE", "READ", "SUB", "CAUSAL", "ADDR"):
        testable = [c for c in cells4 if c.get(v, {}).get("status") == "ok"]
        pos = [c for c in testable if c[v].get("pass") is True]
        frac = len(pos) / len(testable) if testable else None
        out[v] = {"n_testable": len(testable), "n_positive": len(pos), "frac": _f(frac),
                  "verdict": ("POSITIVE" if (testable and frac >= 3.0 / 4)
                              else "NEGATIVE" if testable else "NOT_TESTABLE"),
                  "per_doc": {c["doc"]: {"status": c.get(v, {}).get("status", "NOT_TESTABLE"),
                                         "pass": c.get(v, {}).get("pass")} for c in cells4}}
    return out


def global_verdict(per_lt, existence_ok):
    for lt in sorted(per_lt):
        agg = per_lt[lt]
        allpos = all(agg[v]["verdict"] == "POSITIVE"
                     for v in ("ID", "WRITE", "READ", "SUB", "CAUSAL", "ADDR"))
        if allpos and existence_ok:
            return "SCRATCHPAD_SUBSPACE", lt
    # описательный итог (не SCRATCHPAD_SUBSPACE)
    id_neg = 0
    for lt, agg in per_lt.items():
        if agg["ID"]["verdict"] != "POSITIVE":
            id_neg += 1
    if id_neg == len(per_lt) and per_lt:
        return "NOT_IDENTIFIABLE", None
    return "NO_SCRATCHPAD_SUBSPACE", None


# ============================================================ main
def main():
    global BATCH_MODE
    t_start = time.time()
    logline(f"at2f r3 start mode={'canary' if SMOKE else 'main'} "
            f"py={sys.version.split()[0]} torch={torch.__version__} "
            f"cuda={torch.cuda.is_available()} "
            f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'} "
            f"tf32={torch.backends.cuda.matmul.allow_tf32}")
    M = Model()
    pool = torch.load(POOL, map_location="cpu", weights_only=False)
    pool_sha = sha256_file(POOL)
    assert pool_sha == POOL_SHA, f"pool sha mismatch: {pool_sha} != {POOL_SHA}"

    art = {
        "machine": "at2f", "machine_subrevision": "r3",
        "mode": "canary" if SMOKE else "main",
        "prereg_sha256": PREREG_SHA, "script_sha256": SCRIPT_SHA,
        "pool_sha256": pool_sha,
        "sources": {
            "r2_artifact": ({"path": REF_R2, "sha256": sha256_file(REF_R2)}
                            if os.path.exists(REF_R2) else None),
            "at2e_t4_artifact": ({"path": REF_AT2E, "sha256": sha256_file(REF_AT2E)}
                                 if os.path.exists(REF_AT2E) else None),
        },
        "config": {
            "model_dir": MODEL_DIR, "device": "cuda:0", "tf32": False, "fla": "disabled",
            "D": D, "T_LEN": T_LEN, "K_ALL": list(K_ALL), "K_FUT": list(K_FUT),
            "K_REF": list(K_REF), "layers_screen": list(LAYERS_SCREEN), "t_pos": list(T_POS),
            "l23": {"L": L23, "t": 32, "n_dirs": N_L23 if not SMOKE else 32},
            "docs": list(DOCS),
            "amplitudes_rel_hnorm": {"a_full": A_FULL, "a_tiny": A_TINY, "a_x2": A_X2,
                                     "a_causal": A_CAUSAL},
            "n_screen": N_SCREEN if not SMOKE else 64,
            "n_full": N_FULL if not SMOKE else 128,
            "n_boot": N_BOOT, "alpha": ALPHA,
            "bonf_id": BONF_ID, "bonf_exist": BONF_EXIST,
            "seeds": {
                "B1": "20000 + doc_idx*1000 + L*10 + t_idx (wiki=0, math=1, code=2, chat=3; "
                      "t32=0, t64=1, t96=2); screen = первые 256 столбцов B1(wiki,L,t)",
                "B2": "seed_B1 + 512", "l23_frame": 40001,
                "n1_bootstrap": 77, "sub_null": "1234 + cell_idx",
                "causal_pool": "1234 + cell_idx + 1", "v_ctrl": "5000 + cell_idx",
                "addr_null": "4000 + cell_idx", "gqr": "np.random.RandomState(seed).standard_normal"},
            "holm_family": ["SUB", "CAUSAL", "ADDR"],
            "batch_mode": BATCH_MODE, "batch_equivalence_gate": 1e-5,
            "gates": {
                "id_i": "T(r*_B1, full) > max(p99.5(N1), T3(r*)) AND p(r*) <= 0.05/32",
                "id_ii": "med(top-r* λ канон. пучка) > 1",
                "id_iv": "overlap(top-8 foldA=(Q0, Q1+Q2), top-8 foldB=(Q4, Q5+Q6)) >= 2 (8 deg)",
                "d4": "principal angle(top-r* main vs ref p0) <= 30 deg AND T_ratio <= 2",
                "write": ">=6/8: rank(q0) <= p25 AND q0 >= 10*floor0",
                "read": ">=6/8: rank(q4) >= p75 AND q4 >= 100*floor4 (q8 — report)",
                "sub": "f = ||P_S dh_t||^2/||dh_t||^2 > p99.5(null: 2000 Haar r*-подпространств)",
                "causal": "s0w <= med(pool s0) AND s4w > p99(pool s4) AND NOT(s0c<=med AND s4c>p99) "
                          "AND ratio4(1e-3/3e-4) in [2.7, 3.7]",
                "addr": "share(t+4 -> t)_weak/ctrl > p99(null: перестановка ключей окна t+1..t+8, n=200)",
                "existence": "(a) max_15 R1 > p99.5(max_15 per-cell bootstrap R1) AND "
                             "(b) min p(cell,r) <= 0.05/480",
                "l23": "max_{dir, k>=1} ||dz_k|| <= 10*floor_fut (device-check, §13.5)",
                "floor_monotonic": "floor_k(1e-8) <= 2*floor_k(1e-9) (все k)",
                "linearity": "max_{j,k in {1,2,4,8}} | ||dz(a)||/||dz(a/2)||/2 - 1 | <= 0.20"},
        },
        "batch_equivalence": None,
        "S0": {}, "L23": None, "existence_gate": None,
        "S1": {}, "S2": {}, "per_lt": {}, "global": None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "running",
    }
    art_config_dump = art

    def finish(status="ok"):
        art["status"] = status
        art["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        art["duration_s"] = _f(time.time() - t_start)
        art["marker"] = "AT2F_R3_DONE"
        try:
            dump_artifact(art, "final" if status == "ok" else status)
        except Exception:
            traceback.print_exc()
        logline(f"AT2F_R3_DONE status={status} duration={time.time()-t_start:.0f}s")

    def crash(exc):
        logline("CRASH:\n" + traceback.format_exc())
        finish("crash")

    import atexit as _ax
    _crashed = {"flag": False}

    def _crash_hook():
        if not _crashed["flag"] and art.get("status") == "running":
            logline("atexit: статус оставлен running — краш без finish()")
            art["status"] = "crash_unhandled"
            try:
                dump_artifact(art, "crash_unhandled")
            except Exception:
                pass
    _ax.register(_crash_hook)

    try:
        # ================= S0: screen
        t0 = time.time()
        n_scr = N_SCREEN if not SMOKE else 64
        doc_wiki = Doc(M, "wiki", torch.as_tensor(
            np.asarray(pool["ids"]["wiki"][0], dtype=np.int64)))
        # эквивалентность батча — ПЕРВЫЙ, на (L3, t32)
        fr0 = screen_frame(3, 32)
        ctx0 = doc_wiki.ctx(3, 32)
        worst = batch_equivalence(M, doc_wiki, ctx0, fr0, doc_wiki.z0)
        art["batch_equivalence"] = {"cell": "L3_t32", "max_rel_diff": _f(worst),
                                    "gate": 1e-5, "pass": bool(worst <= 1e-5),
                                    "batch_mode": BATCH_MODE}
        logline(f"batch-equivalence: max_rel_diff={worst:.3e} (gate 1e-5) "
                f"{'PASS' if worst <= 1e-5 else 'FAIL -> batch=1'}")
        if worst > 1e-5:
            BATCH_MODE = 1
            art["batch_equivalence"]["batch_mode"] = 1
            logline("переключение на batch=1 (бюджет 26144 reference-форвардов сохраняется)")

        screen_tags = ([("L3_t32", 3, 32)] if SMOKE
                       else [(f"L{L}_t{t}", L, t) for L in LAYERS_SCREEN for t in T_POS])
        for tag, L, t in screen_tags:
            fr = screen_frame(L, t)
            ctx = doc_wiki.ctx(L, t)
            cell = run_cell(M, doc_wiki, ctx, fr, n_scr, do_floor=True, do_lin=False,
                            batch_mode=BATCH_MODE)
            an = analyze_screen(cell)
            art["S0"][tag] = {"hnorm": _f(cell["hnorm"]), "a": _f(cell["a"]),
                              "floor_k": {k: {kk: _f(vv) for kk, vv in vv.items()}
                                          for k, vv in cell["floors"].items()},
                              "floor_fut": _f(cell["floor_fut"]), "floor0": _f(cell["floor0"]),
                              "floor_monotonic": cell["floor_monotonic"],
                              "pstat": cell["pstat"],
                              "analysis": an}
            logline(f"screen {tag}: R1={an['R1']:.3f} T16={an['T16']:.3f} "
                    f"floor_fut={cell['floor_fut']:.2e}")
            del cell
            gc.collect()
        logline(f"S0 done in {time.time()-t0:.0f}s")

        # отбор топ-2 по R1 (слепо, пре-рег) + existence-гейт
        ranked = sorted(art["S0"].items(),
                        key=lambda kv: -(kv[1]["analysis"]["R1"] or -1e30))
        top2 = [kv[0] for kv in ranked[:2]]
        art["S0"]["top2_by_R1"] = top2
        if not SMOKE:
            maxR1_obs = max((v["analysis"]["R1"] for v in art["S0"].values()), default=None)
            maxR1_null = None
            if maxR1_obs is not None:
                per_resample = None
                for v in art["S0"].values():
                    r1i = v["analysis"].get("R1_i")
                    if r1i is None:
                        continue
                    per_resample = (r1i if per_resample is None
                                    else np.maximum(per_resample, r1i))
                if per_resample is not None:
                    maxR1_null = _f(float(np.percentile(np.asarray(per_resample), 99.5)))
            min_p = min((v["analysis"]["p_r"][str(r)] or 1.0
                         for v in art["S0"].values() for r in R_GRID), default=None)
            art["existence_gate"] = {
                "max_R1_obs": _f(maxR1_obs), "max_R1_null_p995": maxR1_null,
                "gate_a": bool(maxR1_obs is not None and maxR1_null is not None
                               and maxR1_obs > maxR1_null),
                "min_p_cell_r": _f(min_p), "bonf_exist": BONF_EXIST,
                "gate_b": bool(min_p is not None and min_p <= BONF_EXIST),
                "passes": bool(maxR1_null is not None and min_p is not None
                               and maxR1_obs > maxR1_null and min_p <= BONF_EXIST),
            }
            logline(f"existence: maxR1={maxR1_obs:.3f} vs null p99.5={maxR1_null} "
                    f"min_p={min_p} (bonf {BONF_EXIST:.2e}) "
                    f"PASS={art['existence_gate']['passes']}")
        else:
            art["existence_gate"] = {"status": "skipped_in_canary"}

        # ================= L23: архитектурный нуль (device-check)
        t0 = time.time()
        n_l23 = 32 if SMOKE else N_L23
        fr23 = gqr(40001, 96)
        ctx23 = doc_wiki.ctx(L23, 32)
        cell23 = run_cell(M, doc_wiki, ctx23, fr23, n_l23, do_floor=True, do_lin=False,
                          batch_mode=BATCH_MODE)
        g23 = l23_gate(cell23)
        art["L23"] = {"hnorm": _f(cell23["hnorm"]), "n_dirs": n_l23,
                      "floor_fut": _f(cell23["floor_fut"]), "gate": g23}
        logline(f"L23: max_fut_dz={g23['max_fut_dz']:.3e} vs gate 10*floor_fut="
                f"{g23['gate']:.3e} -> {g23['status']} ({time.time()-t0:.0f}s)")
        device_ok = g23["passes"]
        if not device_ok:
            logline("L23 device-check FAILED — прибор сломан: ВСЕ клетки NOT_TESTABLE (§3)")
        del cell23
        gc.collect()

        dump_artifact(art, "after_S0_L23")

        # ================= S1: full-field
        t0 = time.time()
        n_full = N_FULL if not SMOKE else 128
        lin_dirs = 4 if SMOKE else 16
        pool_n = 8 if SMOKE else 32
        docs_all = {"wiki": doc_wiki}
        for dn in DOCS[1:]:
            if SMOKE:
                break
            docs_all[dn] = Doc(M, dn, torch.as_tensor(
                np.asarray(pool["ids"][dn][0], dtype=np.int64)))
        top2_used = top2 if not SMOKE else [top2[0]]
        cells_by_lt = {}
        cell_idx = 0
        for li, tag in enumerate(top2_used):
            L, t = int(tag.split("_t")[0][1:]), int(tag.split("_t")[1])
            for dn in (DOCS[:1] if SMOKE else DOCS):
                doc = docs_all[dn]
                B1, B2 = cell_basis(dn, L, t)
                B = np.column_stack([B1, B2])
                ctx = doc.ctx(L, t)
                cell = run_cell(M, doc, ctx, B, n_full, do_floor=True, do_lin=True,
                                lin_dirs=lin_dirs, batch_mode=BATCH_MODE)
                # NOT_TESTABLE-проверки (до анализа)
                nt_reason = None
                if not cell["floor_monotonic"]:
                    nt_reason = "floor-монотонность нарушена (13.6)"
                elif max(cell["floor_k"].values()) > FLOOR_NOTTESTABLE:
                    nt_reason = f"floor > {FLOOR_NOTTESTABLE} (SNR < 10)"
                elif cell["lin"] is not None and not cell["lin"]["pass"]:
                    nt_reason = "линейность > 20% (C1)"
                if nt_reason:
                    art["S1"][f"{tag}_{dn}"] = {"doc": dn, "L": L, "t": t,
                                                "status": "NOT_TESTABLE",
                                                "reason": nt_reason,
                                                "hnorm": _f(cell["hnorm"]),
                                                "floor_k": {str(k): _f(v) for k, v in
                                                            cell["floor_k"].items()},
                                                "floors": {str(k): {kk: _f(vv)
                                                                     for kk, vv in vv.items()}
                                                           for k, vv in cell["floors"].items()},
                                                "lin": cell["lin"]}
                    logline(f"S1 {tag}_{dn}: NOT_TESTABLE ({nt_reason})")
                    cell_idx += 1
                    del cell, B, B1, B2
                    gc.collect()
                    continue
                an = analyze_cell(cell, B, cell_idx, do_causal=True,
                                  causal_pool_n=pool_n, do_addr=True,
                                  n_full=n_full if not SMOKE else n_full)
                key = f"{tag}_{dn}"
                art["S1"][key] = {"doc": dn, "L": L, "t": t, "status": "ok",
                                  "cell_index": cell_idx,
                                  "seed_B1": seed_B1(dn, L, t), "seed_B2": seed_B1(dn, L, t) + 512,
                                  "hnorm": _f(cell["hnorm"]), "a": _f(cell["a"]),
                                  "zmax": cell["zmax"],
                                  "floor_k": {str(k): _f(v) for k, v in cell["floor_k"].items()},
                                  "floors": {str(k): {kk: _f(vv) for kk, vv in vv.items()}
                                              for k, vv in cell["floors"].items()},
                                  "floor_fut": _f(cell["floor_fut"]),
                                  "floor0": _f(cell["floor0"]),
                                  "floor_contingency": {
                                      "warn_gt": FLOOR_WARN, "nottestable_gt": FLOOR_NOTTESTABLE,
                                      "boundary_recomputed": bool(max(cell["floor_k"].values())
                                                                 > FLOOR_WARN)},
                                  "lin": cell["lin"], "pstat": cell["pstat"],
                                  "analysis": an}
                logline(f"S1 {key}: r*={an['r_star']} T(r*)={an['T_obs'][an['r_star']]} "
                        f"gate_i={an['gate_i']} gate_ii={an['gate_ii']} "
                        f"id={an['id_verdict']} write={an['write']['pass']} "
                        f"read={an['read']['pass']} sub={an['sub']['pass']} "
                        f"({time.time()-t0:.0f}s)")
                # провенанс: полные pwin и C_k/C_k^ref в data/
                _save_provenance(key, cell, an)
                cells_by_lt.setdefault(tag, []).append(
                    {"key": key, "doc": dn, "cell": cell, "an": an, "B": B, "ctx": ctx})
                cell_idx += 1
        dump_artifact(art, "after_S1")

        # ================= S2: CAUSAL + ADDR (реальные форварды)
        t0 = time.time()
        for tag, lst in cells_by_lt.items():
            for cc in lst:
                key, doc, cell, an, B = cc["key"], cc["doc"], cc["cell"], cc["an"], cc["B"]
                sel = an["causal_sel"]
                if sel is None:
                    art["S2"][key] = {"CAUSAL": {"status": "NOT_TESTABLE",
                                                 "reason": an["causal_reason"]},
                                      "ADDR": {"status": "NOT_TESTABLE",
                                                "reason": "CAUSAL NOT_TESTABLE"}}
                    continue
                cell_index = art["S1"][key]["cell_index"]
                s2 = stage_causal(M, doc, ctx, sel, B, BATCH_MODE,
                                  pool_n=len(sel["pool"]))
                s2a = None
                if s2["status"] == "ok" and s2["passes"]:
                    s2a = stage_addr(M, doc, ctx, sel, B, cell_index)
                v_id = an["id_verdict"]
                id_pass = v_id in ("IDENTIFIABLE", "DYNAMIC_WORKSPACE")
                verdicts = {
                    "ID": {"status": "ok", "pass": id_pass, "verdict": v_id,
                           "gate_i": an["gate_i"], "gate_ii": an["gate_ii"],
                           "overlap": an["overlap"], "d4_ok": an["d4"]["ok"]},
                    "WRITE": {"status": "ok", "pass": an["write"]["pass"],
                              "n_ok": an["write"]["n_ok"]},
                    "READ": {"status": "ok", "pass": an["read"]["pass"],
                             "n_ok": an["read"]["n_ok"]},
                    "SUB": {"status": "ok", "pass": an["sub"]["pass"],
                            "p": an["sub"]["p"], "f_obs": an["sub"]["f_obs"]},
                    "CAUSAL": {"status": s2["status"], "pass": s2.get("passes"),
                               "p": s2.get("p")},
                    "ADDR": ({"status": s2a["status"], "pass": s2a.get("passes"),
                              "p": s2a.get("p")} if s2a is not None
                             else {"status": "NOT_TESTABLE", "pass": None, "p": None,
                                   "reason": "ADDR только при CAUSAL на этом доке"}),
                }
                if not device_ok:
                    for vv in verdicts.values():
                        vv["status"] = "NOT_TESTABLE"
                        vv["pass"] = None
                        vv["reason"] = "L23 device-check FAILED (§3): все клетки NOT_TESTABLE"
                holm = holm({"SUB": verdicts["SUB"]["p"],
                             "CAUSAL": verdicts["CAUSAL"]["p"],
                             "ADDR": verdicts["ADDR"]["p"]},
                            ("SUB", "CAUSAL", "ADDR"))
                art["S2"][key] = {"CAUSAL": s2, "ADDR": s2a,
                                  "verdicts": verdicts, "holm": holm}
                cc["verdicts"] = verdicts
                logline(f"S2 {key}: CAUSAL={s2['status']}/{s2.get('passes')} "
                        f"ADDR={s2a['status'] if s2a else 'skipped'} "
                        f"holm={[k for k, v in holm.items() if v['reject']]}")
                del cell, B, B1, B2
                gc.collect()
        logline(f"S2 done in {time.time()-t0:.0f}s")
        dump_artifact(art, "after_S2")

        # ================= агрегация per (L,t) + глобальный вердикт
        per_lt = {}
        for tag, lst in cells_by_lt.items():
            per_lt[tag] = aggregate_per_lt(
                [{"doc": c["doc"], **c["verdicts"]} for c in lst])
        art["per_lt"] = per_lt
        ex_ok = bool(art["existence_gate"] and art["existence_gate"].get("passes", False))
        gv, gcell = global_verdict(per_lt, ex_ok)
        art["global"] = {"verdict": gv, "cell": gcell,
                         "existence_gate_passed": ex_ok,
                         "device_ok": bool(device_ok)}
        logline(f"GLOBAL VERDICT: {gv} (cell={gcell}, existence={ex_ok}, "
                f"device_ok={device_ok})")
        finish("ok")
    except Exception:
        crash(None)
        return 1
    return 0


def _save_provenance(key, cell, an):
    """Полные pwin и C_k/C_k^ref (fp64) -> data/ + sha256 (TZ §8, §13.8;
    файлы >10MB -> HF private prism-artifacts + registry.json после pull)."""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        pwin_f = os.path.join(DATA_DIR, f"at2f_r3_{key}_pwin.npz")
        np.savez(pwin_f, **{f"k{k}": cell["pwin"][k] for k in K_ALL})
        ck_f = os.path.join(DATA_DIR, f"at2f_r3_{key}_C.npz")
        np.savez(ck_f, **{f"C_k{k}": cell["C"][k] for k in K_ALL},
                 **{f"Cref_k{k}": cell["Cref"][k] for k in K_ALL})
        an.setdefault("provenance", {})
        an["provenance"]["pwin_sha256"] = sha256_file(pwin_f)
        an["provenance"]["C_sha256"] = sha256_file(ck_f)
        an["provenance"]["pwin_path"] = pwin_f
        an["provenance"]["C_path"] = ck_f
        an["provenance"]["pwin_mb"] = _f(os.path.getsize(pwin_f) / 1e6)
        an["provenance"]["C_mb"] = _f(os.path.getsize(ck_f) / 1e6)
    except Exception:
        traceback.print_exc()
        an["provenance"] = {"status": "FAILED"}


if __name__ == "__main__":
    sys.exit(main())
