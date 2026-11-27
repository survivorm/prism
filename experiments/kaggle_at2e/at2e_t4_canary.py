# ==== T4 bootstrap (builder-injected, AT2e r3; TZ §6b) ====
import os as _t4os, sys as _t4sys, subprocess as _t4sp, time as _t4time, shutil as _t4sh
_T4_T0 = _t4time.time()
print(f"[t4-bootstrap] start py={_t4sys.version.split()[0]}", flush=True)
_t4sp.check_call([_t4sys.executable, "-m", "pip", "install", "-q",
                  "transformers==5.15.1", "tokenizers==0.22.2", "huggingface_hub"])
_t4os.makedirs("/data/Qwen", exist_ok=True)
_MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
if not _t4os.path.exists(_MODEL_DIR):
    from huggingface_hub import snapshot_download
    _t4os.symlink(snapshot_download("Qwen/Qwen3.5-0.8B"), _MODEL_DIR)
def _locate(fname):
    for _r, _d, _f in _t4os.walk("/kaggle/input"):
        if fname in _f:
            return _t4os.path.join(_r, fname)
    raise FileNotFoundError(fname)
_POOL_SRC = _locate("exp27b_pool_ids_L23.pt")
_t4os.makedirs("/data/prism_kernels/exp27b/results", exist_ok=True)
_t4sh.copy(_POOL_SRC, "/data/prism_kernels/exp27b/results/exp27b_pool_ids_L23.pt")
# envVars metadata (kaggle_run.sh) — НЕ проверенный механизм; bootstrap — надёжный
# единственный путь (at16 паттерн: хардкод /kaggle/working)
_t4os.environ.setdefault("PRISM_KAGGLE_ROOT", "/kaggle/working")
_t4os.environ["AT2E_MODEL_DIR"] = _MODEL_DIR
_t4os.environ["AT2E_POOL"] = "/data/prism_kernels/exp27b/results/exp27b_pool_ids_L23.pt"
_t4os.environ["AT2E_JCACHE"] = "/data/prism_kernels/exp27b/results/exp27b_jcache_L12.pt"
_t4os.environ["AT2E_DEVICE"] = "cuda"
_t4os.environ["AT2E_TRACKIO"] = "0"
_t4os.environ["AT2E_NO_JCACHE"] = "1"
_t4os.environ["AT2E_SCRIPT_SHA"] = "20f240dd2f9dad044e052b220397d47d405235894f512beb59a873cab9fe41f8"
_t4sys.argv = ["at2e_t4", "--canary"]
print(f"[t4-bootstrap] ready in {_t4time.time()-_T4_T0:.1f}s; mode={'canary' if '--canary' in _t4sys.argv else 'main'}", flush=True)
# ==== конец T4 bootstrap ====

#!/usr/bin/env python3
# AT2e.py — стадия 1 (existence pilot): скретчпад-гипотеза T2, TZ r6.1 (docs/AT2e_prereg.md).
# Код r5 (TZ r6.1: S_floor 18 направлений (16 gQR + v* + b0[0]) + аналитическая
# граница (все k) — двойной κ-порог с расхождением → blocked; N_ASCENT 8→16;
# rel_gn_last; fail_cause; мелочи r12). База — r4 (TZ r6: κ-гейт S_floor+k-окно M2+
# R1-гард, backtracking+rel-stop+η-floor — оба подъёма одна функция, recovery-ветка
# по амплитуде {1e-4,3e-4}·‖h‖, ≤5 клеток). eager, fla guard'ом (инвариант 1),
# f32-модель / f64-аккумуляция. CPU — основной путь раунда (TZ §6b, r5.2);
# T4 — тонкая обёртка над этим же скриптом (AT2E_DEVICE=cuda ЯВНО, device-автоселекта
# нет — r3 C3).
#
# Режимы:
#   AT2e_SMOKE=1   smoke (S1-S15): 1 док wiki/0, L12, t=32, N_random=8, подъём 2 ит.
#   (без флагов)   main: at2e_s1_r3, 16 клеток {L11,L12}x{wiki,math,code,chat}x{t32,t96},
#                  условные стадии 1d/1b/1c + отчётные secondary/cext_ref.
#   --resume       main: продолжить с per-cell чекпойнта (at2e_s1_r3_partial.json);
#                  клетка считается по cell_id, стадии — по stage_done (B2).
#   --reanalysis   disk-реанализ frozen raw-артефакта БЕЗ форвардов (вердикты — чистая
#                  функция от сохранённых метрик).
#
# Переменные окружения (T4-обёртка, TZ §6b): AT2E_MODEL_DIR, AT2E_POOL, AT2E_JCACHE,
# AT2E_DEVICE (cpu|cuda), AT2E_TRACKIO=0 (в kernel trackio не пишется).
#
# Механика (pre-study r1-r4): патч выхода слоя L в позиции t (hook на model.model.layers[L]),
# центральные разности, q_s = dz^T P_s dz, P_s = diag(p_s) - p_s p_s^T (f64),
# VJP через vector-leaf (1 grad-fwd + 2 backward, retain_graph).
#
# Ключевые определения (TZ §3):
#   q_k(v)      = Var_{p_{t+k}}(dz_k), dz_k = (z+(t+k) - z-(t+k))/2, a = eps_a*||h_t||
#   lambda_K1   = 2*mean(q_1,q_2)/(q_0 + a^2*tau*eps0)          (объект подъёма, r3 N1)
#   lambda_K2   = 2*mean(q_4,q_8)/(q_0 + a^2*tau*eps0)          (валидация, out-of-sample)
#   lambda_full = 8*mean(q_1..q_8)/(q_0 + a^2*tau*eps0)         (эстиманд, отчёт)
#   eps0        = lam_max(G^{-1/2} C_t|_B G^{-1/2}), G = B0^T B0 (r3 N3)
#   rho         = mean(q_1..q_8)/q_0                            (нормировано на H, theory VII.6)
#   transfer-gap = lambda_K1(v*;t')/lambda_K1(v*_t';t') <= 0.3  (стадия 1d, r5 R1)
#
# Градиент подъёма: точный градиент зарегистрированного эстиманда
#   g = D*Ov_K1 - 2*qbar_K1*(Cv + eps_reg*v),  D = q_0 + a^2*tau*eps0, eps_reg = tau*eps0
# (r3: формула в r1-шапке была неверна — потеряны множитель 2 и ε-член; код всегда был
# верен, проверено cos(g, grad_analytic) = 1.0. TZ формула g ~ (v^T(C+epsI)v)Ov -
# lambda*(C+epsI)v — пропорциональна при v^TBv ~ 1; единицы согласованы с dose-free
# знаменателем a^2*tau*eps0, r1-правка).

import sys
sys.modules["fla"] = None  # инвариант 1: fla 0.5.x CUDA-only; guard ДО импортов

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import time
import json
import hashlib
import base64  # r6.4 (в): b0-векторы (32×1024 f32 → b64) в артефакт (TZ §2 инвариант 11)
import atexit
from datetime import datetime

import numpy as np
import torch
import transformers  # r3 V6: transformers_version в header
from transformers import AutoModelForCausalLM

torch.set_num_threads(4)

# r3 T4: в kernel'е PRISM_KAGGLE_ROOT=/kaggle/working (kaggle_run.sh); локально — репо
_KAGGLE_ROOT = os.environ.get("PRISM_KAGGLE_ROOT")
ROOT = (_KAGGLE_ROOT if _KAGGLE_ROOT
        else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
# M1: пути — из окружения (T4-обёртка, TZ §6b r5.2); дефолт — локальный CPU-путь.
MODEL_DIR = os.environ.get("AT2E_MODEL_DIR", "/data/Qwen/Qwen3.5-0.8B")
POOL = os.environ.get("AT2E_POOL", "/data/prism_kernels/exp27b/results/exp27b_pool_ids_L23.pt")
JCACHE_L12 = os.environ.get("AT2E_JCACHE",
                            "/data/prism_kernels/exp27b/results/exp27b_jcache_L12.pt")
POOL_SHA = "ded634f7d16cf33a9bb565de5cbc3faa288cfc90b15cdfa3e42365695fec4e03"
JCACHE_SHA = "976079ce1d3c84c7016a236683f86f5fee1ce6571ff6edd53cf4f6f9ac228a24"
_DEVICE_ENV = os.environ.get("AT2E_DEVICE")
# r3 C3: дефолт cpu (TZ r5.2: CPU — основной путь раунда); cuda — только явное
# AT2E_DEVICE=cuda (T4-обёртка). Автоподхват GPU противоречит пре-регу и делал
# DEVICE-ловушкой любую машину с GPU.
DEVICE = _DEVICE_ENV if _DEVICE_ENV in ("cpu", "cuda") else "cpu"
assert DEVICE == "cpu" or torch.cuda.is_available(), \
    "AT2E_DEVICE=cuda задано, но CUDA недоступна"

RESULTS = os.path.join(ROOT, "results", "AT2e")
SMOKE = os.environ.get("AT2e_SMOKE", "0") == "1"
REVISION = "r6.7"
RUN_NAME = "at2e_smoke_r6_7" if SMOKE else "at2e_s1_r6_7"  # r6.7: своё имя — не перезаписать r6.5-артефакт (TZ r6.7 §4.0)
MACHINE = "r6.7"           # AGENTS p.10: machine + machine_subrevision в claim и манифестах
MACHINE_SUBREV = "r6.7"   # код r6.7 = машина r6.7 (r6.5-машина + matched-effort r6.7: S_sel/S_rand/M1;
                          # r6.5-поля (Sham-FPR/qfut) — report-only (nonspecific_by_construction);
                          # verdict-машина = r6.3/r6.4: 0.3-гейт — драйвер, не меняется)
TZ_LABEL = "r6.7"

# TZ r6.4 (а): позиция-робастность (principal angles). cos = |v*(t)ᵀv*(t′)|;
# gate 0.95 (18.19°) — PROVISIONAL до r6.5-Sham-калибровки углового шума (m6).
COS_GATE = 0.95

D = 1024
S_LEN = 128
H = 8                      # окно будущего k=1..8
LAYERS = (11, 12)
T_POS = (32, 96)
DOCS = ("wiki", "math", "code", "chat")
SEED = 0
SEED_NULL = 1234
TAUS = (1e-3, 1e-2, 5e-2)
TAU_PRIMARY = 1e-2
# r5 R3: явные имена амплитуд (относительные: a = eps * ||h_t||)
A_LO_REL = 3e-4
A_HI_REL = 1e-3
A_FLOOR_REL = 1e-9
PROBE_AMPS_REL = (3e-3, 1e-2)   # 1c nonlinearity (report-only)
EPS_ASCENT_TAU = 1e-2            # eps_ascent = 1e-2 * eps0 (r2 B2)
N_RANDOM = 8 if SMOKE else 64
N_ASCENT = 2 if SMOKE else 16  # r5 (TZ r6.1 (в)): 8 → 16 (r4: все 16 подъёмов power_limit)
# TZ r6.5 (б): Sham-асцент (FPR-калибровка) — 3 Sham-подъёма per клетка при t′,
# каждый n_iters = N_ASCENT (16 в main, 2 в смок). report-only (не драйвер).
N_SHAM = 3
# TZ r6.7 (б): M1 (обе стороны +N_ASCENT итераций при t′) — флаг (T4-прогон: 1)
R67_M1 = os.environ.get("AT2E_R67_M1", "0") == "1"
GAP_MARGIN = 0.3                 # r5 R1 препрегистр. маржа (модель/якорь: TZ §3.11)
GAP_NEAR = 0.5                   # near-threshold полоса (0.3, 0.5]
FLOOR_FACTOR = 10                # все «10*floor» гейты
K1 = (1, 2)
K2 = (4, 8)
ULP32 = 1.1920929e-7            # 2^-23
# r4 (TZ r6 §3.5): κ-гейт — самокалибруемый шумовой запас + k-окно (M2) + R1-гард
# r5 (TZ r6.1 (b)): κ-гейт — двойной порог (аналитическая граница + эмпирика)
KAPPA_ABS = 0.5               # порог s_k (r3, не меняется)
R_D_SYS = 6.75                # TZ r6.3 (а): решательный порог r_D = D_hi/D_lo — геом. середина
                              # теоретических полос: шум ≤4.1 (измерено), a² ≈ (10/3)² = 11.1,
                              # a³ ≈ (10/3)³ = 37.04; sqrt(4.1·11.1) = 6.75
                              # (S_FLOOR_NOISE·S_floor отменён: S_floor структурно не шумовая
                              # шкала s_k — въедливый аудит r6 §4)
KAPPA_WINDOW = (1, 2, 4, 8)   # M2 (r8): блокирует (NOT_TESTABLE) только k ∈ K1∪K2
# r4 (TZ r6 §3.4): backtracking + относительный стоп + η-floor (заменяет абсолютный
# ‖g‖ < 1e-8 — он давал STOP@1 на 6 клетках тихого градиента)
ETA0, ETA_MIN, ETA_MAX = 0.2, 0.01, 0.5
REL_STOP = 1e-6               # ‖g‖ ≤ 1e-6·max(g_scale, 1e-300) → converged (TZ r6 §3.4)
# r4 (TZ r6 §3.13): recovery-ветка по амплитуде (≤5 клеток; верхняя точка = первичная a_lo)
A_LO_RECOVERY = 1e-4
A_HI_RECOVERY = 3e-4

_LOG = []
_TRACK_RUN = None
_T0 = None


def logline(s):
    line = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(line, flush=True)
    _LOG.append(line)


def make_pwin(z0, t):
    """p_s = softmax(z⁰_s) в f64 (минор r5.2: одномасштабно с κ в probe —
    softmax(z⁺) f64; расхождение fp32-softmax/f64-softmax ~1e-7 снято)."""
    return {s: torch.softmax(z0[s].double(), dim=0).cpu().numpy()
            for s in range(t, t + H + 1)}  # r3 C3: .cpu() перед .numpy() (cuda-путь)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_tensor(t):
    """md5 битов tensor (f32) — дет-гейты."""
    return hashlib.md5(t.detach().cpu().numpy().tobytes()).hexdigest()


def _finite_derived(o, path="$", out=None):
    """r6.3 (е): не-finite в ВЫВЕДЕННЫХ величинах (аудит §6.3) — _san молча
    превращает NaN/Inf в None; путь обязан быть виден в артефакте. Только
    dict/list/float (сырые ndarray/тензоры — мимо, их покрывает md5-сверки)."""
    if out is None:
        out = []
    if isinstance(o, dict):
        for k, v in o.items():
            _finite_derived(v, f"{path}.{k}", out)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            _finite_derived(v, f"{path}[{i}]", out)
    elif isinstance(o, float) and not np.isfinite(o):
        out.append(path)
    return out

def sha_vec(v):
    """sha256 f64 вектора (1024,) — для траекторий v_i."""
    return hashlib.sha256(np.asarray(v, dtype=np.float64).tobytes()).hexdigest()


def _san(o):
    """sanitize для json.dump: numpy-типы/NaN/Inf/ndarray/torch -> python/None (AGENTS.md п.4)."""
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, bytes):
        return o.hex()
    return o


def trackio_start(cfg):
    global _TRACK_RUN, _T0
    _T0 = time.time()
    if os.environ.get("AT2E_TRACKIO", "1") == "0":
        return  # T4-kernel: trackio не пишется (TZ §6b; JSON-лог, бэкилл migration)
    if "TRACKIO_DIR" not in os.environ:
        raise RuntimeError("TRACKIO_DIR не задан — запускать через ./run_one.sh "
                           "(он экспортирует TRACKIO_DIR) или export TRACKIO_DIR вручную")
    import trackio
    _TRACK_RUN = trackio.init(project="prism", name=RUN_NAME, group="AT2e", config=cfg)
    tlog(0, {"started_at": datetime.now().isoformat()})


def tlog(t, metrics):
    if _TRACK_RUN is not None:
        _TRACK_RUN.log(metrics, step=int(t))


def tstage(name, extra=None):
    m = {"stage": name, "stage_s": round(time.time() - _T0, 1)}
    if extra:
        m.update(extra)
    tlog(time.time() - _T0, m)


def trackio_finish(status):
    global _TRACK_RUN
    if _TRACK_RUN is not None:
        tlog(time.time() - _T0, {"finished_at": datetime.now().isoformat(), "status": status})
        _TRACK_RUN.finish()
        _TRACK_RUN = None  # atexit-trackio_crash: дубль finish не нужен


def trackio_crash():
    try:
        trackio_finish("crash")
    except Exception:
        pass

# ============================================================ модель и данные
def load_model():
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager").to(DEVICE)
    model.eval()
    model.requires_grad_(False)  # единственный градиентный лист — d (vjp_leaf)
    logline(f"model loaded: {model.config.model_type}, n_layers={len(model.model.layers)}, "
            f"vocab={model.config.vocab_size}, {time.time()-t0:.1f}s")
    return model


def load_pool():
    pool = torch.load(POOL, map_location="cpu", weights_only=False)
    ids = {}
    for dom in DOCS:
        ids[dom] = torch.as_tensor(np.asarray(pool["ids"][dom][0], dtype=np.int64))
    return pool, ids


def load_jcache_l12():
    return torch.load(JCACHE_L12, map_location="cpu", weights_only=False)


def init_null_weights(model, seed=SEED_NULL):
    """r6.3 (к): permutation-null (content-matched null, paper §6 п.22–23) — вместо
    r6.2 Gaussian N(0,1/sqrt(fan_in)): p.copy_(p.flatten()[randperm].reshape(shape)) —
    сохраняет поточечный маргинал каждого тензора (масштаб, разреженность, распределение
    гейнов), убивает структуру. Дет-детерминированно одним RandomState(seed).
    (r6.2 Gaussian-null создавал сломанную сеть: RMSNorm-гейны 1+w~N(1,1) — половина
    отрицательных, мультипликативный разброс на 24 слоях — не «random weights × real text»).
    r6.3 (д): память (аудит §6.9): перестановка и перемешанный массив — numpy CPU
    (int64 2 GB + fp32 1 GB при embedding 254M — avail 28G), копирование на device
    чанками (пик < 40 MB на device); старый вариант держал perm+shuffled на device (3 GB) —
    риск для T4 VRAM-гейта 12 GB. Нуль тот же (полная перестановка всех значений тензора).
    """
    rng = np.random.RandomState(seed)
    n = 0
    for name, p in list(model.named_parameters()):
        shape = tuple(p.shape)
        numel = int(np.prod(shape)) if len(shape) > 0 else 1
        if numel == 0:
            continue
        flat = p.data.flatten().cpu().numpy().astype(np.float32)
        shuffled = flat[rng.permutation(numel)]
        if numel > 4_000_000:
            CH = 8_000_000  # ~32 MB fp32 на чанк
            for st in range(0, numel, CH):
                ch = min(CH, numel - st)
                with torch.no_grad():
                    p.data.flatten()[st:st + ch].copy_(
                        torch.as_tensor(shuffled[st:st + ch], device=p.device))
        else:
            with torch.no_grad():
                p.data.copy_(torch.as_tensor(shuffled.reshape(shape), device=p.device))
        n += 1
    logline(f"null: permutation {n} параметр-тензоров (seed={seed}, r6.3 content-matched, "
            f"CPU-perm+chunked-device)")


# ============================================================ forward-механика
class Fwd:
    """baseline + патч-форварды. input_ids/mask фиксированы per док."""

    def __init__(self, model, input_ids, mask):
        self.model = model
        self.input_ids = input_ids
        self.mask = mask

    def baseline(self, need_hidden=True):
        with torch.no_grad():
            out = self.model(input_ids=self.input_ids, attention_mask=self.mask,
                             output_hidden_states=need_hidden)
        z0 = out.logits[0]
        hs = {L: out.hidden_states[L + 1][0] for L in LAYERS} if need_hidden else {}
        return z0, hs

    def fwd(self, L_idx=None, t_pos=None, delta=None, grad=False):
        """Один форвард; если delta — патч выхода слоя L_idx в позиции t_pos."""
        def hook(m, i, o):
            # r6.3 (ж): явная ветка tensor/tuple (апгрейд transformers: слой может
            # вернуть tuple — o.clone() грохнулся бы громко)
            if isinstance(o, (tuple, list)):
                out = list(o)
                out[0] = out[0].clone()
                out[0][:, t_pos, :] = out[0][:, t_pos, :] + delta
                return tuple(out)
            oo = o.clone()
            oo[:, t_pos, :] = oo[:, t_pos, :] + delta
            return oo
        if delta is None:
            with torch.no_grad():
                return self.model(input_ids=self.input_ids, attention_mask=self.mask).logits[0]
        if grad:
            h = self.model.model.layers[L_idx].register_forward_hook(hook)
            try:
                z = self.model(input_ids=self.input_ids, attention_mask=self.mask).logits[0]
            finally:
                h.remove()
            return z
        with torch.no_grad():
            h = self.model.model.layers[L_idx].register_forward_hook(hook)
            try:
                z = self.model(input_ids=self.input_ids, attention_mask=self.mask).logits[0]
            finally:
                h.remove()
            return z

    def probe(self, L_idx, t_pos, v, a, z0, pwin, onesided=False):
        """Центральные разности в направлении v (np f32 unit), амплитуда a.
        Возвращает: dz_k (k=0..H) f64 numpy (V,), q_k, kappa_k, zplus (для det/отчётов).
        r6.2 (TZ r6.2 (в)): onesided=True — дополнительно one-sided формы (z⁺/z⁻/z⁰
        уже на руках, 0 доп. форвардов): kappa_minus_k = KL(softmax(z⁻)‖p),
        q_plus_one_k = P-форма (z⁺−z⁰), q_minus_one_k = P-форма (z⁻−z⁰) — для
        ± асимметрии S_floor r6.2 (для чисто линейного отклика асимметрия = 0)."""
        d = torch.as_tensor(np.asarray(a * v, dtype=np.float32), device=DEVICE)
        zp = self.fwd(L_idx, t_pos, d)
        zm = self.fwd(L_idx, t_pos, -d)
        out = {}
        for k in range(H + 1):
            s = t_pos + k
            dz = (zp[s].double().cpu().numpy() - zm[s].double().cpu().numpy()) / 2.0
            p = pwin[s]
            # r6.3 (ж): clamp ≥0 (почти-gauge направление даёт плав. минус)
            q = max(0.0, float(p @ (dz * dz) - (p @ dz) ** 2))
            # r3 C3: sp и lp — оба на CPU (f64): device-mismatch снят
            lp = torch.log(torch.as_tensor(p, dtype=torch.float64).clamp(min=1e-30))
            sp = torch.softmax(zp[s].double(), dim=0).cpu()
            kl = float((sp * (torch.log(sp.clamp(min=1e-30)) - lp)).sum())
            e = {"dz": dz, "q": q, "kappa": kl}
            if onesided:
                sm = torch.softmax(zm[s].double(), dim=0).cpu()
                klm = float((sm * (torch.log(sm.clamp(min=1e-30)) - lp)).sum())
                dp = zp[s].double().cpu().numpy() - z0[s].double().cpu().numpy()
                dm = zm[s].double().cpu().numpy() - z0[s].double().cpu().numpy()
                e["kappa_minus"] = klm
                e["q_plus_one"] = max(0.0, float(p @ (dp * dp) - (p @ dp) ** 2))  # r6.3 (ж)
                e["q_minus_one"] = max(0.0, float(p @ (dm * dm) - (p @ dm) ** 2))  # r6.3 (ж)
            out[k] = e
        out["zplus"] = zp
        return out


def lambda_full(q0, qs, a, tau, eps0):
    return float(H * float(np.mean([qs[k] for k in range(1, H + 1)]))
                 / (q0 + a * a * tau * eps0))


# ============================================================ B0 и матрицы
def b0_construct(hL):
    """B0 (32 направления) из hidden-состояний (128 поз., 1024) f32:
    8 top-PCA + 8 sample_null_space (vh[119:127] — канон pre-study r3-r4: низко-энергетические
    правые сингулярные векторы; строки 119..126 из 128 — НЕ строго последние 8, канон не
    меняется: все pre-study-якоря и B0 16 клеток построены на нём) + 16 gQR (per-cell seed).
    Возвращает (b0 [32,1024] f32 unit, checks dict, labels)."""
    h = hL.double().cpu()  # r3 C3: B0 строится на CPU (f64 SVD)
    hc = h - h.mean(0, keepdims=True)
    _, _, vh = np.linalg.svd(hc.numpy(), full_matrices=False)  # (128, 1024): строки = правые с.в.
    top8 = vh[:8]
    bot8 = vh[119:127]
    return top8, bot8, vh


def gqr_seed_for(doc, L, cell_id):
    """TZ r6.5 (а): gQR per (doc, L) для trained (B0(t)=B0(t')); null (cell_id>=100) —
    отдельный namespace (SEED_NULL + doc_idx*2 + L_idx), t-пары нет."""
    di, li = DOCS.index(doc), LAYERS.index(L)
    if cell_id >= 100:  # null (stage1b)
        return SEED_NULL + di * 2 + li
    return SEED + di * 2 + li  # trained: per (doc, L)


def gqr_directions(n, gqr_seed):
    """n gQR-направлений: столбцы QR(A^T), A = RandomState(gqr_seed).standard_normal(n, D).
    TZ r6.5 (а): gqr_seed — per (doc, L) (gqr_seed_for), НЕ per cell_id."""
    A = np.random.RandomState(gqr_seed).standard_normal((n, D))
    q = np.linalg.qr(A.T)[0]  # (D, n) unit-ортонормальные столбцы
    return q.T  # (n, D)


def b0_full(doc, L, cell_id, hL):
    gqr_seed = gqr_seed_for(doc, L, cell_id)  # TZ r6.5 (а): per (doc, L)
    top8, bot8, _ = b0_construct(hL)
    gqr = gqr_directions(16, gqr_seed)
    b0_f64 = np.vstack([top8, bot8, gqr])
    b0_f64 = b0_f64 / np.linalg.norm(b0_f64, axis=1, keepdims=True)
    b0 = b0_f64.astype(np.float32)  # пробы/матрицы — в f32-направлениях (registered)
    gqr_label = "gqr_null" if cell_id >= 100 else "gqr_docL"  # TZ r6.5 (а)
    labels = (["top_pca"] * 8 + ["sample_null_space"] * 8 + [gqr_label] * 16)
    g_top = float(np.abs(top8 @ top8.T - np.eye(8)).max())
    g_bot = float(np.abs(bot8 @ bot8.T - np.eye(8)).max())
    g_gqr = float(np.abs(gqr @ gqr.T - np.eye(16)).max())
    nrm = float(np.abs(np.linalg.norm(b0_f64, axis=1) - 1.0).max())
    # M7: норму меряем на f32-векторе b0 (f32->f64 для самого norm): отклонение ~ULP32
    nrm_f32 = float(np.abs(np.linalg.norm(b0.astype(np.float64), axis=1) - 1.0).max())
    checks = {"top_orth_max_dev": g_top, "bot_orth_max_dev": g_bot,
              "gqr_orth_max_dev": g_gqr, "norm_max_dev": nrm,
              "norm_f32_max_dev": nrm_f32}
    return b0, checks, labels, gqr_seed


def matrices_from_Z(Z, pwin, t_pos, a):
    """Z[k] = (32, V) f64: dz_k по 32 направлениям (центральные, амплитуда a).
    Матрицы (J b)^T P (J b')/a^2 = dz_j^T P dz_j' / a^2 (f64):
    C_t (k=0), O_K1 (k in K1), O_K2 (k in K2)."""
    C = None
    O1 = np.zeros((32, 32))
    O2 = np.zeros((32, 32))
    for k in range(H + 1):
        p = pwin[t_pos + k]
        # C_k = Z P Z^T / a^2, P = diag(p) - p p^T. (Z@P)@Z^T — НЕ (Z@P)@(Z@P)^T
        # (последнее = Z P^2 Z^T; P не идемпотентен — проверено численно).
        A = Z[k] * p - (Z[k] @ p)[:, None] * p  # (32, V) = Z @ P
        M = (A @ Z[k].T) / (a * a)
        if k == 0:
            C = M
        elif k in K1:
            O1 += M
        elif k in K2:
            O2 += M
    return C, O1, O2


def _sym_transform(C, G):
    """Cholesky-трансформация обобщённой задачи: M = L^{-1} C L^{-T} (сходна
    G^{-1/2} C G^{-1/2}; собственные значения = обобщённые корни C x = λ G x).
    r6.2: общий для eigvalsh/eigh-путей (pencil v0, TZ r6.2 (а)).
    Возврат: (Lc, sym(M))."""
    Lc = np.linalg.cholesky(G + 1e-12 * np.eye(G.shape[0]))
    M = np.linalg.solve(Lc, C @ np.linalg.inv(Lc.T))
    return Lc, (M + M.T) / 2.0


def _sym_gen_eig(C, G):
    """Собственные обобщённой задачи C x = lambda G x (G = L L^T, Cholesky):
    симметричная трансформация M = L^{-1} C L^{-T} (сходна обобщённым корням).
    Проверено численно vs eigh-based G^{-1/2} C G^{-1/2} (dev < 1e-8)."""
    _, M = _sym_transform(C, G)
    return np.linalg.eigvalsh(M)


def pencil_v0(O1, C, G, eps, b0_f64):
    """r6.2 (TZ r6.2 (а)): топ-обобщённый собственный вектор пучка
    (S_O^{K1}, S_C + εG) → 33-й v0-кандидат в span(B0); 0 форвардов (матрицы из
    B0-батча). x = B0 @ Lc^{-T} u, где u — топ-вектор sym(Lc^{-1}·S_O·Lc^{-T}),
    Lc = cholesky(S_C + εG): O1 x = λ (S_C+εG) x (обобщённая задача; проверено:
    xᵀO1x/xᵀ(S_C+εG)x = λ = pencil_report — тот же transform, eigh vs eigvalsh).
    Возврат: (v0_pencil (1024,) f64 unit, топ-корень λ)."""
    Lc, M = _sym_transform(O1, C + eps * G)
    w, U = np.linalg.eigh(M)
    x = np.linalg.solve(Lc.T, U[:, -1])
    # координаты x — в 32-пространстве СТРОК B0 (C/O1/G — (32,32), Z (32,V)):
    # v = Σ_j x_j·b0_j = x @ B0 (x — вектор-столбец координат)
    v = x @ b0_f64
    return v / np.linalg.norm(v), float(w[-1])


def eps0_generalized(C, G):
    """eps0 = lam_max(G^{-1/2} C G^{-1/2}) (r3 N3; Cholesky G, f64)."""
    w = _sym_gen_eig(C, G)
    return float(max(w.max(), 0.0))


def pencil_report(O1, C, G, eps):
    """нижняя граница: pencil (O_K1, C + eps*G) — крупнейший корень (отчёт, TZ §3.3)."""
    w = _sym_gen_eig(O1, C + eps * G)
    return float(w.max())

# ============================================================ подъём (ascent)
def vjp_leaf(fwd, L_idx, t_pos, dz, a, pwin, v, ks_obj):
    """VJP через vector-leaf (pre-study r1, at2e_vjp3/4): 1 grad-fwd + 2 backward.
    dz: dict k -> (V,) f64 (J_k v = dz/a). Возвращает (Ov, Cv) f64 (1024,).
    backward1: sum_{k in ks_obj} c_k . z_{t+k} -> Ov = sum J_k^T c_k
    backward2: c_0 . z_t -> Cv = J_0^T c_0
    c_k = P_k (J_k v) = p_k Jv - (p_k.Jv) p_k."""
    d = torch.zeros(D, requires_grad=True, device=DEVICE)
    Jv = {k: torch.as_tensor((dz[k] / a).astype(np.float32), device=DEVICE) for k in dz}
    c = {}
    for k in range(H + 1):
        p = torch.as_tensor(pwin[t_pos + k], dtype=torch.float32, device=DEVICE)
        s = float((p.double() @ Jv[k].double()).sum())
        c[k] = (p * Jv[k] - s * p)
    z = fwd.fwd(L_idx, t_pos, d, grad=True)
    loss1 = sum((c[k] * z[t_pos + k]).sum() for k in ks_obj)
    loss1.backward(retain_graph=True)
    Ov = d.grad.clone()
    d.grad = None
    loss2 = (c[0] * z[t_pos]).sum()
    loss2.backward()
    Cv = d.grad
    return Ov.double().cpu().numpy(), Cv.double().cpu().numpy()  # r3 C3


def ascent(fwd, cell, b0, eps0, n_iters, window=K1, pencil_vec=None, pencil_val=None,
           start_idx=None, v_start=None):
    """r4 (TZ r6 §3.4): подъём на window (K1 — основной, K2 — secondary; ОБА подъёма —
    одна функция, r6). Монотонная траектория: backtracking с переиспользованием
    градиента (r9 N2) + относительный стоп + η-floor + power-лимит (n_iters).
    r6.2 (TZ r6.2 (а)): pencil_vec/pencil_val — 33-й v0-кандидат (топ-обобщённый
    собственный вектор пучка, 0 форвардов) наравне с 32 столбцами B0 в argmax
    (тот же целевой λ^{K1}); ascent_below_pencil — гейт λ(v*) ≥ pencil.
    Итерация i: состояние v — FD-пара (i=1: 2 forward; i>=2: пара принятого trial'а
    предыдущей итерации — 0 доп. forward, r6), затем 1 grad-fwd + 2 bwd (VJP).
    - v_trial = normalize(v + η·g/‖g‖); λ_trial — из 2 FD-forward в v_trial;
    - λ_trial < λ_cur → откат: η = max(η/2, ETA_MIN); v_trial с ТОГО ЖЕ v и ТОГО ЖЕ g
      (отклонённый trial = 2 ф.-э., траектория не сдвигается);
    - λ_trial ≥ λ_cur → принимаем; рост (r2 M2): λ_trial > λ_cur → η = min(0.5, 1.5·η)
      (формула отката не отменяет рост при успехе: trial принимается только при ≥);
    - η-floor: если при η = ETA_MIN trial всё ещё ухудшает → break, converged=False
      (исчерпание шага — не сходимость, r9 N2);
    - относительный стоп: ‖g‖ ≤ REL_STOP·max(g_scale, 1e-300) → converged=True,
      g_scale = (q_0 + a²·τ·ε₀)·‖Ov‖ + 2·q̄_window·(‖Cv‖ + τ·ε₀) (TZ r6 §3.4) —
      заменяет абсолютный ‖g‖ < 1e-8 (STOP@1 на 6 клетках); rel_gn = ‖g‖/g_scale;
    - power-лимит: n_iters без относительного стопа = «относительная сходимость не
      достигнута за n_iters» — ограничение МОЩНОСТИ, не расходимость (консервативно);
    - v* = последняя ПРИНЯТАЯ точка; argmax по траектории сохранён (0 ф.-э.,
      страховка: монотонная траектория ⇒ argmax = последняя).
    g = D·Ov_window − 2·q̄_window·(Cv + eps_reg·v) (точный градиент registered-
    эстиманда, r3: cos(g, grad_analytic) = 1.0).
    traj: записи v_1..v_n (запись j = состояние v_j + шаг v_{j-1}→v_j): i, v_sha256,
    lambda_K1/K2 (λ(v_j) — из trial'а, 0 ф.-э.), delta_v_norm, eta (η trial'а),
    gnorm/rel_gn (‖g(v_j)‖ — измерен на итерации j+1 или стопа), report (λ_K2/full
    в v_j). v0_recheck — проба v0 (i=1: дет-сверка с B0-батчем)."""
    # TZ r6.7 §4.1.5: v_start и start_idx взаимоисключающие
    assert not (v_start is not None and start_idx is not None), \
        "ascent: v_start и start_idx взаимоисключающие (r6.7)"
    L_idx, t = cell["L"], cell["t"]
    a = cell["a_hi"]
    pwin = cell["pwin"]
    b0q = cell["b0_q"]
    tau = EPS_ASCENT_TAU
    Dden = a * a * tau * eps0
    lam_key = "lambda_K1" if window == K1 else "lambda_K2"

    def lam_obj(qs):
        return float(2.0 * np.mean([qs[k] for k in window]) / (qs[0] + Dden))

    def lam_rep(qs):
        return {"lambda_K2": float(2.0 * np.mean([qs[k] for k in K2]) / (qs[0] + Dden)),
                "lambda_full": lambda_full(qs[0], qs, a, TAU_PRIMARY, eps0)}

    cand_lam = [lam_obj({k: b0q[j][k] for k in range(H + 1)}) for j in range(32)]
    cand_vec = [b0[j] for j in range(32)]
    if start_idx is not None:
        # TZ r6.5 (б): Sham-подъём — фиксированный старт = заданный столбец B0
        # (НЕ pencil, НЕ argmax); pencil-кандидат не добавляется.
        v0_idx = int(start_idx)
    else:
        if pencil_val is not None and pencil_vec is not None:
            # r6.2 (TZ r6.2 (а)): 33-й кандидат — pencil v0 (значение из матриц B0-батча,
            # 0 форвардов; цель — та же λ^{K1})
            cand_lam.append(float(pencil_val))
            cand_vec.append(np.asarray(pencil_vec, dtype=np.float64))
        v0_idx = int(np.argmax(cand_lam))
    v = cand_vec[v0_idx].copy()
    lam_cur = cand_lam[v0_idx]  # λ(v0) из B0-батча / pencil
    v0_pencil_used = bool(pencil_val is not None and v0_idx == 32)
    # TZ r6.7 §4.1: explicit start — v_start (произвольный единичный вектор, напр.
    # результат подъёма при t). Точка вставки ПОСЛЕ строк с v = cand_vec[v0_idx].copy()
    # и lam_cur = cand_lam[v0_idx]: cand_lam[None] нигде не вычисляется; lam_seq[0] =
    # λ argmax-победителя (в ветке i=1 заменяется на измеренный λ(v_start)).
    v0_explicit = (v_start is not None)
    if v0_explicit:
        _vn = float(np.linalg.norm(np.asarray(v_start, dtype=np.float64)))
        if abs(_vn - 1.0) > 1e-6:
            raise SystemExit(f"ascent(v_start): ‖v‖≠1 (‖v‖={_vn:.9f}, "
                             f"dev={abs(_vn - 1.0):.2e}) — "
                             f"abort_reason=v_start_not_unit")
        v = np.asarray(v_start, dtype=np.float64).copy()
        v0_idx = None
    v0_no_certificate = v0_explicit or v0_pencil_used
    eta = ETA0
    records = []   # v_1..v_n (запись j — состояние v_j + шаг v_{j-1}->v_j)
    v0_recheck = None
    converged = False
    stop_iter = None
    stop = "power_limit"
    lam_seq = [lam_cur]
    v_seq = [v]
    probe = None   # i>=2: FD-пара принятого trial'а (reuse, 0 доп. forward, r6)
    for i in range(1, n_iters + 1):
        if probe is None:
            probe = fwd.probe(L_idx, t, v.astype(np.float32), a, cell["z0"], pwin)
        qs = {k: probe[k]["q"] for k in range(H + 1)}
        lam_probe = lam_obj(qs)
        dz = {k: probe[k]["dz"] for k in range(H + 1)}
        if i == 1:
            gap = float(abs(lam_probe - lam_seq[0]) / max(abs(lam_seq[0]), 1e-30))
            if v0_no_certificate:
                # r6.2: pencil v0 / r6.7: explicit start — строгой дет-сверки НЕТ:
                # сертификат (pencil) или вообще отсутствует (explicit: λ(argmax
                # B0-победителя) и λ(v_start) — разные величины). Измеренный λ — база
                # траектории (report-only; детерминизм форвардов покрывают S11 md5).
                v0_recheck = {"lambda_obj": lam_probe,
                              "rel_dev": gap,
                              "certificate": (float(lam_seq[0]) if v0_pencil_used
                                              else None),
                              "note": ("pencil v0: gap измерения vs сертификата "
                                       "(report-only, не дет-сверка)"
                                       if v0_pencil_used else
                                       "explicit start: no certificate (r6.7) — "
                                       "rel_dev = λ(argmax B0-победителя) vs λ(v_start) "
                                       "(report-only, не дет-сверка)")}
                logline(f"ascent: {'pencil v0' if v0_pencil_used else 'explicit start (r6.7)'}: "
                        f"измер. λ={lam_probe:.6e} vs "
                        f"{'сертификат' if v0_pencil_used else 'λ(argmax)'} "
                        f"{lam_seq[0]:.6e} (gap={gap:.2e}, report-only)")
                # r6.3 (б): траектория — целиком в ИЗМЕРЕНИЯХ, не в сертификате
                # (r6.2: lam_cur = сертификат, первый trial обязан был побить сертификат,
                # v0_lambda_obj уходил в артефакт модельным). Монотонность сохраняется:
                # trial принимается при ≥ lam_probe. r6.7 explicit: lam_seq[0] =
                # измеренный λ(v_start) (v0_lambda_obj = λ(v_start)).
                lam_cur = lam_probe
                lam_seq[0] = lam_probe
            else:
                v0_recheck = {"lambda_obj": lam_probe,  # λ(v0) объекта (K1|K2)
                              "rel_dev": gap}
                if v0_recheck["rel_dev"] > 1e-6:
                    raise SystemExit(f"ascent: дет-сверка B0-батча FAIL "
                                     f"dev={v0_recheck['rel_dev']:.2e} — детерминизм нарушен, "
                                     f"артефакт не считается")
        Ov, Cv = vjp_leaf(fwd, L_idx, t, dz, a, pwin, v, window)
        qbar = float(np.mean([qs[k] for k in window]))
        eps_reg = Dden / (a * a)  # = tau*eps0
        g = (qs[0] + Dden) * Ov - 2.0 * qbar * (Cv + eps_reg * v)
        gn = float(np.linalg.norm(g))
        # относительный стоп (TZ r6 §3.4): g_scale из той же FD-пары; ‖g‖ ≤ g_scale
        # (неравенство треугольника, ‖v‖=1) — rel_gn ∈ [0,1]
        g_scale = float((qs[0] + Dden) * np.linalg.norm(Ov)
                        + 2.0 * qbar * (np.linalg.norm(Cv) + eps_reg))
        rel_gn = gn / max(g_scale, 1e-300)
        state_upd = {lam_key: lam_probe, "gnorm": gn, "rel_gn": rel_gn,
                     "report": lam_rep(qs)}
        if i == 1:
            v0_recheck.update(state_upd)
        else:
            records[i - 2].update(state_upd)  # запись состояния v_{i-1} (позиция i-2)
        if gn <= REL_STOP * max(g_scale, 1e-300):
            converged = True
            stop_iter = i
            stop = "rel_stop"
            if i == 1:
                v0_recheck["early_stop"] = True
            else:
                records[i - 2]["early_stop"] = True
            logline(f"ascent: относительный стоп (rel_gn={rel_gn:.2e} ≤ {REL_STOP:.0e}, "
                    f"‖g‖={gn:.2e}, g_scale={g_scale:.2e}) на итерации {i}")
            break
        # backtracking-trial (r9 N2): градиент уже посчитан; отклонённый trial = 2 ф.-э.
        eta_t = eta
        accepted = None
        probe_t = None
        n_rej = 0
        while True:
            v_trial = v + eta_t * g / gn
            v_trial = v_trial / np.linalg.norm(v_trial)
            probe_t = fwd.probe(L_idx, t, v_trial.astype(np.float32), a,
                                cell["z0"], pwin)
            l_trial = lam_obj({k: probe_t[k]["q"] for k in range(H + 1)})
            if l_trial >= lam_cur:
                accepted = (v_trial, l_trial)
                break
            n_rej += 1
            if eta_t <= ETA_MIN:
                break  # η-floor: trial при η = 0.01 всё ещё ухудшает — не сходимость
            eta_t = max(eta_t / 2.0, ETA_MIN)
        if accepted is None:
            stop = "eta_floor"
            stop_iter = i
            logline(f"ascent: η-floor ({n_rej} откатов, η={eta_t:.4f} — trial всё "
                    f"ещё ухудшает) на итерации {i} — не сходимость")
            break
        v_trial, l_trial = accepted
        records.append({"i": i, "v_sha256": sha_vec(v_trial),
                        lam_key: l_trial,
                        "eta": eta_t,
                        "delta_v_norm": float(np.linalg.norm(v_trial - v)),
                        "report": lam_rep({k: probe_t[k]["q"] for k in range(H + 1)})})
        # рост (r2 M2): λ_trial > λ_cur → η = min(0.5, 1.5·η) — от формулы отката
        # не отменяется (trial принят ⇒ монотонность сохранена)
        if l_trial > lam_cur:
            eta = min(ETA_MAX, 1.5 * eta_t)
        else:
            eta = eta_t
        v, lam_cur = v_trial, l_trial
        lam_seq.append(l_trial)
        v_seq.append(v_trial)
        probe = probe_t  # FD-пара принятого шага = проба след. итерации (0 ф.-э., r6)
    if stop == "power_limit":
        stop_iter = n_iters
        logline(f"ascent: power-лимит ({n_iters} ит., относительный стоп не достигнут) — "
                f"ограничение мощности, не расходимость")
    vstar_i = int(np.argmax(lam_seq))  # страховка (0 ф.-э.); монотонность ⇒ = n
    lam_vstar = float(lam_seq[vstar_i])
    return {"v": v_seq[vstar_i], "vstar_argmax": vstar_i,
            "lambda_vstar": lam_vstar,
            "cand_lam": list(cand_lam),  # r6.4 (в): 33 λ кандидатов (32 изм. B0-пробы +
            # 1 pencil-сертификат), определяющий старт i=1 (argmax → v0_idx); disk-
            # верификация + r6.5-Sham (m1)
            "eps_ascent": float(eps0 * EPS_ASCENT_TAU),  # r3 V6 (TZ §13): = tau*eps0
            "v0_source": ("pencil v0 (33-й кандидат, r6.2)" if v0_pencil_used
                          else "explicit" if v0_explicit
                          else "B0-батч (argmax, tau=1e-2)"),
            "v0_idx": v0_idx,
            "v0_pencil_used": v0_pencil_used,
            # r6.3 (б): ascent_below_pencil := монотонность λ(v*) ≥ λ_measured(v0)
            # (инвариант, по построению False: монотонная траектория); расхождение с
            # сертификатом — report-only (v0_recheck.certificate + rel_dev).
            "ascent_below_pencil": (bool(lam_vstar < lam_seq[0] - 1e-9 * max(1.0, lam_seq[0]))
                                    if pencil_val is not None else None),
            "v0_sha256": sha_vec(v_seq[0]),
            "v0_lambda_obj": float(lam_seq[0]),  # λ(v0) объекта (K1 или K2)
            "v0_recheck": v0_recheck,
            "traj": records,
            "ascent_stop": stop,  # r4: rel_stop | eta_floor | power_limit
            "ascent_converged": converged, "early_stop_iter": stop_iter,
            "ascent_not_converged": not converged}

# ============================================================ верификация (TZ §3.5)
def _linear_fail_cause(L1, L2, ok, kappa_blocked, kfail=False):
    """r5 (TZ r6.1 (г)) + r6.2 (б): причины провала линейного гейта разведены. L2 < 1 —
    q не ∝ a²: аддитивный офсет (шум/округление порядка сотен floor) — ниже
    разрешения, НЕ нелинейность (r4 c6 recovery: L2=0.813 vs primary 1.767 —
    разные причины под одной меткой linear_fail_both_grids). r6.2: kappa_blocked —
    решательный в окне (метка kappa_decisive_window); kfail — below_floor r3-правило
    (метка kappa_r3_rule) — баг-фикс: в r5 fail_cause был null при L1/L2-pass +
    kfail (c3/c11). r6.3 (ж): не-finite L1/L2 → linear_nan (тот же класс, что kfail-баг:
    все сравнения ложны ⇒ в r6.2 возвращал None при ok=False). Возврат: str или None."""
    if not (np.isfinite(L1) and np.isfinite(L2)):  # r6.3 (ж): fail-loud
        return "linear_nan"
    if ok and not kappa_blocked and not kfail:
        return None
    causes = []
    if L1 > 0.10:
        causes.append("L1")
    if L2 < 1.9:
        causes.append("L2_lt_1_noise" if L2 < 1.0 else "L2_below_band")
    elif L2 > 2.1:
        causes.append("L2_above_band")
    if kappa_blocked:
        causes.append("kappa_decisive_window")
    if kfail:
        causes.append("kappa_r3_rule")
    return "+".join(causes) if causes else None

def verify_vstar(fwd, cell, vstar, floor_q):
    """4 forward: ±a_lo·v*, ±a_hi·v* (амплитуды — из cellctx: первичная {3e-4, 1e-3}
    или recovery {1e-4, 3e-4}·‖h‖, TZ r6 §3.13) + S_floor r6.2: ± асимметрия из
    a_hi-проб (0 доп. форвардов, TZ r6.2 (в)). Линейные гейты по режиму;
    denom/companion; κ-гейт: normal — r6.2 (эмпирика первична + k-окно M2 +
    degenerate-гард); below_floor — r3 правило (любой флаг s_k > 0.5 — r6.2 его
    не менял; fail_cause-фикс: kappa_r3_rule)."""
    L_idx, t = cell["L"], cell["t"]
    a_lo = cell["a_lo"]
    a_hi = cell["a_hi"]
    amp_ratio = a_hi / a_lo  # L2-знаменатель (первичная: 1e-3/3e-4; recovery: 3)
    pwin = cell["pwin"]
    # r6.3 (е): B3 — скретчпад vs induction/copy (0 доп. форвардов: dz/zp из пробы v*).
    # input_ids — токены дока (для proj_self/proj_next: проекция на тождество токена в t / t+k).
    input_ids = fwd.input_ids[0].cpu().numpy()  # (S_LEN,) f32 token-id
    out = {"a_lo": a_lo, "a_hi": a_hi}
    per_amp = {}
    md5s = {}
    for name, a in (("a_lo", a_lo), ("a_hi", a_hi)):
        probe = fwd.probe(L_idx, t, vstar.astype(np.float32), a, cell["z0"], pwin,
                          onesided=True)  # r6.2 (в): one-sided формы для ± асимметрии
        md5s[f"verify_{name}"] = md5_tensor(probe["zplus"])
        qs = {k: probe[k]["q"] for k in range(H + 1)}
        kappa = {k: probe[k]["kappa"] for k in range(H + 1)}
        lams = {str(tau): lambda_full(qs[0], qs, a, tau, cell["eps0"]) for tau in TAUS}
        lams_k1 = {str(tau): float(2.0 * np.mean([qs[k] for k in K1])
                                    / (qs[0] + a * a * tau * cell["eps0"])) for tau in TAUS}
        lams_k2 = {str(tau): float(2.0 * np.mean([qs[k] for k in K2])
                                    / (qs[0] + a * a * tau * cell["eps0"])) for tau in TAUS}
        qbar_fut = float(np.mean([qs[k] for k in range(1, H + 1)]))
        qbar_k1 = float(np.mean([qs[k] for k in K1]))
        # r6.3 (е): B3 — пер k: top_dz (top-5 |dz|), argmax_flip (поворот топ-1),
        # proj_self (на тождество токена в t — copy-канал), proj_next (на t+k).
        b3 = {}
        for k in range(1, H + 1):
            s = t + k
            dz_k = probe[k]["dz"]  # (V,) f64
            zp_s = probe["zplus"][s].double().cpu().numpy()
            z0_s = cell["z0"][s].double().cpu().numpy()
            top5 = np.argsort(-np.abs(dz_k))[:5]
            b3[str(k)] = {
                "top_dz": [[int(i), float(dz_k[i])] for i in top5],
                "argmax_flip": int(np.argmax(zp_s) != np.argmax(z0_s)),
                "proj_self": float(dz_k[input_ids[t]]),
                "proj_next": float(dz_k[input_ids[s]]),
            }
        # r3 V6: доля ε в знаменателе a²·τ·ε₀/(q_t + a²·τ·ε₀) per τ (TZ §3.5):
        # режим чтения λ — q_t-доминирование vs ε-доминирование
        eps_share = {str(tau): (a * a * tau * cell["eps0"])
                     / (qs[0] + a * a * tau * cell["eps0"]) for tau in TAUS}
        per_amp[name] = {"q": {str(k): qs[k] for k in range(H + 1)},
                         "kappa": {str(k): kappa[k] for k in range(H + 1)},
                         # r6.2 (в): per-k компоненты ± форм (z-векторы не
                         # сохраняются — размер; этого достаточно для disk-only
                         # реанализа S_floor)
                         "kappa_minus": {str(k): probe[k]["kappa_minus"]
                                         for k in range(H + 1)},
                         "q_plus_one": {str(k): probe[k]["q_plus_one"]
                                        for k in range(H + 1)},
                         "q_minus_one": {str(k): probe[k]["q_minus_one"]
                                         for k in range(H + 1)},
                         "lambda_full_tau": lams, "lambda_K1_tau": lams_k1,
                         "lambda_K2_tau": lams_k2,
                         "qbar_fut": qbar_fut, "qbar_K1": qbar_k1,
                         "b3": b3,  # r6.3 (е): скретчпад vs induction/copy (report-only)
                         "denom_eps_share_tau": eps_share}
    out["per_amp"] = per_amp
    lo, hi = per_amp["a_lo"], per_amp["a_hi"]
    # r6.2 (TZ r6.2 (в)): S_floor — ± асимметрия на a_hi (0 доп. форвардов)
    s_floor = measure_s_floor(hi, cell, floor_q)
    out["s_floor"] = s_floor
    # r6.3 (а): D_k(a) = |2κ_k(a) − q_k(a)| на обеих амплитудах — a-scale дискриминатор
    # (0 доп. форвардов: per_amp обе сохранены). s_k — тот же, что r6.2 (при a_hi).
    D_lo = {str(k): abs(2.0 * lo["kappa"][str(k)] - lo["q"][str(k)]) for k in range(H + 1)}
    D_hi = {str(k): abs(2.0 * hi["kappa"][str(k)] - hi["q"][str(k)]) for k in range(H + 1)}
    s_vals = {str(k): D_hi[str(k)] / max(hi["q"][str(k)], floor_q) for k in range(H + 1)}
    flags, noise_unres, blocked_in_window, noise_window = kappa_gate_r63(
        D_lo, D_hi, s_vals, floor_q)
    out["D_lo"] = D_lo   # r6.3 (а): report (disk-only реанализ; 0 доп. форвардов)
    out["D_hi"] = D_hi
    out["r_d_per_k"] = {str(k): D_hi[str(k)] / max(D_lo[str(k)], floor_q)
                         for k in range(H + 1)}  # a-scale дискриминатор per k
    out["kappa_flags"] = flags  # per k: True = решательный (r6.3)
    out["kappa_flags_hi"] = flags  # r3-совместимость (S10)
    out["kappa_noise_unresolved_k"] = noise_unres  # шумовые — report-only
    out["kappa_noise_window_k"] = noise_window  # r6.2: шумовой в окне (НЕ блокирует;
                                                 # метка для реанализа/CF1)
    out["kappa_blocked"] = blocked_in_window  # r6.3: решательный в окне
    # r6.3 (а): аналитическая граница — ПРАВИЛЬНОЕ сравнение (аудит §4): абсолютная
    # асимметрия D_hi,k vs абсолютная ULP-граница 5·(ULP32·zmax_k)²
    # (r6.2 сравнивал S_floor (относ. O(δ³)) с A' (абс./floor) — единицы несовместимы,
    # диагностик всегда пуст; ⟺ D_hi/floor vs A'). Статус — диагностик (НЕ порог).
    a_prime = s_floor["analytic_per_k"]
    out["d_over_bound_per_k"] = [float(D_hi[str(k)] / (a_prime[k] * floor_q))
                                 if a_prime[k] > 0.0 else None
                                 for k in range(H + 1)]
    out["analytic_bound_violated_k"] = [k for k in range(H + 1)
                                        if a_prime[k] > 0.0
                                        and D_hi[str(k)] / floor_q > a_prime[k]]
    # S_floor/A' — legacy-отчёт (r6.2-диагностик; сравнение разных величин — только для
    # истории, НЕ решение)
    out["s_over_a_prime_per_k"] = [float(s / ap) if ap > 0.0 else None
                                   for s, ap in zip(s_floor["per_k"], a_prime)]
    # режим: q_t(v*) > 10*floor (при a_lo — строже, r5 R3) -> normal, иначе denom_below_floor
    mode = "normal" if lo["q"]["0"] > FLOOR_FACTOR * floor_q else "denom_below_floor"
    out["mode"] = mode
    # linear-гейты (единое определение §3.5; провал -> NOT_TESTABLE)
    if mode == "normal":
        # r3 V5: L1 — на λ^{K1} (объект вердикта/ранг-теста); full-λ — отчёт
        # r4 (r6 M2+R1): κ-гейт — решательный флаг в окне {1,2,4,8}; шумовой —
        # report-only (kappa_noise_unresolved_k); вне окон — report-only
        lam_lo, lam_hi = lo["lambda_K1_tau"][str(TAU_PRIMARY)], hi["lambda_K1_tau"][str(TAU_PRIMARY)]
        L1 = abs(lam_lo - lam_hi) / max(abs(lam_hi), 1e-30)
        L2 = np.log(hi["q"]["0"] / max(lo["q"]["0"], 1e-30)) / np.log(amp_ratio)
        linear_ok = bool(L1 <= 0.10 and 1.9 <= L2 <= 2.1
                         and not blocked_in_window)
        out["linear"] = {"L1": float(L1), "L2": float(L2),
                         "kappa_flags": flags,
                         "kappa_blocked": bool(blocked_in_window),
                         "ok": linear_ok,
                         # r5 (TZ r6.1 (г)): причины провала разведены (L2 < 1 —
                         # шумовое доминирование/ниже разрешения, НЕ нелинейность)
                         "fail_cause": _linear_fail_cause(
                             float(L1), float(L2), linear_ok, bool(blocked_in_window)),
                         "mode": "L1+L2+kappa r6.2 (эмпирика первична, K1-lambda tau=1e-2)",
                         "lambda_full_report": {"a_lo": lo["lambda_full_tau"][str(TAU_PRIMARY)],
                                                 "a_hi": hi["lambda_full_tau"][str(TAU_PRIMARY)]}}
    else:
        # r3 V5: L1_num/L2_num — на q̄_{K1} (числитель объекта вердикта); q̄_fut — отчёт
        r_lo = lo["qbar_K1"] / (a_lo * a_lo)
        r_hi = hi["qbar_K1"] / (a_hi * a_hi)
        L1n = abs(r_lo - r_hi) / max(abs(r_lo + r_hi) / 2.0, 1e-30)
        L2n = (np.log(max(hi["qbar_K1"], 1e-30) / max(lo["qbar_K1"], 1e-30))
               / np.log(amp_ratio))
        # r4: below_floor — r3 правило κ (любой флаг s_k > 0.5 — r6.1 не менял)
        kfail = any(s_vals[str(k)] > KAPPA_ABS for k in range(H + 1))
        linear_ok = bool(L1n <= 0.10 and 1.9 <= L2n <= 2.1 and not kfail)
        out["linear"] = {"L1_num": float(L1n), "L2_num": float(L2n),
                         "qbar_fut_report": {"a_lo": lo["qbar_fut"], "a_hi": hi["qbar_fut"]},
                         "kappa_flags": flags, "kappa_fail": bool(kfail),
                         "ok": linear_ok,
                         "fail_cause": _linear_fail_cause(
                             float(L1n), float(L2n), linear_ok, False,
                             kfail=bool(kfail)),  # r6.2: фикс null (c3/c11)
                         "mode": "L1_num+L2_num+kappa r3-правило (denom_below_floor, K1-объект)"}
    # fallback-режим (сетка {1e-3, 3e-3}) — НЕ реализована (TZ r5.2 §3.5: правило ->
    # NOT_TESTABLE); flag — отчёт
    out["fallback_grid_triggered"] = False
    # denom-гейт v* (r2 B1, r5 R3: на a_lo)
    out["denom_gate_vstar"] = bool(lo["q"]["0"] > FLOOR_FACTOR * floor_q)
    # rho при a_hi (согласовано с random-референсом, проба которого — a_hi;
    # условие «осмыслен» — на a_lo, строже, r5 R3)
    out["rho"] = (float(hi["qbar_fut"] / hi["q"]["0"]) if out["denom_gate_vstar"] else None)
    # companion-гейт (инвариант 15, по K1, r4 m4; при a_hi)
    out["companion_ok"] = bool(hi["qbar_K1"] > max(FLOOR_FACTOR * floor_q, 1e-12))
    out["companion_qbar_K1"] = hi["qbar_K1"]
    # denom-гейт клетки: медиана по B0 q_t(a_lo) > 10*floor
    out["denom_gate_cell"] = bool(cell["b0_qt_alo_median"] > FLOOR_FACTOR * floor_q)
    out["denom_gate_cell_value"] = cell["b0_qt_alo_median"]
    out["det_md5"] = md5s
    return out


# ============================================================ random-референс (TZ §3.6)
def random_reference(fwd, cell, n_random, ref_seed, a_hi):
    """N случайных направлений (столбцы QR(A_ref^T), A_ref = RandomState(SEED+cell_id+1000));
    каждое — 2 forward (a_hi, центральные). per направление: q_k, lambda per tau (K1/K2/full),
    rho (при q_t > 10*floor)."""
    L_idx, t = cell["L"], cell["t"]
    A = np.random.RandomState(ref_seed).standard_normal((n_random, D))
    R = np.linalg.qr(A.T)[0]  # (D, n) unit-ортонормальные столбцы
    dirs = (R.T / np.linalg.norm(R.T, axis=1, keepdims=True)).astype(np.float32)
    out = []
    for j in range(n_random):
        probe = fwd.probe(L_idx, t, dirs[j], a_hi, cell["z0"], cell["pwin"])
        qs = {k: probe[k]["q"] for k in range(H + 1)}
        rec = {"q": {str(k): qs[k] for k in range(H + 1)},
               "lambda_K1_tau": {str(tau): float(2.0 * np.mean([qs[k] for k in K1])
                                            / (qs[0] + a_hi * a_hi * tau * cell["eps0"]))
                                for tau in TAUS},
               "lambda_K2_tau": {str(tau): float(2.0 * np.mean([qs[k] for k in K2])
                                            / (qs[0] + a_hi * a_hi * tau * cell["eps0"]))
                                for tau in TAUS},
               "lambda_full_tau": {str(tau): lambda_full(qs[0], qs, a_hi, tau, cell["eps0"])
                                   for tau in TAUS}}
        rec["rho"] = (float(np.mean([qs[k] for k in range(1, H + 1)]) / qs[0])
                      if qs[0] > FLOOR_FACTOR * cell["floor_q"] else None)
        rec["q_t"] = qs[0]
        out.append(rec)
    return dirs, out


def rank_test(vstar_lams, ref_lams, window):
    """per tau: rank v* среди {v*, r_1..r_N} по lambda (1 = лучший). window: K1|K2."""
    res = {}
    for tau in TAUS:
        vals = [vstar_lams[str(tau)]] + [r[f"lambda_{window}_tau"][str(tau)] for r in ref_lams]
        rank = 1 + sum(1 for v in vals[1:] if v > vals[0])
        res[str(tau)] = int(rank)
    return res


def pct(a, p):
    a = np.sort(np.asarray(a, dtype=float))
    k = (len(a) - 1) * p / 100.0
    f, c = int(np.floor(k)), min(int(np.ceil(k)), len(a) - 1)
    return float(a[f] + (a[c] - a[f]) * (k - f))


# ============================================================ pos-spec weak-скрин (TZ §3.10)
def pos_spec(fwd, cell, vstar, v0, ref_dirs16, ref_lams_t, sibling_refs):
    """Weak-скрин (r5 R1): v* и v0 в t' (2 forward each, центральные a_hi, фикс. eps из
    исходной клетки, r3 N4); референс: 16 парных замеров (для t32-клеток — проба в t'=96;
    для t96-клеток — референс sibling t32-клетки, 0 forward, r5).
    Скрин: ratio(v*) <= p10(ratio_ref) И ratio(v*) <= ratio(v0)."""
    L_idx, t = cell["L"], cell["t"]
    t_prime = 96 if t == 32 else 32
    # r4 (TZ r6 §3.13): амплитуда t' — амп-решетка клетки (primary: A_HI_REL;
    # recovery: 3e-4·‖h‖) — refs ОБЯЗАНЫ перемеряться на recovery-амплитуде
    a_p = cell["a_hi_rel"] * cell["hnorm_prime"]
    eps_fixed = EPS_ASCENT_TAU * cell["eps0"]  # фикс. eps из ИСХОДНОЙ клетки (N4)
    Dden_p = a_p * a_p * TAU_PRIMARY * cell["eps0"]

    def lam_k1_p(qs):
        return float(2.0 * np.mean([qs[k] for k in K1]) / (qs[0] + Dden_p))

    res = {"t_prime": t_prime, "a_prime": a_p, "eps_fixed": eps_fixed}
    # v* в t'
    ps = fwd.probe(L_idx, t_prime, vstar.astype(np.float32), a_p, cell["z0"], cell["pwin_prime"])
    lam_v_p = lam_k1_p({k: ps[k]["q"] for k in range(H + 1)})
    lam_v_t = cell["verify"]["per_amp"]["a_hi"]["lambda_K1_tau"][str(TAU_PRIMARY)]
    res["lambda_K1_tprime_vstar"] = lam_v_p
    # M5: мёртвый отклик (lam_v_t = 0) — ratio не определён; скрин консервативно False
    res["ratio_vstar"] = (float(lam_v_p / lam_v_t) if lam_v_t > 0 else None)
    # kappa-флаги в t' (N4)
    kflags_p = {}
    for k in range(H + 1):
        qk = ps[k]["q"]
        kflags_p[str(k)] = abs(2.0 * ps[k]["kappa"] - qk) / max(qk, cell["floor_q"]) > 0.5
    res["kappa_flags_tprime"] = kflags_p
    # v0 в t'
    p0 = fwd.probe(L_idx, t_prime, v0.astype(np.float32), a_p, cell["z0"], cell["pwin_prime"])
    lam_v0_p = lam_k1_p({k: p0[k]["q"] for k in range(H + 1)})
    lam_v0_t = cell["ascent"]["v0_lambda_obj"]
    res["lambda_K1_tprime_v0"] = lam_v0_p
    res["ratio_v0"] = (float(lam_v0_p / lam_v0_t) if lam_v0_t > 0 else None)
    # референс (r4 m6: первые 16 в порядке столбцов QR(A_ref^T); смок N_RANDOM=8 -> 8)
    # r4 (TZ r6 §3.13): t96 с sibling=None (recovery) — ОБЯЗАН перемерить 16
    # направлений в t'=32 на recovery-амплитуде (primary-референс sibling на иной
    # амплитуде — нельзя)
    if cell["t"] == 32 or sibling_refs is None:
        n_ref = min(16, len(ref_dirs16))
        res["n_ref"] = n_ref
        # проба реф. в t'=96 (2 forward each)
        ref16_lams_p = []
        for j in range(n_ref):
            pr = fwd.probe(L_idx, t_prime, ref_dirs16[j], a_p, cell["z0"], cell["pwin_prime"])
            ref16_lams_p.append(lam_k1_p({k: pr[k]["q"] for k in range(H + 1)}))
    else:
        n_ref = min(16, len(sibling_refs))
        res["n_ref"] = n_ref
        # t96: t'=32 — референс = random-референс sibling (t32, тот же док/слой) при a_hi(t');
        # a_hi(t'=32) == a_hi sibling (тот же ||h_32||), eps — исходной (t96) клетки
        ref16_lams_p = []
        for j in range(n_ref):
            qs = sibling_refs[j]["q"]
            ref16_lams_p.append(float(2.0 * np.mean([qs[str(k)] for k in K1])
                                      / (qs["0"] + a_p * a_p * TAU_PRIMARY * cell["eps0"])))
    ref_lams_t16 = [ref_lams_t[j][f"lambda_K1_tau"][str(TAU_PRIMARY)] for j in range(n_ref)]
    # M5: мёртвое направление (lt = 0) — ratio не определён, исключается из
    # p10-множества (n_ref_finite отчитывается); все мёртвы -> p10 = None -> провал
    ratio_ref, n_finite = [], 0
    for lp, lt in zip(ref16_lams_p, ref_lams_t16):
        if lt > 0:
            ratio_ref.append(float(lp / lt))
            n_finite += 1
    res["ratio_ref"] = ratio_ref
    res["n_ref_finite"] = n_finite
    res["ratio_ref_p10"] = (float(pct(ratio_ref, 10)) if ratio_ref else None)
    # отчёты (0 forward): r* = argmax ref16 по lambda(r;t); f = инфляция знаменателя
    # r3 V2: r* — по КОНЕЧным направлениям (индексы совпадают с ratio_ref после
    # M5-фильтрации); все мёртвы -> rstar = None
    finite_idx = [j for j in range(n_ref) if ref_lams_t16[j] > 0]
    if finite_idx:
        rstar_j = finite_idx[int(np.argmax([ref_lams_t16[j] for j in finite_idx]))]
        res["rstar"] = {"idx": rstar_j, "ratio": ratio_ref[
            sum(1 for j in range(rstar_j) if ref_lams_t16[j] > 0)]}
    else:
        res["rstar"] = None
    # r3 гигиена: np.median([]) -> nan+warning; пустой список -> 0.0 (f_inflation = None)
    med_ref = (float(np.median(ref_lams_t16)) if ref_lams_t16 else 0.0)
    res["f_inflation"] = (float(lam_v_t / med_ref) if med_ref > 0 else None)
    # eps0(t')-диагностика (N4): ratio при плавающем eps0(t') — отчёт.
    # t96: t'=32, eps0(t') = eps0 sibling (доступен). t32: t'=96 — считается post-pass
    # в main (0 доп. forward, из сохранённых q пробы t').
    res["probe_q_tprime"] = {str(k): float(ps[k]["q"]) for k in range(H + 1)}
    if cell["t"] == 96:
        eps_tprime = cell["sibling_eps0"]
        # r3 V2: guard — lam_v_t = 0 (мёртвый отклик) -> diag не определён
        if eps_tprime and eps_tprime > 0 and lam_v_t > 0:
            Dden_p2 = a_p * a_p * TAU_PRIMARY * eps_tprime
            lam_v_p2 = float(2.0 * np.mean([ps[k]["q"] for k in K1]) / (ps[0]["q"] + Dden_p2))
            res["eps0_tprime_diag"] = float(lam_v_p2 / lam_v_t)
    # Скрин (r5): необходимое условие (None-ратии — провал, M5)
    res["screen_ok"] = bool(res["ratio_vstar"] is not None and res["ratio_v0"] is not None
                            and res["ratio_ref_p10"] is not None
                            and res["ratio_vstar"] <= res["ratio_ref_p10"]
                            and res["ratio_vstar"] <= res["ratio_v0"])
    return res

# ============================================================ стадия 1d: transfer-gap (TZ §3.11, r5 R1)
def sham_ascents(fwd, cell_p, b0, eps0, vstar_t, lam_tp, v0_idx_real, b0max_lam_tp,
                 b0_labels, n_sham, n_iters, history_at_t=False, cell_t=None):
    """TZ r6.5 (б): Sham-подъёмы (FPR-калибровка A + углового шума) при t'.
    Старты = top-n_sham B0-направлений по lam_tp (32 B0-λ при t'), исключив
    v0_idx_real (если он B0, т.е. < 32): v0_idx<32 → ранги 2,3,4; v0_idx=32
    (pencil) → ранги 1,2,3 (ровно n_sham=3). Каждый — полный ascent (n_iters)
    с фиксированным стартом = заданный столбец B0 (НЕ pencil, НЕ argmax).
    Report-only (не драйвер вердиктов, r6.5).
    TZ r6.7 §2/§4.3: history_at_t=True — S_rand с историей при t: тот же
    детерминированный отбор, но подъём n_iters при t от b0[j] (v_start), затем
    λ при t' (M0, без шагов при t'). Старое поведение (False) не меняется."""
    order = sorted(range(32), key=lambda j: -float(lam_tp[j]))
    pool = [j for j in order if not (v0_idx_real < 32 and j == v0_idx_real)]
    starts = pool[:n_sham]
    out = []
    for j in starts:
        if history_at_t:
            # r6.7: S_rand — история при t (подъём от b0[j] при t), затем λ при t'
            if cell_t is None:
                raise SystemExit("sham_ascents(history_at_t=True): cell_t обязателен (r6.7)")
            asc_t = ascent(fwd, cell_t, b0, eps0, n_iters, v_start=b0[j])
            L_t, t_t = cell_t["L"], cell_t["t"]
            t_pr = 96 if t_t == 32 else 32
            a_pr = cell_p["a_hi"]
            ps = fwd.probe(L_t, t_pr, np.asarray(asc_t["v"], dtype=np.float32),
                           a_pr, cell_t["z0"], cell_p["pwin"])
            lam_pr = float(2.0 * np.mean([ps[k]["q"] for k in K1])
                           / (ps[0]["q"] + a_pr ** 2 * EPS_ASCENT_TAU * cell_t["eps0"]))
            A_rand = ((lam_pr / float(b0max_lam_tp))
                      if (b0max_lam_tp and b0max_lam_tp > 0) else None)
            out.append({"start_idx": int(j), "start_label": b0_labels[j],
                        "lambda_vstar_t": float(asc_t["lambda_vstar"]),
                        "n_iters_t": int(len(asc_t["traj"])),
                        "ascent_stop_t": asc_t["ascent_stop"],
                        "A_sham_M0": A_rand,
                        "history_at_t": True})
            continue
        asc = ascent(fwd, cell_p, b0, eps0, n_iters, start_idx=int(j))
        lam = float(asc["lambda_vstar"])
        A_sham = (lam / float(b0max_lam_tp)) if (b0max_lam_tp and b0max_lam_tp > 0) else None
        cos_sham = abs(float(np.dot(np.asarray(vstar_t, dtype=np.float64),
                                    np.asarray(asc["v"], dtype=np.float64))))
        out.append({"start_idx": int(j), "start_label": b0_labels[j],
                    "lambda_vstar": lam, "v": [float(x) for x in asc["v"]],
                    "ascent_stop": asc["ascent_stop"],
                    "vstar_argmax": int(asc["vstar_argmax"]),
                    "A_sham": A_sham, "cos_sham": cos_sham})
    return out


def matched_shams(fwd, cell_t, cell_p, b0, vstar_t, asc_t, lam_tp, b0max_lam_tp,
                  n_sham=3, m1=False):
    """TZ r6.7 §2/§4.2: S_sel — специфичность при выровненном усилии.
    sel_idx = top-n_sham по λ при t (из asc_t["cand_lam"][:32] — 32 столбца B0;
    pencil-элемент [32] в отбор не входит), исключая победителя (v0_idx<32), если
    он есть. Каждый: подъём N_ASCENT при t от b0[j] (v_start, те же гиперпараметры,
    что у v*) → λ при t' (M0, без шагов при t'); M1 (m1=True): ещё подъём
    N_ASCENT при t' (и для реала: подъём v*(t) при t'). Знаменатель у всех один:
    b0max_lam_tp. Никаких новых гиперпараметров — всё из config r6.5."""
    cand_lam_t = [float(x) for x in asc_t["cand_lam"][:32]]
    order = sorted(range(32), key=lambda j: -cand_lam_t[j])
    pool = [j for j in order
            if not (asc_t["v0_idx"] is not None and asc_t["v0_idx"] < 32
                    and j == asc_t["v0_idx"])]
    sel_idx = pool[:n_sham]
    L_idx, t = cell_t["L"], cell_t["t"]
    t_prime = 96 if t == 32 else 32
    a_p = cell_p["a_hi"]  # = a_hi_rel·hnorm_prime (cell_p собран как в stage_1d)
    z0, pwin_p = cell_t["z0"], cell_p["pwin"]
    Dden_p = a_p * a_p * EPS_ASCENT_TAU * cell_t["eps0"]  # = a_p²·τ·eps0(t) (как в pos_spec)

    def lam_k1_p(qs):
        return float(2.0 * np.mean([qs[k] for k in K1]) / (qs[0] + Dden_p))

    v_sham_t, lam_t_sham, n_iters_used, ascent_stops = [], [], [], []
    for j in sel_idx:
        asc_s = ascent(fwd, cell_t, b0, cell_t["eps0"], N_ASCENT, v_start=b0[j])
        v_sham_t.append(np.asarray(asc_s["v"], dtype=np.float64))
        lam_t_sham.append(float(asc_s["lambda_vstar"]))
        n_iters_used.append(int(len(asc_s["traj"])))
        ascent_stops.append(asc_s["ascent_stop"])
    lam_t_vstar = float(asc_t["lambda_vstar"])
    lam_t_ratio = ([float(l / lam_t_vstar) if lam_t_vstar > 0 else None
                    for l in lam_t_sham])
    A_sham_M0, A_sham_M1, v_sham_tp = [], [], []
    for j in range(n_sham):
        ps = fwd.probe(L_idx, t_prime, v_sham_t[j].astype(np.float32), a_p, z0, pwin_p)
        lam_tp_sham = lam_k1_p({k: ps[k]["q"] for k in range(H + 1)})
        A_sham_M0.append(float(lam_tp_sham / b0max_lam_tp))
        if m1:
            asc_tp = ascent(fwd, cell_p, b0, cell_t["eps0"], N_ASCENT,
                            v_start=v_sham_t[j])
            v_sham_tp.append(np.asarray(asc_tp["v"], dtype=np.float64))
            A_sham_M1.append(float(asc_tp["lambda_vstar"] / b0max_lam_tp))
    A_real_M1, n_iters_real_M1, real_M1_stop = None, None, None
    if m1:
        asc_rt = ascent(fwd, cell_p, b0, cell_t["eps0"], N_ASCENT, v_start=vstar_t)
        A_real_M1 = float(asc_rt["lambda_vstar"] / b0max_lam_tp)
        n_iters_real_M1 = int(len(asc_rt["traj"]))
        real_M1_stop = asc_rt["ascent_stop"]
    # v_norm (C2(б)): макс |‖v‖−1| по всем стартам и финалам (реал, sham_t, sham_tp)
    _all = [np.asarray(vstar_t, dtype=np.float64)] + list(v_sham_t) + list(v_sham_tp)
    v_norm_max_dev = float(max(abs(float(np.linalg.norm(x)) - 1.0) for x in _all))
    return {"sel_idx": [int(j) for j in sel_idx],
            "lam_t_ratio": lam_t_ratio,
            "A_sham_M0": A_sham_M0,
            "A_sham_M1": (A_sham_M1 if m1 else None),
            "n_iters_used": n_iters_used,
            "ascent_stop": ascent_stops,
            "v_norm_max_dev": v_norm_max_dev,
            "A_real_M1": A_real_M1,
            "n_iters_real_M1": n_iters_real_M1,
            "real_M1_ascent_stop": real_M1_stop}


def stage_1d(fwd, cell, b0, vstar, pos_spec_res, b0_labels=None):
    """Независимый подъём в t' (B0(t')-проба 32x2 + 8 ит.) + гейт
    lambda(v*;t') <= max(10*floor_q(t'), 0.3*lambda(v*_t';t'))."""
    L_idx, t = cell["L"], cell["t"]
    t_prime = 96 if t == 32 else 32
    # r4 (TZ r6 §3.13): амплитуда t' — амп-решетка клетки (recovery: 3e-4·‖h‖)
    a_p = cell["a_hi_rel"] * cell["hnorm_prime"]
    pwin_p = cell["pwin_prime"]
    # фикс. регуляризатор eps = 1e-2*eps0(t) (из pos-spec, N4); знаменатель = q0 + a'^2*eps
    eps_fixed = pos_spec_res["eps_fixed"]
    Dden_p = a_p * a_p * eps_fixed
    floor_p = cell["floor_q_prime"]

    def lam_k1_p(qs):
        return float(2.0 * np.mean([qs[k] for k in K1]) / (qs[0] + Dden_p))

    # 1. B0(t')-проба: 32 x 2 forward (центральные a_hi, фикс. eps)
    b0q_p = []
    Zp = [np.zeros((32, cell["z0"].shape[1])) for _ in range(H + 1)]  # r6.3 (в): dz при t' (pencil)
    for j in range(32):
        pr = fwd.probe(L_idx, t_prime, b0[j], a_p, cell["z0"], pwin_p)
        b0q_p.append({k: pr[k]["q"] for k in range(H + 1)})
        for k in range(H + 1):
            Zp[k][j] = pr[k]["dz"]  # r6.3 (в): сохранить dz (0 доп. форвардов)
    # r6.3 (в): pencil v0 при t' — 33-й кандидат, идентичное усилие с t-подъёмом
    # (контракт §3.11 п.4: «оба направления — максимизаторы СВОЕЙ позиции с идентичным
    # усилием 32+8»; r6.2 имел 32 кандидата при t' и 33 при t ⇒ знаменатель gap слабее).
    # 0 доп. форвардов: матрицы из B0(t')-батча (Zp), тот же eps_fixed.
    G_p = (b0.astype(np.float64) @ b0.astype(np.float64).T)
    C_p, O1_p, O2_p = matrices_from_Z(Zp, pwin_p, t_prime, a_p)
    v0_pencil_p, pencil_val_p = pencil_v0(O1_p, C_p, G_p, eps_fixed,
                                          b0.astype(np.float64))
    # r6.3 (в): gap_null (B0-пара, matched-effort, без подъёма) — report-диагностик:
    # направление, максимизирующее λ при t, оценено при t' против случайного t'-направления.
    # НЕ гейт в r6.3 (нет пререга; гейтом — следующая ревизия).
    lam_t = [float(2.0 * np.mean([cell["b0_q"][j][k] for k in K1])
              / (cell["b0_q"][j][0] + cell["a_hi"] ** 2 * eps_fixed)) for j in range(32)]
    lam_tp = [float(2.0 * np.mean([b0q_p[j][k] for k in K1])
               / (b0q_p[j][0] + Dden_p)) for j in range(32)]
    jbest = int(np.argmax(lam_t))
    gap_null = [lam_tp[jbest] / lam_tp[j] for j in range(32) if lam_tp[j] > 0]
    gap_null_p10 = float(np.percentile(gap_null, 10)) if gap_null else None
    gap_null_p50 = float(np.percentile(gap_null, 50)) if gap_null else None
    # 2. независимый подъём в t' (r6.3: 33 кандидата — идентично t).
    # ascent-объект: lam = 2*qbar/(q0 + a^2*tau*eps0_arg) — передать eps0_arg = eps0(t):
    # тогда tau*eps0_arg = eps_fixed = 1e-2*eps0(t) — объект ровно lambda^{K1,eps_fixed}(v; t'),
    # ТОТ ЖЕ eps, что у числителя gap (r5.2 B3: eps_fixed сюда передавать нельзя —
    # двойное применение tau давало знаменатель a^2*1e-4*eps0(t), gap до 100x занижен).
    cell_p = {"L": L_idx, "t": t_prime, "a_hi": a_p, "pwin": pwin_p,
              "z0": cell["z0"], "eps0": cell["eps0"], "b0_q": b0q_p,
              "floor_q": floor_p, "floor_q_prime": cell["floor_q"]}
    asc_p = ascent(fwd, cell_p, b0, cell["eps0"], N_ASCENT,
                   pencil_vec=v0_pencil_p, pencil_val=pencil_val_p)
    lam_vstar_tp = asc_p["lambda_vstar"]  # lambda(v*_t'; t') при eps = eps_fixed
    # 3. lambda(v*; t') — из pos-spec блока (0 доп. forward)
    lam_vstar_at_tp = pos_spec_res["lambda_K1_tprime_vstar"]
    # 5. тест-страж: т' мёртвая -> NOT_TESTABLE
    test_guard = bool(lam_vstar_tp <= FLOOR_FACTOR * floor_p)
    # 4. гейт
    bound = max(FLOOR_FACTOR * floor_p, GAP_MARGIN * lam_vstar_tp)
    gap = float(lam_vstar_at_tp / lam_vstar_tp) if lam_vstar_tp > 0 else None
    gate_pass = bool(lam_vstar_at_tp <= bound) if not test_guard else False
    # r6.3 (д): A-разложение (въедливый аудит §2, 0 доп. форвардов): A = λ(v*;t′)/
    # λ(B0max;t′) — перенос v* относительно НЕОПТИМИЗИРОВАННОГО B0-максимума при t′.
    # gap = A/gain_t′ — малый gap при A≈0.5 эквивалентен «подъём в t′ улучшил
    # B0-старт ≥ ~1.7×» (уточнение об оптимизаторе); report-only (НЕ гейт).
    b0max_lam_tp = float(max(lam_tp)) if lam_tp else None
    gain_tprime = (float(lam_vstar_tp / b0max_lam_tp)
                   if b0max_lam_tp and b0max_lam_tp > 0 else None)
    A_transfer = (float(lam_vstar_at_tp / b0max_lam_tp)
                  if b0max_lam_tp and b0max_lam_tp > 0 else None)
    # r6.3 (д): rel_gn(i)-профиль (аудит §6.10: power-лимит = итерационный кап при
    # НЕзатухающем градиенте, rel_gn ~ 0.4–0.85 на всех 16 ит.) — report-only
    rgs = [r["rel_gn"] for r in asc_p["traj"] if "rel_gn" in r]
    # TZ r6.5 (б): Sham-асцент (FPR-калибровка A + углового шума) — report-only.
    # A_real = A_transfer (λ(v*;t′)/λ(B0max;t′)); cos_real = |v*(t)·v*(t′)|.
    # A_Q = 100·#{A_sham < A_real}/3 (M3: A_Q≥75 ⇔ strict-max, FPR(H₀)=0.25).
    cos_real = abs(float(np.dot(np.asarray(vstar, dtype=np.float64),
                                np.asarray(asc_p["v"], dtype=np.float64))))
    sham_asc = sham_ascents(fwd, cell_p, b0, cell["eps0"], vstar, lam_tp,
                            asc_p["v0_idx"], b0max_lam_tp,
                            (b0_labels or ("top_pca" * 8 + "sample_null_space" * 8
                                            + "gqr" * 16)),
                            N_SHAM, N_ASCENT)
    sham_A = [s["A_sham"] for s in sham_asc]
    sham_cos = [s["cos_sham"] for s in sham_asc]
    A_Q = (100.0 * sum(1 for a in sham_A
                       if a is not None and A_transfer is not None and a < A_transfer)
           / N_SHAM if A_transfer is not None else None)
    cos_Q = 100.0 * sum(1 for c in sham_cos if c is not None and c < cos_real) / N_SHAM
    real_tprime_no_steps = bool(len(asc_p["traj"]) == 0)  # A_real = A_transfer (перенос v*(t) в t′, 0 шагов)
    # TZ r6.7 (§2/§4.2/§4.4): специфичность при выровненном усилии (matched effort).
    # S_sel: top-3 по λ(t) (исключая победителя) + подъём N_ASCENT при t + перенос
    # (M0) [+ подъём N_ASCENT при t′ (M1)]; реал в M0 = v*(t) с 0 шагов
    # (A_real = A_transfer), в M1 — подъём v*(t) при t′. S_rand: тот же отбор r6.5
    # (top-3 по λ при t′, исключая asc_p["v0_idx"] если < 32) + история при t
    # (только связка с r6.5, не тест). Знаменатель у всех один: b0max_lam_tp.
    asc_t = cell.get("ascent")
    r6_7_block = None
    if asc_t is not None and b0max_lam_tp and b0max_lam_tp > 0:
        ms = matched_shams(fwd, cell, cell_p, b0, vstar, asc_t, lam_tp,
                           b0max_lam_tp, N_SHAM, R67_M1)
        A_Q_sel_M0 = (100.0 * sum(1 for a in ms["A_sham_M0"]
                                  if a is not None and A_transfer is not None
                                  and a < A_transfer) / N_SHAM
                      if A_transfer is not None else None)
        A_Q_sel_M1 = (100.0 * sum(1 for a in ms["A_sham_M1"]
                                  if a is not None and ms["A_real_M1"] is not None
                                  and a < ms["A_real_M1"]) / N_SHAM
                      if ms["A_sham_M1"] is not None and ms["A_real_M1"] is not None
                      else None)
        strict_max = (bool(A_transfer is not None and all(
            a is not None and a < A_transfer for a in ms["A_sham_M0"]))
            if ms["A_sham_M0"] else None)
        strict_max_M1 = (bool(ms["A_real_M1"] is not None and all(
            a is not None and a < ms["A_real_M1"] for a in ms["A_sham_M1"]))
            if ms["A_sham_M1"] is not None else None)
        # S_rand (TZ r6.7 §2): тот же детерминированный отбор r6.5 + история при t
        sr = sham_ascents(fwd, cell_p, b0, cell["eps0"], vstar, lam_tp,
                          asc_p["v0_idx"], b0max_lam_tp,
                          (b0_labels or ("top_pca" * 8 + "sample_null_space" * 8
                                         + "gqr" * 16)),
                          N_SHAM, N_ASCENT, history_at_t=True, cell_t=cell)
        A_rand = [s["A_sham_M0"] for s in sr]
        A_Q_rand_M0 = (100.0 * sum(1 for a in A_rand
                                   if a is not None and A_transfer is not None
                                   and a < A_transfer) / N_SHAM
                       if A_transfer is not None else None)
        strict_max_rand = (bool(A_transfer is not None and all(
            a is not None and a < A_transfer for a in A_rand))
            if A_rand else None)
        r6_7_block = {
            "matched_sel": {
                "sel_idx": ms["sel_idx"],
                "lam_t_ratio": ms["lam_t_ratio"],
                "A_sham_M0": ms["A_sham_M0"],
                "A_Q_M0": A_Q_sel_M0,
                "A_sham_M1": ms["A_sham_M1"],
                "A_Q_M1": A_Q_sel_M1,
                "n_iters_used": ms["n_iters_used"],
                "ascent_stop": ms["ascent_stop"],
                "n_iters_real_M1": ms["n_iters_real_M1"],
                "real_M1_ascent_stop": ms["real_M1_ascent_stop"],
                "v_norm_max_dev": ms["v_norm_max_dev"],
            },
            "matched_rand": {
                "start_idx": [s["start_idx"] for s in sr],
                "A_sham_M0": A_rand,
                "A_Q_M0": A_Q_rand_M0,
                "n_iters_t": [s["n_iters_t"] for s in sr],
                "ascent_stop_t": [s["ascent_stop_t"] for s in sr],
                "note": ("только связка с r6.5: старты отбирались по λ ПРИ t′ "
                         "(преимущество против реала) — тестом не является"),
            },
            "A_real": A_transfer,
            "A_real_M1": ms["A_real_M1"],
            "strict_max": strict_max,
            "strict_max_M1": strict_max_M1,
            "strict_max_rand": strict_max_rand,
            # r6.5-машина в этом же прогоне (C0 сверяет с артефактом r6.5 post-hoc)
            "A_Q_r65_report_only": A_Q,
            "nonspecific_by_construction": True,
            "rule": ("A_Q_M0 = 100·#{A_sham_M0 < A_real}/3 (M3: ≥75 ⇔ строгий максимум, "
                     "FPR(H₀)=0.25); S_sel — top-3 по λ(t) (исключая победителя) + "
                     "N_ASCENT ит. при t + перенос (M0) [+N_ASCENT ит. при t′ (M1)]; "
                     "усилие выровнено на обоих этапах (TZ r6.7 §2/§3)"),
        }
    return {"t_prime": t_prime,
            "a_prime": a_p,  # r4: амплитуда t'-поисков (recovery-совместимо)
            # r6.4 (prep, отступление r6.3 MAJOR-1): C_p/O1_p (32×32) — матрицы
            # pencil'а при t' (из Zp = dz B0(t')-батча; raw dz — 2.4MB/клетка, не
            # влезает в артефакт). С b0 (saved) + eps_fixed (pos_spec) 33-й кандидат
            # пересчитывается disk-only: G_p = b0@b0ᵀ; pencil_v0(O1_p, C_p, G_p,
            # eps_fixed, b0). (В r6.3-прогоне 33-й кандидат вычислялся, но ни dz ни
            # матрицы в артефакт не записаны — A3-верификация r6.3 — по логам 16/16;
            # с r6.4 — disk-only.)
            "probe_b0_tprime": b0q_p,
            "probe_b0_tprime_C": C_p.tolist(),
            "probe_b0_tprime_O1": O1_p.tolist(),
            "ascent_tprime": {"vstar_argmax": asc_p["vstar_argmax"],
                              "vstar_tprime_sha": sha_vec(asc_p["v"]),
                              "lambda_vstar_tprime": lam_vstar_tp,
                              "traj": asc_p["traj"],
                              # r6.3 (д): точный stop (аудит §6.7: summary брал len(traj))
                              "early_stop_iter": asc_p["early_stop_iter"],
                              "rel_gn_last": (float(rgs[-1]) if rgs else None),
                              "ascent_stop": asc_p["ascent_stop"],
                              "ascent_not_converged": asc_p["ascent_not_converged"],
                              "ascent_converged": asc_p["ascent_converged"],
                              # r6.4 (prep): v0-поля t'-подъёма (симметрия с t-подъёмом;
                              # r6.3 их не сохранял — MAJOR-1)
                              "v0_idx": asc_p.get("v0_idx"),
                              "v0_pencil_used": asc_p.get("v0_pencil_used"),
                              "pencil_v0": (v0_pencil_p.tolist()
                                            if v0_pencil_p is not None else None),
                              "pencil_val": (float(pencil_val_p)
                                             if pencil_val_p is not None else None),
                              "v0_recheck": asc_p.get("v0_recheck"),
                              "cand_lam_tprime": asc_p.get("cand_lam"),  # r6.4 (в): 32 изм.
                              # B0(t′)-пробы + 1 pencil-сертификат (m1)
                              # TZ r6.4 (а): позиция-робастность (principal angles).
                              # cos = |v*(t)ᵀv*(t′)| из v*(t) (vstar — ascent.v) и v*(t′)
                              # (asc_p["v"]); оба unit; знак-гейдж — модуль. Gate 0.95 —
                              # PROVISIONAL до r6.5-Sham (m6). Исход «v*(t′) не сдвинулся»
                              # (нет принятых шагов, в т.ч. eta_floor i=1): cos против
                              # СТАРТА; интерпретация — «выровнено с лучшим t′-кандидатом»
                              # (m5). Ревью артефакта r6.4 MINOR-1: флаг = «нет принятых
                              # шагов» (len(traj)==0), НЕ «rel-stop на i=1» (r6.4-прогон —
                              # старая семантика, артефакт заморожен; фикс — r6.5).
                              "pos_robustness": {
                                  "cos": abs(float(np.dot(
                                      np.asarray(vstar, dtype=np.float64),
                                      np.asarray(asc_p["v"], dtype=np.float64)))),
                                  "cos_gate": COS_GATE,
                                  "pass": bool(abs(float(np.dot(
                                      np.asarray(vstar, dtype=np.float64),
                                      np.asarray(asc_p["v"], dtype=np.float64))))
                                      >= COS_GATE),
                                  "vstar_tprime_is_start": bool(len(asc_p["traj"]) == 0),
                                  "gate_status": "PROVISIONAL до r6.5-Sham-калибровки (m6)"}},
            "b0max_lam_tprime": b0max_lam_tp,  # r6.3 (д): λ(B0max;t′) — база A
            "gain_tprime": gain_tprime,         # λ(v*_t′;t′)/λ(B0max;t′)
            "A_transfer": A_transfer,          # A = gap·gain_t′ (отчёт, не гейт)
            "gap_null": {"p10": gap_null_p10, "p50": gap_null_p50,
                         "jbest_t": jbest,  # r6.3 (в): report-диагностик (НЕ гейт)
                         "rule": "B0-пара matched-effort, без подъёма; гейтом — след. ревизия"},
            "lambda_vstar_at_tprime": lam_vstar_at_tp,
            "gap": gap,
            "r6_7": r6_7_block,  # TZ r6.7: matched effort (S_sel/S_rand/M1)
            "gate": {"margin": GAP_MARGIN,
                     "floor_term": FLOOR_FACTOR * floor_p,
                     "best_term": GAP_MARGIN * lam_vstar_tp,
                     "bound": bound,
                     "pass": gate_pass},
            "near_threshold_flag": bool(gap is not None and GAP_MARGIN < gap <= GAP_NEAR),
            "test_guard": test_guard,
            "testable": bool(lam_vstar_tp > FLOOR_FACTOR * floor_p),
            "vstar_tprime": asc_p["v"].tolist(),
            # TZ r6.5 (б): Sham-асцент (FPR-калибровка A + углового шума) — report-only
            "sham_fpr": {
                "n_sham": N_SHAM,
                "rule": ("top-3 B0 по cand_lam_tprime, исключив v0_idx (<32); "
                         "n_iters=N_ASCENT; старт = заданный B0 (не pencil/argmax)"),
                "ascents": sham_asc,
                "A_real": A_transfer,
                "cos_real": cos_real,
                "A_Q": A_Q,
                "cos_Q": cos_Q,
                "would_be_1d_pass_sham": (bool(A_Q >= 75)
                                          if A_Q is not None else None),
                "real_tprime_no_steps": real_tprime_no_steps,
                "status": "report-only (r6.5); драйвером — r6.6 (св. пререг)"}}


# ============================================================ floor (TZ §3.9), G-zero (TZ §3.8)
def measure_floor(fwd, cell, b0):
    """per (doc, L, t): a_floor = 1e-9*||h_t||, 2 forward (центральные, dir = b0[0]).
    floor_q = max(measured, q_quant), q_quant = ULP32²·E_p[z_t²] (r6.3 (г), без p_max).
    r4 (TZ r6 §3.5): хранит ВСЕ q_k и κ_k (k=0..8) — S_floor,k(b0[0]) бесплатно.
    При a_floor сигнал ~1e-19 ≪ floor — статистика = чистый шум механизма (замер).
    """
    L_idx, t = cell["L"], cell["t"]
    a_floor = A_FLOOR_REL * cell["hnorm"]
    pr = fwd.probe(L_idx, t, b0[0], a_floor, cell["z0"], cell["pwin"])
    q_meas = pr[0]["q"]
    zmax = float(np.max(np.abs(cell["z0"][t].double().cpu().numpy())))  # r3 C3
    pmax = float(np.max(cell["pwin"][t]))
    # r6.3 (г): q_quant = ULP32²·E_p[z²] (оценка, БЕЗ p_max — Var_p(x) ≤ max x_i², p_max
    # ни в bound ни в оценке; r6.2 (ULP·zmax)²·pmax занижен при p_max≪1, завышен при p_max≫1).
    # zmax/pmax остаются в артефакте (провенанс), в формулу не входят.
    z_t = cell["z0"][t].double().cpu().numpy()
    p_t = cell["pwin"][t]
    q_quant = (ULP32 ** 2) * float(p_t @ (z_t ** 2))
    return {"measured": q_meas, "quant": q_quant, "used": max(q_meas, q_quant),
            "zmax_t": zmax, "pmax_t": pmax, "a_floor": a_floor,
            "per_k": {"q": [float(pr[k]["q"]) for k in range(H + 1)],
                      "kappa": [float(pr[k]["kappa"]) for k in range(H + 1)]},  # r4
            "md5": md5_tensor(pr["zplus"])}


def kappa_gate_r63(D_lo, D_hi, s_vals_hi, floor_q):
    """TZ r6.3 (а): κ-гейт — a-scale дискриминатор природы асимметрии (D_hi/D_lo).
    S_floor структурно НЕ шумовая шкала s_k (въедливый аудит r6 §4): член
    2a³Cov_p(u,w) сокращается тождественно в ± асимметрии, и в малом-δ режиме
    (q_k у пола) S_floor ≡ O(δ³) ≈ 0 ⇒ 3·S_floor ≈ 0 ⇒ гейт вырождается в s_k>0.5
    (r6: 4 клетки c1/c4/c12/c14 — артефакты разрешения хвоста окна, воспроизведено на
    строго линейном отклике: s/S ~ 10⁴). Дискриминатор D_k(a) = |2κ_k(a)−q_k(a)|
    на обеих амплитудах (уже сохранены — 0 доп. форвардов):
    - аддитивный шум/пол: D_hi/D_lo ≈ 1 (амплитудно-независимый);
    - систематика ∝ q (a²): ≈ (a_hi/a_lo)² ≈ 11.1;
    - истинная нелинейность (a³): ≈ (a_hi/a_lo)³ ≈ 37.04.
    Чистая функция (S16). Входы per k: D_lo/D_hi (абс. при a_lo/a_hi),
    s_vals_hi (отн. при a_hi: D_hi/max(q_hi,floor)), floor_q. Правило:
    - решательный (доказательство амплитудно-зависимой нелинейности):
      s_hi,k > KAPPA_ABS И r_D,k = D_hi,k/max(D_lo,k, floor_q) >= R_D_SYS (6.75);
    - внутриоконный решательный k ∈ KAPPA_WINDOW → blocked (NOT_TESTABLE);
    - шумовой (s_hi > 0.5, r_D < R_D_SYS) — report-only (kappa_noise_unresolved_k);
      внутриоконный шумовой → kappa_noise_window_k (НЕ блокирует; метка реанализа).
    Возврат: (flags {str(k): bool решательный}, noise [k], blocked: bool,
    noise_window [k])."""
    flags, noise, noise_window = {}, [], []
    blocked = False
    for k in range(H + 1):
        sk = s_vals_hi[str(k)]
        if sk <= KAPPA_ABS:
            flags[str(k)] = False
            continue
        r_d = D_hi[str(k)] / max(D_lo[str(k)], floor_q)
        if r_d >= R_D_SYS:
            flags[str(k)] = True
            if k in KAPPA_WINDOW:  # r6-семантика: решательный в окне → blocked
                blocked = True
        else:  # шумовой (амплитудно-независимая асимметрия) — report-only
            flags[str(k)] = False
            noise.append(k)
            if k in KAPPA_WINDOW:
                noise_window.append(k)
    return flags, noise, blocked, noise_window

def _analytic_s_floor(z0, pwin, t, floor_q):
    """r6.3 (г): поправленная аналитическая квант-граница
    A'_k = 5·(ULP32·zmax_k)²/floor = 2.5·A_k(r6.1) для ВСЕХ k, БЕЗ p_max (r6.2 имел
    ×pmax_k — Var_p(x) ≤ max x_i², p_max ни в bound ни в оценке; множитель 5 верен:
    2·½·(2ε)² + ε² = 5ε²). Чистая, 0 forward: zmax_k = max|z_{t+k}|. Чистая, 0 forward.
    Статус — диагностик (НЕ порог): analytic_bound_violated_k, S/A'."""
    out = []
    for k in range(H + 1):
        zmax_k = float(np.max(np.abs(z0[t + k].double().cpu().numpy())))
        out.append(5.0 * (ULP32 * zmax_k) ** 2 / floor_q)
    return out


def measure_s_floor(hi, cell, floor_q):
    """r6.2 (TZ r6.2 (в)): S_floor,k = ± асимметрия на a_hi из verify-пробы
    (z⁺/z⁻/z⁰ уже на руках — 0 доп. форвардов):
    S'_k = |2·(κ⁺_k−κ⁻_k) − (q⁺_one,k − q⁻_one,k)| / max(q_k, floor).
    Для чисто линейного отклика (z⁺−z⁰ = −(z⁻−z⁰)) q⁺_one = q⁻_one, κ⁺ = κ⁻ ⇒
    асимметрия = 0; остаток = нелинейность + шум при a_hi (нелинейность гейтится
    L1/L2 отдельно ⇒ при их прохождении остаток — преимущественно шум).
    a_floor-прогон 18 направлений исключён (−576 ф.-э./прогон; a_floor = 1e-9·‖h‖
    — sub-ULP, разреженное возмущение, НЕ «уменьшенная копия рабочего замера»).
    R1 degenerate-гард (редеплоирован): асимметрия бит-идентично 0 (все k) →
    S_floor,k := A'_k + флаг S_floor_degenerate_k (направление консервативное)."""
    S = [abs(2.0 * (hi["kappa"][str(k)] - hi["kappa_minus"][str(k)])
             - (hi["q_plus_one"][str(k)] - hi["q_minus_one"][str(k)]))
         / max(hi["q"][str(k)], floor_q) for k in range(H + 1)]
    kappa_asym = [abs(hi["kappa"][str(k)] - hi["kappa_minus"][str(k)])
                  / max(hi["q"][str(k)], floor_q) for k in range(H + 1)]
    qone_asym = [abs(hi["q_plus_one"][str(k)] - hi["q_minus_one"][str(k)])
                 / max(hi["q"][str(k)], floor_q) for k in range(H + 1)]
    analytic = _analytic_s_floor(cell["z0"], cell["pwin"], cell["t"], floor_q)
    deg = []
    if all(s == 0.0 for s in S):  # бит-идентично 0 — degenerate-гард
        S = list(analytic)
        deg = list(range(H + 1))
        mode = "degenerate"
    else:
        mode = "asym_hi"
    return {"per_k": [float(s) for s in S], "degenerate_k": deg, "mode": mode,
            "kappa_asym_per_k": [float(x) for x in kappa_asym],
            "qone_asym_per_k": [float(x) for x in qone_asym],
            "analytic_per_k": analytic}  # r6.2: A'_k (5·); r6.1-значения (2·) — в доках


def g_zero(fwd, L23, t, v, a):
    """Патч выхода слоя 23 (последний) в позиции t: после него только per-position
    final-norm + head -> логиты t+k (k>=1) НЕ зависят от t (свойство графа).
    Гейт: max_k ||dz_{t+k}|| <= 1e-6."""
    d = torch.as_tensor((a * v).astype(np.float32), device=DEVICE)  # r3 C3
    zp = fwd.fwd(L23, t, d)
    zm = fwd.fwd(L23, t, -d)
    mx = 0.0
    per_k = {}
    for k in range(1, H + 1):
        dz = (zp[t + k].double().cpu().numpy() - zm[t + k].double().cpu().numpy()) / 2.0
        nrm = float(np.linalg.norm(dz))
        per_k[str(k)] = nrm
        mx = max(mx, nrm)
    return {"max_dz_fut": mx, "per_k": per_k, "gate_ok": bool(mx <= 1e-6)}


# ============================================================ secondary (TZ §3.7) и 1c, cext_ref
def secondary_k2(fwd, cell, b0, eps0):
    """Обратный split-half (отчёт): подъём симметрично на K2 — ТО ЖЕ функция ascent
    (r6: оба подъёма — одна функция), window=K2. v0_K2 = argmax B0 по lambda_K2
    (из b0_q, 0 fwd). r4: backtracking + rel-stop + η-floor — те же правила, что
    для K1-подъёма."""
    asc2 = ascent(fwd, cell, b0, eps0, N_ASCENT, window=K2)
    return {"v0_idx": asc2["v0_idx"], "v0_sha256": asc2["v0_sha256"],
            "v0_lambda_K2": asc2["v0_lambda_obj"],  # λ(v0) объекта K2
            "v0_recheck": asc2["v0_recheck"],
            "vstar_argmax": asc2["vstar_argmax"],
            "lambda_vstar_K2": asc2["lambda_vstar"],
            "vstar_sha": sha_vec(asc2["v"]), "traj": asc2["traj"],
            "ascent_stop": asc2["ascent_stop"],
            "early_stop_iter": asc2["early_stop_iter"],
            "ascent_converged": asc2["ascent_converged"]}


def nonlin_probe_1c(fwd, cell, b0, vstar=None):
    """Отчёт: 32 направления B0 (+ v* — r3 U2: единственный вектор, входящий в вердикт,
    обязан иметь q(a)-кривую за пределами a_hi — «v* линеен до 3e-3?») x 2 доп. амплитуды
    (3e-3, 1e-2)*||h|| x 2 forward. q(a)-кривая (с a_lo/a_hi из батча) + асимметрия
    q(+a)/q(-a) (one-sided, из тех же fwd)."""
    L_idx, t = cell["L"], cell["t"]
    out = {}
    # r3 U2: v* — отдельный слот "vstar" (цена +4 ф.-э./клетку)
    dirs = [(j, b0[j]) for j in range(32)]
    if vstar is not None:
        dirs.append(("vstar", np.asarray(vstar, dtype=np.float64)))
    for rel in PROBE_AMPS_REL:
        a = rel * cell["hnorm"]
        for j, vec in dirs:
            d = torch.as_tensor((a * vec).astype(np.float32), device=DEVICE)  # r3 C3
            zp = fwd.fwd(L_idx, t, d)
            zm = fwd.fwd(L_idx, t, -d)
            key = f"{j}_{rel}"
            qs = {}
            for k in range(H + 1):
                dzc = (zp[t + k].double().cpu().numpy() - zm[t + k].double().cpu().numpy()) / 2.0
                dzp = zp[t + k].double().cpu().numpy() - cell["z0"][t + k].double().cpu().numpy()
                dzm = cell["z0"][t + k].double().cpu().numpy() - zm[t + k].double().cpu().numpy()
                p = cell["pwin"][t + k]
                qs[str(k)] = {"q_central": float(p @ (dzc * dzc) - (p @ dzc) ** 2),
                              "q_plus": float(p @ (dzp * dzp) - (p @ dzp) ** 2),
                              "q_minus": float(p @ (dzm * dzm) - (p @ dzm) ** 2)}
            out[key] = qs
    return out


def cext_ref(fwd, jcache, doc, z0, pwin, L12, t, a_hi, eps0):
    """C-extremes reference (report-only, TZ §3.12): 16 kэш-направлений per док
    (top-8+bottom-8 nonzero-C по C = J_R P128 J_R^T в U128-пространстве; направление в
    R^1024 = J_R^T u, нормировано) x 2 forward (a_hi, L12, t=32). Метка:
    cext_ref_L12_U128cache (direction-only bridge; P — полный вокабуляр AT2e —
    НЕ сравниваемо с AT2d U128-pooled gbar по числам)."""
    key = (doc, 0, 127 - t)  # jcache-builder exp27b: (dom, si, 127-pos) — AT2d f2a_inv
    JR = np.asarray(jcache["JR"][key].numpy(), dtype=np.float64)  # (128, 1024)
    P128 = np.asarray(jcache["P128"][key].numpy(), dtype=np.float64)  # (128,)
    # r6.3 (з): вычет gauge-моды (diag(p) − ppᵀ; E-33r: топ-8 diag(p) — align 0.85–0.99,
    # в AT2e-full-vocab P дают q≈0 — референс почти вырожденный)
    P128c = np.diag(P128) - np.outer(P128, P128)
    C = JR @ P128c @ JR.T  # (128, 128)
    w, u = np.linalg.eigh((C + C.T) / 2.0)
    wmax = float(np.abs(w).max())
    nz = list(np.where(np.abs(w) > 1e-10 * wmax)[0])
    top8 = nz[-8:] if len(nz) >= 8 else nz
    bot8 = nz[:8] if len(nz) >= 8 else nz
    idxs = list(dict.fromkeys(list(bot8) + list(top8)))[:16]
    dirs = []
    for j in idxs:
        dir1024 = JR.T @ u[:, j]
        n = float(np.linalg.norm(dir1024))
        if n < 1e-6:
            continue
        dirs.append((int(j), (dir1024 / n).astype(np.float32)))  # r3 U3: пара (idx, vec)
    out = []
    for j, v in dirs:
        probe = fwd.probe(L12, t, v, a_hi, z0, pwin)
        qs = {k: probe[k]["q"] for k in range(H + 1)}
        rec = {"dir_idx": j, "eig": float(w[j]),  # r3 U3: метка по СВОЕМУ индексу
               "q": {str(k): qs[k] for k in range(H + 1)},
               "lambda_K1_tau": {str(tau): float(2.0 * np.mean([qs[k] for k in K1])
                                    / (qs[0] + a_hi * a_hi * tau * eps0)) for tau in TAUS},
               "lambda_K2_tau": {str(tau): float(2.0 * np.mean([qs[k] for k in K2])
                                    / (qs[0] + a_hi * a_hi * tau * eps0)) for tau in TAUS},
               "lambda_full_tau": {str(tau): lambda_full(qs[0], qs, a_hi, tau, eps0)
                                   for tau in TAUS}}
        rec["rho"] = (float(np.mean([qs[k] for k in range(1, H + 1)]) / qs[0])
                      if qs[0] > 1e-30 else None)
        out.append(rec)
    return {"label": "cext_ref_L12_U128cache", "n_dirs": len(out), "per_dir": out}

# ============================================================ вердикты (TZ §5) — чистые функции
def cell_verdict(c):
    """Per-cell вердикт по сохранённым метрикам (чистая функция; reanalysis-friendly).
    Приоритет: NOT_TESTABLE -> FOUND -> SHO -> POSITION_GENERIC -> REDUNDANT -> NOT_FOUND."""
    v = c
    if (not v["verify"]["linear"]["ok"] or not v["verify"]["denom_gate_cell"]
            or not v["verify"]["companion_ok"]
            or v["verify"].get("fallback_grid_triggered")
            or (v.get("stage1d") and v["stage1d"]["test_guard"])):
        return "NOT_TESTABLE"
    rank1_k1 = sum(1 for tau in (str(t) for t in TAUS) if v["rank"]["K1"][tau] == 1)
    rank1_k2 = sum(1 for tau in (str(t) for t in TAUS) if v["rank"]["K2"][tau] == 1)
    rho = v["verify"]["rho"]
    p90_ref = v["rho_ref_p90"]
    signature = bool((rho is not None and p90_ref is not None and rho > p90_ref)
                     or (not v["verify"]["denom_gate_vstar"]))
    is_1d_eligible = bool(v.get("pos_spec") is not None
                         and rank1_k1 >= 2 and signature)
    if is_1d_eligible:
        ps = v["pos_spec"]
        if not ps["screen_ok"]:
            return "POSITION_GENERIC"  # early-exit, 1d не гоняется
        s1d = v["stage1d"]
        if s1d["gate"]["pass"]:
            return "FOUND" if rank1_k2 >= 2 else "SHORT_HORIZON_ONLY"
        return "POSITION_GENERIC"
    # REDUNDANT: companion OK, rank-1 K1 >= 2/3, q_t(a_lo) > 10*floor, rho-rank в [p10,p90]
    if (rank1_k1 >= 2 and v["verify"]["denom_gate_vstar"]
            and v["rho_rank"] is not None
            and v["rho_rank"] >= v["rho_ref_p10"] and v["rho_rank"] <= v["rho_ref_p90"]):
        return "REDUNDANT"
    return "NOT_FOUND"


def global_verdict(cells):
    """Global по 16 клеткам (ПОСЛЕ стадии 1d). Приоритет:
    SCRATCHPAD_CANDIDATE -> POSITION_GENERIC_DOMINANT -> REDUNDANT_DOMINANT ->
    DEAD_WEIGHT -> NOT_FOUND_IN_SUBSPACE -> NOT_RESOLVED."""
    vs = [c["verdict"] for c in cells]
    found = [c for c in cells if c["verdict"] == "FOUND"]
    sho = [c for c in cells if c["verdict"] == "SHORT_HORIZON_ONLY"]
    n_found_sho = len(found) + len(sho)
    docs_found = {c["doc"] for c in found + sho}
    n_pg = sum(1 for v in vs if v == "POSITION_GENERIC")
    n_red = sum(1 for v in vs if v == "REDUNDANT")
    n_ok8 = sum(1 for c in cells
                if c["verify"]["denom_gate_cell"] and c["verify"]["companion_ok"]
                and c["verdict"] != "NOT_TESTABLE")
    # DEAD_WEIGHT (r5.2: по тексту §5 — q_t И q̄_fut ниже пола для ВСЕХ v ∈ B0 ∪ {v*},
    # при a_hi — первичная амплитуда; данные: v* из verify, B0 — max-а по батчу)
    n_dw = sum(1 for c in cells
               if (c["verify"]["per_amp"]["a_hi"]["q"]["0"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["verify"]["per_amp"]["a_hi"]["qbar_fut"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qt_ahi_max"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qbar_fut_max"] <= FLOOR_FACTOR * c["floor"]["used"]))
    if n_found_sho >= 4 and len(found) >= 2 and len(docs_found) >= 2:
        return "SCRATCHPAD_CANDIDATE"
    if n_found_sho == 0 and n_pg >= 8:
        return "POSITION_GENERIC_DOMINANT"
    if n_found_sho == 0 and n_red >= 8:
        return "REDUNDANT_DOMINANT"
    if n_found_sho == 0 and n_dw >= 8:  # r3 минор: FOUND/SHO первее (приоритет §5)
        return "DEAD_WEIGHT"
    if n_found_sho == 0 and n_ok8 >= 8 and n_pg < 8 and n_red < 8:
        return "NOT_FOUND_IN_SUBSPACE"
    return "NOT_RESOLVED"


def global_verdict_r6(cells):
    """r6-дерево (TZ r6 §5): r5.2 + SUB_THRESHOLD_FOUND (после SCRATCHPAD, до
    n_found_sho=0-веток; DEAD_WEIGHT — как в r5.2). Чистая функция (reanalysis-friendly,
    r6.3 (ж): возвращает тезис «вердикты = чистая функция метрик» для r6-дерева)."""
    vs = [c["verdict"] for c in cells]
    found = [c for c in cells if c["verdict"] == "FOUND"]
    sho = [c for c in cells if c["verdict"] == "SHORT_HORIZON_ONLY"]
    n_found_sho = len(found) + len(sho)
    docs_found = {c["doc"] for c in found + sho}
    n_pg = sum(1 for v in vs if v == "POSITION_GENERIC")
    n_red = sum(1 for v in vs if v == "REDUNDANT")
    n_ok8 = sum(1 for c in cells
                if c["verify"]["denom_gate_cell"] and c["verify"]["companion_ok"]
                and c["verdict"] != "NOT_TESTABLE")
    n_dw = sum(1 for c in cells
               if (c["verify"]["per_amp"]["a_hi"]["q"]["0"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["verify"]["per_amp"]["a_hi"]["qbar_fut"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qt_ahi_max"] <= FLOOR_FACTOR * c["floor"]["used"]
                   and c["b0_qbar_fut_max"] <= FLOOR_FACTOR * c["floor"]["used"]))
    if n_found_sho >= 4 and len(found) >= 2 and len(docs_found) >= 2:
        return "SCRATCHPAD_CANDIDATE"
    if n_found_sho >= 1 and len(found) >= 1 and len(docs_found) >= 1:  # r6
        return "SUB_THRESHOLD_FOUND"
    if n_found_sho == 0 and n_pg >= 8:
        return "POSITION_GENERIC_DOMINANT"
    if n_found_sho == 0 and n_red >= 8:
        return "REDUNDANT_DOMINANT"
    if n_found_sho == 0 and n_dw >= 8:
        return "DEAD_WEIGHT"
    if n_found_sho == 0 and n_ok8 >= 8 and n_pg < 8 and n_red < 8:
        return "NOT_FOUND_IN_SUBSPACE"
    return "NOT_RESOLVED"


def stage1b_verdict(null_cells, trained_global, trained_cells=None):
    """1b (условно): LEARNING / ARCHITECTURE / NULL_NOT_TESTABLE.
    r4 m9 + r5 U1: null-сравнение — по rank/lambda + 1d + weak-скрину ИДЕНТИЧНОГО
    поиска. r6.3 (к): subset-matched критерий — null rate vs trained rate на тех же
    4 клетках (L12, t32), не «≥1/4 vs ≥4/16» (асимметрия: per-cell 0.25 ⇒ ≥1/4 с
    вероятностью ~68%). ARCHITECTURE ⟺ null воспроизвёл (≥1) И null rate ≥ trained rate
    на том же подмножестве."""
    if trained_global != "SCRATCHPAD_CANDIDATE":
        return None
    pre_fail = [c for c in null_cells if c.get("null_not_testable")]
    if pre_fail and len(pre_fail) == len(null_cells):
        return "NULL_NOT_TESTABLE"  # отклик null в шумовом поле (все пред-замеры ниже пола)
    reproduced = [c for c in null_cells
                  if c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY")]
    if len(reproduced) < 1:
        return "LEARNING"  # null не воспроизвёл сигнал
    # r6.3 (к): subset-matched (те же 4 клетки L12/t32)
    if trained_cells is not None:
        tr = [c for c in trained_cells
              if c.get("amplitude_grid", "primary") == "primary"
              and c["L"] == 12 and c["t"] == 32]
        tr_found = [c for c in tr if c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY")]
        n_null, n_tr = len(null_cells), len(tr)
        null_rate = len(reproduced) / n_null if n_null else 0.0
        tr_rate = len(tr_found) / n_tr if n_tr else 0.0
        if null_rate < tr_rate:
            return "LEARNING"  # null хуже trained на тех же клетках
    return "ARCHITECTURE"  # null воспроизвёл кандидата тем же усилием


# ============================================================ per-cell пайплайн
def run_cell(fwd, doc, L, t, cell_id, z0, hs, floor_map, floor_global,
             force_pos_spec=False, sibling=None, force_1d=False,
             a_lo_rel=A_LO_REL, a_hi_rel=A_HI_REL, grid="primary"):
    """Полный per-cell пайплайн стадии 1 (TZ §3.2-3.11). Возвращает cell-record.
    floor_map: {(doc,L,t): floor-замер} (pre-pass, TZ §3.9, r5.2 M6: дедупликация —
    16 уникальных (doc,L,t), не 32); floor_global: max по 16 — верхняя граница для
    ВСЕХ гейтов (r3 M3). Стадия 1d: floor per (doc,L,t') (§3.11.5 — НЕ глобальный).
    sibling (для t96-клеток): {"refs": random-референс sibling (doc,L,32), "eps0": eps0 sibling}
    — pos-spec-референс в t'=32 берётся от него (0 forward, r5; r5.2 B4: shared-фрейм).
    force_1d: смок-режим (M2) — стадия 1d гоняется безусловно (скрин — научный исход,
    смок проверяет пайплайн). r4 (TZ r6 §3.13): grid — amplitude_grid (primary:
    {3e-4, 1e-3}·‖h‖ | recovery: {1e-4, 3e-4}·‖h‖); fallback-правило (r5 F3) —
    ТОЛЬКО primary (r9 N1: порог 100 амплитудно-специфичен, q ∝ a²).
    """
    L_idx = L
    t_prime = 96 if t == 32 else 32
    hL = hs[L_idx]
    h_t = hL[t].double()
    hnorm = float(h_t.norm())
    hnorm_prime = float(hL[t_prime].double().norm())
    pwin = make_pwin(z0, t)
    pwin_prime = make_pwin(z0, t_prime)
    a_lo = a_lo_rel * hnorm
    a_hi = a_hi_rel * hnorm
    logline(f"cell {cell_id} ({doc} L{L} t{t}): hnorm={hnorm:.4f} hnorm'={hnorm_prime:.4f} "
            f"a_lo={a_lo:.3e} a_hi={a_hi:.3e}")

    # B0 + floor (pre-pass, TZ §3.9, r5.2 M6: 16 уникальных (doc,L,t)-замеров; гейты —
    # floor_global = max по 16 (r3 M3); стадия 1d — floor per (doc,L,t') (§3.11.5))
    b0, b0_checks, b0_labels, b0_gqr_seed = b0_full(doc, L_idx, cell_id, hL)
    floor_t = floor_map[(doc, L_idx, t)]
    floor_tp = floor_map[(doc, L_idx, t_prime)]
    if (not b0_checks["gqr_orth_max_dev"] < 1e-9
            or not b0_checks["top_orth_max_dev"] < 1e-9
            or not b0_checks["bot_orth_max_dev"] < 1e-9
            or not b0_checks["norm_max_dev"] < 1e-9
            or not b0_checks["norm_f32_max_dev"] < 1e-6):
        logline(f"cell {cell_id}: B0-проверки FAIL {b0_checks}")
    # B0-пробный батч: 32 x 2 амплитуды x 2 forward = 128 forward
    Z_hi = [np.zeros((32, z0.shape[1])) for _ in range(H + 1)]
    b0q_lo, b0q_hi = [], []
    md5_det = {}
    for j in range(32):
        pr_lo = fwd.probe(L_idx, t, b0[j], a_lo, z0, pwin)
        pr_hi = fwd.probe(L_idx, t, b0[j], a_hi, z0, pwin)
        b0q_lo.append({k: pr_lo[k]["q"] for k in range(H + 1)})
        b0q_hi.append({k: pr_hi[k]["q"] for k in range(H + 1)})
        for k in range(H + 1):
            Z_hi[k][j] = pr_hi[k]["dz"]
        if j < 2:
            md5_det[f"b0j{j}_hi"] = md5_tensor(pr_hi["zplus"])
    C_hi, O1_hi, O2_hi = matrices_from_Z(Z_hi, pwin, t, a_hi)
    G = (b0.astype(np.float64) @ b0.astype(np.float64).T)
    eps0 = eps0_generalized(C_hi, G)
    pencil = pencil_report(O1_hi, C_hi, G, TAU_PRIMARY * eps0)
    # r6.2 (TZ r6.2 (а)): pencil v0 — 33-й v0-кандидат (0 форвардов: матрицы из
    # B0-батча). λ(pencil v0) = pencil_report (тот же transform; assert — сверка).
    v0_pencil, pencil_val = pencil_v0(O1_hi, C_hi, G, TAU_PRIMARY * eps0,
                                      b0.astype(np.float64))
    assert abs(pencil_val - pencil) <= 1e-9 * max(1.0, abs(pencil)), \
        (f"pencil v0: λ={pencil_val:.6e} != pencil_report={pencil:.6e} — "
         f"bug трансформации (одна матрица)")
    logline(f"cell {cell_id}: pencil v0 λ={pencil_val:.6e} (pencil_report="
            f"{pencil:.6e}, |Δ|={abs(pencil_val - pencil):.2e})")
    b0_qt_alo_median = float(np.median([b0q_lo[j][0] for j in range(32)]))
    b0_qt_alo_max = float(max(b0q_lo[j][0] for j in range(32)))
    # DEAD_WEIGHT-термины (r5.2: по тексту §5 — ВСЕ v ∈ B0 ∪ {v*}, при a_hi):
    b0_qt_ahi_max = float(max(b0q_hi[j][0] for j in range(32)))
    b0_qbar_fut_max = float(max(np.mean([b0q_hi[j][k] for k in range(1, H + 1)])
                                for j in range(32)))
    fallback_triggered = bool(grid == "primary" and
                              b0_qt_alo_median / max(floor_global, 1e-30) < 100.0)
    if fallback_triggered:
        logline(f"cell {cell_id}: fallback-ПРАВИЛО срабатывает "
                f"(median q_t(a_lo)/floor = {b0_qt_alo_median / floor_global:.1f} < 100) — "
                f"клетка NOT_TESTABLE; сама сетка (1e-3, 3e-3) НЕ реализована — декларация "
                f"TZ §3.5 r5.2 (pre-meas r3: запас 3.3e3, активация не ожидается)")
    elif grid == "recovery":
        logline(f"cell {cell_id} (recovery): fallback-правило НЕ действует (r9 N1: "
                f"порог 100 амплитудно-специфичен, q ∝ a²) — только 10·floor denom-гейт")
    logline(f"cell {cell_id}: eps0={eps0:.4e} pencil={pencil:.4e} "
            f"b0_qt_alo_med={b0_qt_alo_median:.3e} floor_global={floor_global:.3e}")

    # M5: мёртвый отклик (C_t <= 0 -> eps0 = 0 -> q_t ≈ 0): знаменатели 0/0 — подъём
    # не определён; клетка NOT_TESTABLE early-exit (TZ §9: GDN-null путь; пред-замер
    # 1b ловит только q0(b0[0]), не q̄_K1 — гейт здесь обязателен)
    if not (eps0 > 0.0):
        logline(f"cell {cell_id}: eps0={eps0:.3e} <= 0 — мёртвый отклик, NOT_TESTABLE (M5)")
        rec_min = {
            "cell_id": cell_id, "doc": doc, "L": L_idx, "t": t, "t_prime": t_prime,
            "hnorm": hnorm, "hnorm_prime": hnorm_prime, "a_lo": a_lo, "a_hi": a_hi,
            "b0": {"n": 32, "labels": b0_labels, "gqr_seed": b0_gqr_seed,
                   "sha256": sha_vec(b0.ravel()), "checks": b0_checks,
                   # r6.4 (в) / TZ §2 инвариант 11: b0-векторы (32×1024 f32 → b64,
                   # ~171KB) — canonical f32 (registered); disk-only: G_p = b0@b0ᵀ,
                   # pencil (λ/x/v0) — bit-exact пересчёт (ревью TZ r6.4 MAJOR-1)
                   "vecs_b64": base64.b64encode(
                       np.ascontiguousarray(b0, dtype=np.float32).tobytes()).decode()},
            "floor": {"at_t": floor_t, "at_t_prime": floor_tp, "used": floor_global},
            "eps0": eps0, "pencil_report": pencil,
            "pencil_v0": None,  # M5 early-exit: подъём (и pencil v0) не выполняется
            "b0_q_hi": b0q_hi, "b0_q_lo": b0q_lo,
            "G_conds": float(np.max(np.linalg.eigvalsh(G)) / np.min(np.linalg.eigvalsh(G))),
            "b0_qt_alo_median": b0_qt_alo_median, "b0_qt_alo_max": b0_qt_alo_max,
            "b0_qt_ahi_max": b0_qt_ahi_max, "b0_qbar_fut_max": b0_qbar_fut_max,
            "verify": {"mode": "denom_below_floor", "linear": {"ok": False,
                                                               "mode": "dead_response"},
                       "denom_gate_cell": False, "denom_gate_vstar": False,
                       "companion_ok": False, "companion_qbar_K1": 0.0,
                       "rho": None,
                       "per_amp": {"a_hi": {"q": {"0": 0.0}, "qbar_fut": 0.0,
                                             "qbar_K1": 0.0}}},
            "rank": {"K1": {str(tau): None for tau in TAUS},
                     "K2": {str(tau): None for tau in TAUS},
                     "rank1_K1": 0, "rank1_K2": 0},
            "verdict": "NOT_TESTABLE",
            "not_testable_reason": "eps0 <= 0 (мёртвый отклик, M5)",
        }
        return rec_min

    cellctx = {"L": L_idx, "t": t, "a_hi": a_hi, "a_lo": a_lo,
               "cell_id": cell_id,  # r5: S_floor gQR-направления (детерминизм по клетке)
               "a_hi_rel": a_hi_rel,  # r4: recovery-совместимо (pos-spec, 1d)
               "pwin": pwin,
               "pwin_prime": pwin_prime, "z0": z0, "eps0": eps0, "b0_q": b0q_hi,
               "floor_q": floor_global, "hnorm": hnorm, "hnorm_prime": hnorm_prime,
               "sibling_eps0": (sibling or {}).get("eps0"),
               "b0_qt_alo_median": b0_qt_alo_median,
               "floor_q_prime": floor_tp["used"]}

    # подъём
    tstage(f"cell{cell_id}_ascent")
    asc = ascent(fwd, cellctx, b0, eps0, N_ASCENT,
                 pencil_vec=v0_pencil, pencil_val=pencil_val)
    cellctx["ascent"] = asc
    logline(f"cell {cell_id}: ascent v0_idx={asc['v0_idx']} vstar_i={asc['vstar_argmax']} "
            f"lambda_vstar={asc['lambda_vstar']:.4e} conv={asc['ascent_converged']} "
            f"not_conv={asc['ascent_not_converged']}")

    # верификация
    ver = verify_vstar(fwd, cellctx, asc["v"], floor_global)
    ver["fallback_grid_triggered"] = fallback_triggered
    cellctx["verify"] = ver
    logline(f"cell {cell_id}: verify mode={ver['mode']} linear_ok={ver['linear']['ok']} "
            f"denom_v*={ver['denom_gate_vstar']} companion={ver['companion_ok']} "
            f"rho={ver['rho']}")

    # random-референс + rank
    # B4 (r5.2): seed — shared per (doc, layer) пара (БЕЗ t-индекса): t32- и t96-клетки
    # одного (doc,L) делят ОДИН фрейм 64 направлений -> pos-spec-референс парный
    # (числитель/знаменатель — одно и то же направление в разных позициях), цена 0
    tstage(f"cell{cell_id}_random")
    ref_seed = SEED + (L_idx * 8 + DOCS.index(doc) * 2) + 1000
    ref_dirs, refs = random_reference(fwd, cellctx, N_RANDOM, ref_seed, a_hi)
    v_lams_k1 = ver["per_amp"]["a_hi"]["lambda_K1_tau"]
    v_lams_k2 = ver["per_amp"]["a_hi"]["lambda_K2_tau"]
    rank_K1 = rank_test(v_lams_k1, refs, "K1")
    rank_K2 = rank_test(v_lams_k2, refs, "K2")
    rank1_k1 = sum(1 for tau in rank_K1.values() if tau == 1)
    rank1_k2 = sum(1 for tau in rank_K2.values() if tau == 1)
    rhos = [r["rho"] for r in refs if r["rho"] is not None]
    rho_ref_dist = ([pct(rhos, p) for p in (10, 25, 50, 75, 90)] if rhos else [None] * 5)
    if rhos and ver["rho"] is not None:
        below = sum(1 for r in rhos if r < ver["rho"])
        equal = sum(1 for r in rhos if r == ver["rho"])
        rho_rank = 100.0 * (below + 0.5 * equal) / len(rhos)  # процентиль 0..100
    else:
        rho_rank = None
    logline(f"cell {cell_id}: rank K1={rank_K1} K2={rank_K2} (1s: {rank1_k1}/{rank1_k2}) "
            f"rho_ref_p90={rho_ref_dist[4]} rho_rank={rho_rank}")

    rec = {
        "cell_id": cell_id, "doc": doc, "L": L_idx, "t": t, "t_prime": t_prime,
        "amplitude_grid": grid,  # r4 (TZ r6 §3.13): primary | recovery
        "hnorm": hnorm, "hnorm_prime": hnorm_prime, "a_lo": a_lo, "a_hi": a_hi,
        "b0": {"n": 32, "labels": b0_labels, "gqr_seed": b0_gqr_seed,
               "sha256": sha_vec(b0.ravel()), "checks": b0_checks,
               # r6.4 (в) / TZ §2 инвариант 11: b0-векторы (32×1024 f32 → b64,
               # ~171KB) — canonical f32 (registered); disk-only: G_p = b0@b0ᵀ,
               # pencil (λ/x/v0) — bit-exact пересчёт (ревью TZ r6.4 MAJOR-1)
               "vecs_b64": base64.b64encode(
                   np.ascontiguousarray(b0, dtype=np.float32).tobytes()).decode(),
               # r3 V6 (TZ §13): per direction — λ per τ per окно (из b0_q_hi, 0 fwd)
               "per_dir": [{"j": j, "label": b0_labels[j],
                            "K1": {str(tau): float(2.0 * np.mean([b0q_hi[j][k] for k in K1])
                                   / (b0q_hi[j][0] + a_hi * a_hi * tau * eps0)) for tau in TAUS},
                            "K2": {str(tau): float(2.0 * np.mean([b0q_hi[j][k] for k in K2])
                                   / (b0q_hi[j][0] + a_hi * a_hi * tau * eps0)) for tau in TAUS},
                            "full": {str(tau): lambda_full(b0q_hi[j][0], b0q_hi[j],
                                                            a_hi, tau, eps0) for tau in TAUS}}
                           for j in range(32)]},
        "floor": {"at_t": floor_t, "at_t_prime": floor_tp, "used": floor_global},
        "eps0": eps0, "pencil_report": pencil,
        "pencil_v0": {"value": float(pencil_val),
                      "sha256": sha_vec(v0_pencil),
                      "ascent_used": bool(asc["v0_pencil_used"]),
                      "ascent_below_pencil": asc["ascent_below_pencil"]},
        "b0_q_hi": b0q_hi, "b0_q_lo": b0q_lo,
        "G_conds": float(np.max(np.linalg.eigvalsh(G)) / np.min(np.linalg.eigvalsh(G))),
        "ascent": asc, "verify": ver,
        "rank": {"K1": rank_K1, "K2": rank_K2, "rank1_K1": rank1_k1, "rank1_K2": rank1_k2},
        "random_ref": {"N": N_RANDOM, "construction": "cols_qr(A_ref.T) (N2)",
                       "seed": ref_seed, "rho_distribution": rho_ref_dist,
                       "max_lambda_K1_tau": {str(tau): max(r["lambda_K1_tau"][str(tau)]
                                                          for r in refs) for tau in TAUS},
                       "per_dir": refs},
        "b0_qt_alo_median": b0_qt_alo_median, "b0_qt_alo_max": b0_qt_alo_max,
        "b0_qt_ahi_max": b0_qt_ahi_max, "b0_qbar_fut_max": b0_qbar_fut_max,
        "rho_ref_p10": rho_ref_dist[0], "rho_ref_p90": rho_ref_dist[4],
        "rho_rank": rho_rank,
        "p_cell": 1.0 / (N_RANDOM + 1),
        "det_md5": md5_det,
    }
    # r6.3 (д): B2 — абсолютная сила (report-only; отличает scratchpad от readout-null:
    # λ/ρ — отношения, победа за счёт крошечного знаменателя = readout-null, не память).
    # qfut_pct — ранг qbar_fut(v*) среди refs; lam_gain — что добавил подъём;
    # lam_v0_over_ref — что даёт просто анизотропия v0. (co-гейт qfut_pct≥50 — след. ревизия)
    ref_qbar_fut = [float(np.mean([r["q"][str(k)] for k in range(1, H + 1)])) for r in refs]
    qfut = ver["per_amp"]["a_hi"]["qbar_fut"]
    n_below = sum(1 for v in ref_qbar_fut if v < qfut)
    rec["b2"] = {
        "qbar_fut": float(qfut),
        "qfut_pct": float(100.0 * n_below / len(ref_qbar_fut)) if ref_qbar_fut else None,
        "lam_gain": (float(asc["lambda_vstar"] / asc["v0_lambda_obj"])
                     if asc["v0_lambda_obj"] > 0 else None),
        "lam_v0": float(asc["v0_lambda_obj"]),
        "lam_v0_over_ref": (float(asc["v0_lambda_obj"] / float(np.median(
            [r["lambda_K1_tau"][str(TAU_PRIMARY)] for r in refs])))
            if refs and asc["v0_lambda_obj"] > 0 else None),
        "note": "report-only; scratchpad vs readout-null (TZ r6.3 (д))",
    }

    # pos-spec weak-скрин (TZ §3.10): клетки, прошедшие rank (K1) + companion
    eligible = bool(ver["companion_ok"] and rank1_k1 >= 2) or force_pos_spec
    if eligible:
        tstage(f"cell{cell_id}_pos_spec")
        sib_refs = (sibling or {}).get("refs") if t == 96 else None
        # r6.2 (а): v0 — кандидат argmax; pencil v0 (v0_idx=32) — НЕ столбец B0
        v0_sel = v0_pencil if asc["v0_pencil_used"] else b0[asc["v0_idx"]]
        rec["pos_spec"] = pos_spec(fwd, cellctx, asc["v"], v0_sel,
                                   ref_dirs[:16], refs, sib_refs)
        rec["pos_spec"]["v0_sha"] = sha_vec(np.asarray(v0_sel, dtype=np.float64))
        ps = rec["pos_spec"]
        # r3 C4: None-safe форматтер (M5-guard'ы дают None при мёртвом отклике)
        _f = lambda x: "None" if x is None else f"{x:.4f}"
        logline(f"cell {cell_id}: pos-spec ratio(v*)={_f(ps['ratio_vstar'])} "
                f"p10={_f(ps['ratio_ref_p10'])} ratio(v0)={_f(ps['ratio_v0'])} "
                f"screen_ok={ps['screen_ok']}")
    # 1d-кандидат: companion + rank + сигнатура + скрин
    if rec.get("pos_spec") is not None:
        ps = rec["pos_spec"]
        signature = bool((ver["rho"] is not None and rec["rho_ref_p90"] is not None
                          and ver["rho"] > rec["rho_ref_p90"])
                         or (not ver["denom_gate_vstar"]))
        rec["scratchpad_signature"] = signature
        if (ps["screen_ok"] and (signature or force_pos_spec)) or force_1d:
            tstage(f"cell{cell_id}_stage1d")
            rec["stage1d"] = stage_1d(fwd, cellctx, b0, asc["v"], ps, b0_labels)
            g = rec["stage1d"]
            logline(f"cell {cell_id}: 1d gap={g['gap']} bound={g['gate']['bound']:.4e} "
                    f"pass={g['gate']['pass']} test_guard={g['test_guard']} "
                    f"near={g['near_threshold_flag']}")
    # вердикт (чистая функция)
    rec["verdict"] = cell_verdict(rec)
    return rec

# ============================================================ стадия 1b (null, условная)
def run_stage1b(model, pool_ids):
    """Null (random weights x real text): 4 клетки (per док, L12, t=32), ИДЕНТИЧНЫЙ
    поиск — полный пайплайн (r4 m9 + r5 U1: включая pos-spec weak-скрин и 1d).
    r5.2: cell_id = 100+di (отдельный namespace, гигиена); floor pre-pass на NULL-
    модели per (doc,12,32/96) (TZ §3.9 — floor модель-специфичен: z0/P у null иные).
    Пред-замер: если отклик ниже квант-пола null-модели -> NULL_NOT_TESTABLE (early-exit)."""
    logline("stage 1b: reinit weights (null)")
    init_null_weights(model, SEED_NULL)
    # pass 1: baseline + null floor pre-pass (8 замеров) + пред-замер (лестница амплитуд)
    data = {}
    floor_map_null = {}
    for di, doc in enumerate(DOCS):
        ids = pool_ids[doc]
        ids_t = torch.as_tensor(ids[None]).to(DEVICE)  # r3 C3: input-тензоры на DEVICE
        fwd = Fwd(model, ids_t, torch.ones((1, S_LEN), dtype=torch.long).to(DEVICE))
        z0, hs = fwd.baseline()
        cid = 100 + di
        b0, _, _, _ = b0_full(doc, 12, cid, hs[12])
        for t in (32, 96):
            ctx = {"L": 12, "t": t, "hnorm": float(hs[12][t].double().norm()),
                   "z0": z0, "pwin": make_pwin(z0, t)}
            floor_map_null[(doc, 12, t)] = measure_floor(fwd, ctx, b0)
        # пред-замер (TZ: «пред-замер ||h_t||/||PДz|| ниже пола; масштаб eps_a_null
        # до 0.1 включительно»): лестница амплитуд 1e-3/1e-2/0.1 * ||h||
        t = 32
        hnorm = float(hs[12][t].double().norm())
        pwin = make_pwin(z0, t)
        zmax = float(np.max(np.abs(z0[t].double().cpu().numpy())))  # r3 C3
        pmax = float(np.max(pwin[t]))
        # r6.3 (г): без p_max (согласовано с measure_floor): ULP32²·E_p[z²]
        z_t = z0[t].double().cpu().numpy()
        floor_quant = (ULP32 ** 2) * float(pwin[t] @ (z_t ** 2))
        pre = {}
        above = False
        for rel in (1e-3, 1e-2, 0.1):
            pr = fwd.probe(12, t, b0[0], rel * hnorm, z0, pwin)
            pre[str(rel)] = pr[0]["q"]
            if pr[0]["q"] > FLOOR_FACTOR * floor_quant:
                above = True
                break
        if not above:
            logline(f"stage 1b {doc}: пред-замер на всех амплитудах ниже 10*floor_quant="
                    f"{floor_quant:.3e} (max q={max(pre.values()):.3e}) -> NULL_NOT_TESTABLE")
            data[doc] = {"not_testable": True,
                         "premeasure": {"q": pre, "floor_quant": floor_quant,
                                        "above_floor": False}}
            continue
        data[doc] = {"not_testable": False, "fwd": fwd, "z0": z0, "hs": hs,
                     "premeasure": {"q": pre, "floor_quant": floor_quant,
                                    "above_floor": True}}
    floor_global_null = max(f["used"] for f in floor_map_null.values())
    logline(f"stage 1b: null floor_global={floor_global_null:.3e} (8 замеров)")
    # pass 2: полный пайплайн для клеток, прошедших пред-замер
    out_cells = []
    for di, doc in enumerate(DOCS):
        d = data[doc]
        if d["not_testable"]:
            out_cells.append({"cell_id": 100 + di, "doc": doc, "L": 12, "t": 32,
                              "premeasure": d["premeasure"],
                              "verdict": "NOT_TESTABLE", "null_not_testable": True})
            continue
        # r3 V4: ИДЕНТИЧНЫЙ поиск (r5 U1) — БЕЗ force_pos_spec: weak-скрин и 1d
        # запускаются на null-клетках по тем же условиям, что в trained main
        # (companion + rank-1 K1 >= 2/3). force=True обходил бы rank/companion —
        # не та процедура, плюс расширял поверхность None-крашей на mёртвый отклик.
        cell_rec = run_cell(d["fwd"], doc, 12, 32, 100 + di, d["z0"], d["hs"],
                            floor_map_null, floor_global_null, force_pos_spec=False)
        cell_rec["null"] = True
        out_cells.append(cell_rec)
    logline(f"stage 1b: вердикты {[c['verdict'] for c in out_cells]}")
    return out_cells

def smoke_checks(S, ok, name, val=None):
    S[name] = {"ok": bool(ok), "value": val}
    if not ok:
        logline(f"SMOKE FAIL: {name} {val}")
    else:
        logline(f"SMOKE PASS: {name} {val if val is not None else ''}")

# ============================================================ main
def main():
    global _TRACK_RUN
    t_start = time.time()
    reanalysis = "--reanalysis" in sys.argv
    if reanalysis:
        reanalysis_mode()
        return
    canary = "--canary" in sys.argv
    if canary:
        canary_mode()
        return
    resume = "--resume" in sys.argv
    if SMOKE and resume:
        raise SystemExit("smoke не resume-ится (короткий прогон)")

    # r3 T4: в kernel'е __file__ — встроенный текст; провенанс — sha ЛОКАЛЬНОГО AT2e.py
    # (builder-инжект через env AT2E_SCRIPT_SHA; локально env не задан)
    script_sha = (sha256_file(os.path.abspath(__file__)) if "__file__" in globals()
                  else (os.environ.get("AT2E_SCRIPT_SHA") or "embedded-no-sha"))
    if "__file__" not in globals():
        logline(f"T4-режим: script_sha={script_sha[:12]}... из env (локальный AT2e.py)")
    started_iso = datetime.now().isoformat()
    cfg = {
        "device": DEVICE, "model": MODEL_DIR, "revision": REVISION,
        "tz": TZ_LABEL, "machine": MACHINE, "machine_subrevision": MACHINE_SUBREV,
        "script_sha": script_sha, "seed": SEED,
        "started_at": started_iso,
        "seed_null": SEED_NULL, "smoke": SMOKE, "n_layers": len(LAYERS),
        "tau_primary": TAU_PRIMARY, "gap_margin": GAP_MARGIN,
        "a_lo_rel": A_LO_REL, "a_hi_rel": A_HI_REL,
        # r4 (TZ r6): κ-гейт + подъём + recovery
        "kappa_abs": KAPPA_ABS, "r_d_sys": R_D_SYS,
        "kappa_window": list(KAPPA_WINDOW),
        "eta0": ETA0, "eta_min": ETA_MIN, "eta_max": ETA_MAX,
        "rel_stop": REL_STOP, "a_floor_rel": A_FLOOR_REL,
        "a_lo_recovery": A_LO_RECOVERY, "a_hi_recovery": A_HI_RECOVERY,
        "recovery_max_cells": 5,
        "n_random": N_RANDOM, "n_ascent": N_ASCENT,
    }
    trackio_start(cfg)
    atexit.register(trackio_crash)
    logline(f"AT2e {RUN_NAME}: TZ {TZ_LABEL} (код {REVISION}: r6.5-машина (gQR per (doc, L) "
            f"re-якорение; null — SEED_NULL namespace) + matched-effort r6.7: S_sel "
            f"(top-3 по λ(t) + подъём при t + перенос M0 [+M1 при t′, флаг]) / S_rand "
            f"(связка с r6.5) / X, X_M1, X_rand → verdict r6.7; r6.5-поля (Sham-FPR "
            f"A_Q/cos_Q/cos_gate_r65 + qfut) — report-only (nonspecific_by_construction); "
            f"verdict-машина 0.3-гейт — драйвер, не меняется; κ r_D + permutation-null "
            f"+ A3-pencil + pos_robustness — как в r6.3/r6.4), "
            f"machine={MACHINE}/{MACHINE_SUBREV}, "
            f"script_sha={script_sha[:12]}, smoke={SMOKE}, resume={resume}, device={DEVICE}, "
            f"R67_M1={R67_M1}")

    # ---- S1: sha-гейты + guard (ДО любого форварда)
    pool_sha = sha256_file(POOL)
    assert pool_sha == POOL_SHA, f"S1 FAIL: pool sha {pool_sha} != {POOL_SHA}"
    logline(f"S1: pool sha OK ({pool_sha[:12]}...)")
    no_jcache = os.environ.get("AT2E_NO_JCACHE", "0") == "1"
    if no_jcache:
        jc_sha = None
        logline("S1: jcache L12 SKIP (T4: cext_ref — CPU-follow-up, TZ §6b; AT2E_NO_JCACHE=1)")
    else:
        jc_sha = sha256_file(JCACHE_L12)
        assert jc_sha == JCACHE_SHA, f"S1 FAIL: jcache sha {jc_sha}"
        logline(f"S1: jcache L12 sha OK ({jc_sha[:12]}...)")
    guard_ok = sys.modules.get("fla") is None
    assert guard_ok, "S1 FAIL: fla guard неактивен"
    logline("S1: fla guard активен")

    model = load_model()
    pool, pool_ids = load_pool()
    jcache = None if (SMOKE or no_jcache) else load_jcache_l12()
    tstage("model_and_data")

    # ---- M3 (r5.2): pool_fp cross-check — гейт S1b (TZ §12): кэш L12 обязан
    # соответствовать этому пулу (иначе cext_ref-направления — из другой выборки)
    pool_fp_ok = None
    if not SMOKE and jcache is not None:
        pool_fp_ok = (pool["meta"]["pool_fp"] == jcache["pool_fp"])
        logline(f"S1b: pool_fp pool vs jcache L12 = {pool_fp_ok} "
                f"({ {d: pool['meta']['pool_fp'][d][:8] for d in DOCS} })")
        assert pool_fp_ok, ("S1b FAIL: pool_fp mismatch pool vs jcache L12 — "
                            "cext-кэш не для этого пула")

    # ---- baseline per док
    fwds = {}
    baselines = {}
    smoke = {}
    docs_run = DOCS if not SMOKE else (DOCS[0],)
    for doc in docs_run:
        ids = torch.as_tensor(pool_ids[doc][None]).to(DEVICE)  # r3 C3
        mask = torch.ones((1, S_LEN), dtype=torch.long).to(DEVICE)
        fwd = Fwd(model, ids, mask)
        z0, hs = fwd.baseline()
        md5_1 = md5_tensor(z0)
        det_ok = None
        if SMOKE:
            # S2: baseline det — двойной forward (только в смоке; в main — финальный
            # дет-блок из 8 forward, TZ §4)
            z0b, _ = fwd.baseline(need_hidden=False)
            det_ok = md5_1 == md5_tensor(z0b)
        logline(f"baseline {doc}: md5={md5_1[:12]} det={det_ok}")
        if SMOKE and doc == "wiki":
            smoke_checks(smoke, det_ok, "S2_baseline_det", md5_1[:12])
        fwds[doc] = fwd
        baselines[doc] = {"z0": z0, "hs": hs, "md5": md5_1}

    # ---- клетки (порядок: doc -> L -> t32, t96; t96 получает sibling)
    # B2 (r5.2): чекпойнт cells после КАЖДОЙ клетки + stage_done-маркеры; --resume
    # по cell_id (образец resume_plan AT8_2). Новый прогон (без --resume) стартует
    # с чистого partial-файла.
    partial_path = os.path.join(RESULTS, f"{RUN_NAME}_partial.json")
    os.makedirs(RESULTS, exist_ok=True)
    partial = {"cells": [], "stage_done": {}, "secondary_k2": {},
               "nonlin_probe": {}, "cext_ref": {}, "stage1b": None}
    if resume:
        with open(partial_path) as f:
            partial = json.load(f)
        logline(f"resume: {len(partial['cells'])} клеток, "
                f"stage_done={sorted(partial['stage_done'])}")
    elif os.path.exists(partial_path):
        os.remove(partial_path)
        logline(f"новое начало: удалён старый {os.path.basename(partial_path)}")

    def save_partial():
        with open(partial_path, "w") as f:
            json.dump(_san(dict(partial, updated_at=datetime.now().isoformat())),
                      f, ensure_ascii=False)

    cells = partial["cells"]
    stage_done = partial["stage_done"]
    cells_done = {c["cell_id"] for c in cells}

    # ---- floor pre-pass (TZ §3.9, r5.2 M6): дедупликация — 16 уникальных (doc,L,t)
    # (каждый мерился бы дважды: как t и как t' соседа), 1 направление b0[0] x 2
    # forward = 32 форварда; floor_global = max по 16 — верхняя граница ВСЕХ гейтов
    # (r3 M3). Клетка получает floor_map; стадия 1d — floor per (doc,L,t') (§3.11.5).
    # r3 минор: результат кэшируется в partial — resume не пересчитывает (32 fwd)
    layers_run = LAYERS if not SMOKE else (12,)
    need_keys = {(d, L, t) for d in docs_run for L in layers_run for t in (32, 96)}
    floor_map, floor_global = {}, None
    if (not SMOKE and partial.get("floor_map") is not None
            and {(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2]))
                 for k in partial["floor_map"].keys()} >= need_keys):
        floor_map = {((k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2]))): v
                     for k, v in partial["floor_map"].items()}
        floor_global = partial["floor_global"]
        logline(f"floor pre-pass: resume из partial ({len(floor_map)} замеров, "
                f"floor_global={floor_global:.3e})")
    else:
        tstage("floor_prepass")
        for doc in docs_run:
            fwd = fwds[doc]
            z0 = baselines[doc]["z0"]
            hs = baselines[doc]["hs"]
            for L in layers_run:
                b0_f, _, _, _ = b0_full(doc, L, 0, hs[L])
                for t in (32, 96):
                    ctx = {"L": L, "t": t, "hnorm": float(hs[L][t].double().norm()),
                           "z0": z0, "pwin": make_pwin(z0, t)}
                    floor_map[(doc, L, t)] = measure_floor(fwd, ctx, b0_f)
        floor_global = max(f["used"] for f in floor_map.values())
        logline(f"floor pre-pass: {len(floor_map)} уникальных (doc,L,t), "
                f"floor_global={floor_global:.3e}")
        tstage("floor_prepass_done", {"n_unique": len(floor_map),
                                      "floor_global": floor_global})
        if not SMOKE:
            partial["floor_map"] = {f"{d}|{l}|{t}": v for (d, l, t), v in floor_map.items()}
            partial["floor_global"] = floor_global
            save_partial()

    for doc in docs_run:
        fwd = fwds[doc]
        z0 = baselines[doc]["z0"]
        hs = baselines[doc]["hs"]
        for L in layers_run:
            sib = None
            for ti, t in enumerate(T_POS if not SMOKE else (32,)):
                cell_id = LAYERS.index(L) * 8 + DOCS.index(doc) * 2 + ti
                if cell_id in cells_done:
                    logline(f"cell {cell_id} ({doc} L{L} t{t}): skip (resume)")
                    if t == 32:
                        c32 = next(c for c in cells if c["cell_id"] == cell_id)
                        rr = c32.get("random_ref") or {}
                        sib = {"refs": rr.get("per_dir", []), "eps0": c32.get("eps0", 0.0)}
                    continue
                tstage(f"cell{cell_id}_start", {"doc": doc, "L": L, "t": t})
                rec = run_cell(fwd, doc, L, t, cell_id, z0, hs,
                               floor_map, floor_global,
                               force_pos_spec=SMOKE, sibling=sib, force_1d=SMOKE)
                cells.append(rec)
                partial["cells"] = cells
                if not SMOKE:
                    save_partial()  # B2: чекпойнт после каждой клетки (main-only)
                if t == 32:
                    # r3 V1: мёртвая клетка (rec_min) — без random_ref: sibling-референс
                    # пустой (pos-spec т96-клетки: n_ref=0 -> screen_ok=False, провал)
                    rr = rec.get("random_ref") or {}
                    sib = {"refs": rr.get("per_dir", []), "eps0": rec.get("eps0", 0.0)}
                # смок-якоря (pre-study r4, канонический замер)
                if SMOKE and doc == "wiki" and L == 12 and t == 32:
                    S = smoke
                    c = rec
                    ok3 = (c["b0"]["checks"]["gqr_orth_max_dev"] < 1e-9
                           and c["b0"]["checks"]["top_orth_max_dev"] < 1e-9
                           and c["b0"]["checks"]["bot_orth_max_dev"] < 1e-9
                           and c["b0"]["checks"]["norm_max_dev"] < 1e-9
                           and c["b0"]["checks"]["norm_f32_max_dev"] < 1e-6)
                    smoke_checks(S, ok3, "S3_b0", c["b0"]["checks"])
                    smoke_checks(S, c["eps0"] > 0, "S4_eps0", c["eps0"])
                    smoke_checks(S, np.isfinite(c["pencil_report"]), "S4_pencil",
                                 c["pencil_report"])
                    hnorm_anchor = 2.1614  # pre-study r4: L12 t32 wiki (канон.)
                    smoke_checks(S, abs(c["hnorm"] - hnorm_anchor) / hnorm_anchor <= 0.02,
                                 "S3_hnorm_anchor", c["hnorm"])
                    # S5: VJP <-> FD при a_hi
                    v5 = np.random.RandomState(SEED).standard_normal(D)
                    v5 = (v5 / np.linalg.norm(v5)).astype(np.float32)
                    a5 = c["a_hi"]
                    t5, L5 = 32, 12
                    pwin5 = make_pwin(z0, t5)
                    pr5 = fwd.probe(L5, t5, v5, a5, z0, pwin5)
                    dz5 = {k: pr5[k]["dz"] for k in range(H + 1)}
                    Ov5, Cv5 = vjp_leaf(fwd, L5, t5, dz5, a5, pwin5, v5, K1)
                    Jv5 = {k: dz5[k] / a5 for k in range(H + 1)}
                    # каноническая сверка (at2e_vjp4): FD = sum_{k in K1} c_k . Jv_k
                    # vs vjp = Ov . v (Ov = sum J_k^T c_k; c_k = P_k Jv_k)
                    c5 = {}
                    for k in range(H + 1):
                        p = pwin5[t5 + k]
                        c5[k] = p * Jv5[k] - (p @ Jv5[k]) * p
                    fd_ov_v = float(sum(float(c5[k] @ Jv5[k]) for k in K1))
                    vjp_ov_v = float(Ov5 @ v5)
                    fd_cv_v = float(c5[0] @ Jv5[0])
                    vjp_cv_v = float(Cv5 @ v5)
                    rel_ov = abs(vjp_ov_v - fd_ov_v) / max(abs(fd_ov_v), 1e-9)
                    rel_cv = abs(vjp_cv_v - fd_cv_v) / max(abs(fd_cv_v), 1e-9)
                    smoke_checks(S, rel_ov <= 0.05 and rel_cv <= 0.05,
                                 "S5_vjp_fd", {"rel_ov": rel_ov, "rel_cv": rel_cv})
                    # eps0<=0 -> rec_min (нет ascent/rank/kappa) — чистый FAIL, не краш
                    if "ascent" in c:
                        a6 = c["ascent"]
                        # r5.2: ранний стоп — флаг в v0_recheck (ит. 1) или в записи v_{i-1}
                        ok6 = (all(np.isfinite(tr["lambda_K1"]) for tr in a6["traj"])
                               and all(tr.get("delta_v_norm") is None
                                       or tr["delta_v_norm"] >= 0 for tr in a6["traj"])
                               and (a6["v0_recheck"].get("early_stop")
                                    or any(tr.get("early_stop") for tr in a6["traj"])
                                    or any((tr.get("delta_v_norm") or 0.0) > 0
                                           for tr in a6["traj"])
                                    # r6.3 (ж): eta_floor на 1-й итерации = легитимный
                                    # исход (исчерпание шага, не расходимость) — не FAIL
                                    or a6["ascent_stop"] == "eta_floor"))
                        smoke_checks(S, ok6, "S6_ascent",
                                     {"vstar_i": a6["vstar_argmax"],
                                      "eta": [tr["eta"] for tr in a6["traj"]],
                                      "lambda": [tr["lambda_K1"] for tr in a6["traj"]]})
                        r8 = c["rank"]
                        ok8 = all(1 <= r8["K1"][tau] <= N_RANDOM + 1 for tau in r8["K1"]) \
                            and c["rho_ref_p90"] is not None
                        smoke_checks(S, ok8, "S8_random", r8)
                        smoke_checks(S, c["verify"]["kappa_flags_hi"] is not None,
                                     "S10_kappa", c["verify"]["kappa_flags_hi"])
                    else:
                        smoke_checks(S, False, "S6_ascent", "no ascent (eps0<=0, S4)")
                        smoke_checks(S, False, "S8_random", "no ascent (eps0<=0, S4)")
                        smoke_checks(S, False, "S10_kappa", "no ascent (eps0<=0, S4)")
                    v7 = c["verify"]
                    ok7 = (v7["linear"] is not None and v7["companion_qbar_K1"] is not None
                           and c.get("pos_spec") is not None)
                    smoke_checks(S, ok7, "S7_verify",
                                 {"mode": v7["mode"], "linear_ok": v7["linear"]["ok"],
                                  "denom_cell": v7.get("denom_gate_cell_value")})
                    # S16 (r6.3, TZ r6.3 (а), синтетика): κ-гейт — a-scale
                    # дискриминатор r_D = D_hi/D_lo + k-окно (M2) — без форвардов
                    # (чистая функция kappa_gate_r63). Теоретические полосы:
                    # шум ≤4.1, a² ≈ 11.1, a³ ≈ 37.04; порог R_D_SYS = 6.75.
                    def _D(v, k=None):
                        d = {str(i): 0.0 for i in range(H + 1)}
                        d[k if k is not None else "1"] = v
                        return d
                    # (а) решательный в окне (k=1): s_hi = 2.0 > 0.5 И r_D = 20 ≥ 6.75
                    f_a, n_a, b_a, nw_a = kappa_gate_r63(
                        _D(0.1), _D(2.0), {str(k): 2.0 if k == 1 else 0.0 for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool(b_a and f_a["1"] and not n_a and not nw_a),
                                 "S16a_kappa_decisive", {"blocked": b_a})
                    # (б) шумовой в окне (k=8): s_hi = 0.6 > 0.5, r_D = 1.0 < 6.75
                    # — НЕ блокирует, метки kappa_noise/kappa_noise_window (режим r6
                    # c1/c4/c12: q у пола, асимметрия амплитудно-независима)
                    Dlo_b = {str(k): 0.6 for k in range(H + 1)}
                    f_b, n_b, b_b, nw_b = kappa_gate_r63(
                        Dlo_b, dict(Dlo_b),
                        {str(k): 0.6 for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool((not b_b) and (8 in n_b) and (8 in nw_b)
                                         and (not f_b["8"])),
                                 "S16b_kappa_noise_window", {"noise": n_b,
                                                             "noise_window": nw_b})
                    # (в) решательный вне окна (k=7): r_D = 37 (a³) — report-only,
                    # клетка идёт дальше (окно {1,2,4,8})
                    f_c, n_c, b_c, nw_c = kappa_gate_r63(
                        _D(0.02), _D(0.74, "7"),
                        {str(k): (0.74 if k == 7 else 0.0) for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool((not b_c) and f_c["7"] and (7 not in n_c)
                                         and not nw_c),
                                 "S16c_kappa_out_of_window", {"flag7": f_c["7"]})
                    # (г) a²-систематика в окне (k=1): r_D = 11.1 ≥ 6.75 → blocked
                    f_d, n_d, b_d, nw_d = kappa_gate_r63(
                        _D(0.06), _D(0.666),
                        {str(k): (0.666 if k == 1 else 0.0) for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool(b_d and f_d["1"]),
                                 "S16d_kappa_a2_syst", {"blocked": b_d})
                    # (д) все k шумовые в окне → НЕ блокирует
                    sfl_e_noise = {str(k): 0.6 for k in range(H + 1)}
                    f_e, n_e, b_e, nw_e = kappa_gate_r63(
                        dict(sfl_e_noise), dict(sfl_e_noise),
                        {str(k): 0.6 for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool((not b_e) and sorted(nw_e) == [1, 2, 4, 8]
                                         and not any(f_e.values())),
                                 "S16e_noise_window_no_block", {"noise_window": nw_e})
                    # (е) r6.3 (а) REGRESSION (сценарий r6 c1 k8: артефакт s_hi=0.918,
                    # r_D=1.18; синтетика того же класса: s_hi=0.70>0.5, r_D=1.18):
                    # шум → НЕ blocked (r6.2-гейт блокировал: 3·S_floor ≈ 0 ⇒ s>0.5 →
                    # ложный NOT_TESTABLE).
                    q_f = {str(k): 1.3e-11 for k in range(H + 1)}  # floor = 1e-11
                    f_r1, n_r1, b_r1, nw_r1 = kappa_gate_r63(
                        {str(k): 7.7e-11 for k in range(H + 1)},
                        {str(k): 9.1e-11 for k in range(H + 1)},
                        {str(k): 9.1e-11 / max(q_f[str(k)], 1e-11) for k in range(H + 1)},
                        1e-11)
                    smoke_checks(S, bool((not b_r1) and not any(f_r1.values())
                                         and 8 in n_r1),
                                 "S16h_floor_noise_no_block",
                                 {"blocked": b_r1, "noise_window": nw_r1})
                    # (ж) r6.3 (а) REGRESSION (сценарий r6 c14 k4: артефакт s_hi=1.831,
                    # r_D=18.6; синтетика того же класса: s_hi=2.42>0.5, r_D=18.6):
                    # a²-систематика → blocked (c14 — единственная «истинная» κ-блока в r6;
                    # гейт её держит)
                    q_j = {str(k): 3.3e-10 for k in range(H + 1)}
                    f_r2, n_r2, b_r2, nw_r2 = kappa_gate_r63(
                        {str(k): 4.3e-11 for k in range(H + 1)},
                        {str(k): 8.0e-10 for k in range(H + 1)},
                        {str(k): 8.0e-10 / q_j[str(k)] for k in range(H + 1)},
                        1e-11)
                    smoke_checks(S, bool(b_r2 and f_r2["4"] and (4 not in nw_r2)),
                                 "S16i_a2_in_window_block", {"blocked": b_r2})
                    # (з) edge: D_lo = 0 (a_lo идеал) → r_D = D_hi/floor; s_hi > 0.5
                    f_z, n_z, b_z, nw_z = kappa_gate_r63(
                        {str(k): 0.0 for k in range(H + 1)},
                        {str(k): 0.6 for k in range(H + 1)},
                        {str(k): 0.6 for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool(b_z and f_z["1"]),
                                 "S16j_dlo_zero_edge", {"blocked": b_z})
                    # (к) s_hi ≤ 0.5 → НЕ флаг при любом r_D (триггер s первичен)
                    f_k, n_k, b_k, nw_k = kappa_gate_r63(
                        _D(0.01), _D(0.4),
                        {str(k): (0.4 if k == 1 else 0.0) for k in range(H + 1)}, 1e-8)
                    smoke_checks(S, bool((not b_k) and (not f_k["1"])),
                                 "S16k_subthreshold_no_flag", {"blocked": b_k})
                    # (е) A'_k = 5·(ULP32·max|z_{t+k}|)²/floor (r6.3 (г): без p_max);
                    # zmax = 4, floor = 1, t = 0. SИНТЕТИКА — того же типа, что production:
                    # pwin — dict {s: np.array} (make_pwin), z0 — torch (cell["z0"])
                    z0_syn = torch.full((S_LEN, 8), 4.0)
                    pwin_syn = {s: np.full(8, 0.5) for s in range(S_LEN)}
                    ana_syn = _analytic_s_floor(z0_syn, pwin_syn, 0, 1.0)
                    exp_d = 5.0 * (ULP32 * 4.0) ** 2
                    smoke_checks(S, bool(all(abs(v - exp_d) / exp_d < 1e-12
                                             for v in ana_syn)),
                                 "S16f_analytic", {"per_k_0": ana_syn[0]})
                    # (ж) R1 degenerate-гард: ± асимметрия бит-идентично 0 →
                    # S_floor = A'_k + флаг (measure_s_floor — чистая функция)
                    cell_syn = {"z0": z0_syn, "pwin": pwin_syn, "t": 0}
                    hi_syn = {"q": {str(k): 1.0 for k in range(H + 1)},
                              "kappa": {str(k): 0.0 for k in range(H + 1)},
                              "kappa_minus": {str(k): 0.0 for k in range(H + 1)},
                              "q_plus_one": {str(k): 0.0 for k in range(H + 1)},
                              "q_minus_one": {str(k): 0.0 for k in range(H + 1)}}
                    sfl_g = measure_s_floor(hi_syn, cell_syn, 1.0)
                    smoke_checks(S, bool(len(sfl_g["degenerate_k"]) == H + 1
                                         and sfl_g["mode"] == "degenerate"
                                         and all(abs(v - exp_d) / exp_d < 1e-12
                                                 for v in sfl_g["per_k"])),
                                 "S16g_sfloor_degenerate",
                                 {"per_k_0": sfl_g["per_k"][0]})
    if SMOKE:
        # S11: дет-подмножество (B0-пробы j=0,1 a_hi + verify v* a_hi) — md5 идентичны
        c_sm = cells[0]
        fwd_sm = fwds["wiki"]
        z0_sm = baselines["wiki"]["z0"]
        b0_sm, _, _, _ = b0_full("wiki", 12, c_sm["cell_id"], baselines["wiki"]["hs"][12])
        pwin_sm = make_pwin(z0_sm, 32)
        ok11 = "det_md5" in c_sm and "ascent" in c_sm
        if ok11:
            for j in (0, 1):
                pr = fwd_sm.probe(12, 32, b0_sm[j], c_sm["a_hi"], z0_sm, pwin_sm)
                ok11 = ok11 and md5_tensor(pr["zplus"]) == c_sm["det_md5"][f"b0j{j}_hi"]
        if "ascent" in c_sm:
            v0_arr = np.asarray(c_sm["ascent"]["v"], dtype=np.float64)
            prv = fwd_sm.probe(12, 32, v0_arr.astype(np.float32), c_sm["a_hi"],
                               z0_sm, pwin_sm)
            ok11 = ok11 and md5_tensor(prv["zplus"]) == c_sm["verify"]["det_md5"]["verify_a_hi"]
        else:
            ok11 = False
        smoke_checks(smoke, ok11, "S11_det_subset", "md5")
        # S13: стадия 1d на смок-клетке — в смоке force_1d: гоняется безусловно
        # (M2 r5.2: скрин — научный исход, гейт проверяет пайплайн, не данные)
        s1d = c_sm.get("stage1d")
        ok13 = (s1d is not None
                and s1d["testable"] is not None
                and (s1d["gap"] is None or np.isfinite(s1d["gap"]))
                and np.isfinite(s1d["ascent_tprime"]["lambda_vstar_tprime"]))
        smoke_checks(smoke, ok13, "S13_stage1d",
                     {"gap": s1d.get("gap") if s1d else None,
                      "test_guard": s1d.get("test_guard") if s1d else None})
        # S14_r65: TZ r6.5 — gQR per (doc,L) + Sham-FPR + qfut (report-only)
        # (1) gQR seed: smoke-клетка wiki L12 t32 → doc_idx=0, L_idx=1 → seed=1 (0..7)
        # (2) Sham: 3 ascents, конечные λ/v/A_sham/cos_sham; A_Q/cos_Q вычислены
        # (3) qfut_pct вычислен; (4) cos_gate_r65 (p90 cos_sham) конечен
        ok14a = (c_sm["b0"]["gqr_seed"] == 0 + DOCS.index("wiki") * 2
                 + LAYERS.index(12)  # = 1
                 and 0 <= c_sm["b0"]["gqr_seed"] <= 7)
        sham_blk = (s1d or {}).get("sham_fpr")
        ok14b = (sham_blk is not None and sham_blk["n_sham"] == N_SHAM
                 and len(sham_blk["ascents"]) == N_SHAM
                 and all(np.isfinite(a["lambda_vstar"]) and np.isfinite(a["cos_sham"])
                         and a["A_sham"] is not None and len(a["v"]) == D
                         for a in sham_blk["ascents"])
                 and sham_blk["A_Q"] is not None and sham_blk["cos_Q"] is not None
                 and np.isfinite(sham_blk["cos_real"]))
        ok14c = ((c_sm.get("b2") or {}).get("qfut_pct") is not None)
        cos_sham_sm = [a["cos_sham"] for a in sham_blk["ascents"]] if sham_blk else []
        cos_gate_sm = (float(np.percentile(cos_sham_sm, 90)) if cos_sham_sm else None)
        ok14d = cos_gate_sm is not None and np.isfinite(cos_gate_sm)
        smoke_checks(smoke, ok14a, "S14_r65_gqr_docL",
                     {"gqr_seed": c_sm["b0"]["gqr_seed"], "labels0": c_sm["b0"]["labels"][16]})
        smoke_checks(smoke, ok14b, "S14_r65_sham",
                     {"A_Q": sham_blk["A_Q"] if sham_blk else None,
                      "cos_Q": sham_blk["cos_Q"] if sham_blk else None,
                      "starts": [a["start_idx"] for a in sham_blk["ascents"]] if sham_blk else []})
        smoke_checks(smoke, ok14c, "S14_r65_qfut",
                     {"qfut_pct": (c_sm.get("b2") or {}).get("qfut_pct")})
        smoke_checks(smoke, ok14d, "S14_r65_cosgate",
                     {"cos_gate_smoke": cos_gate_sm})
        # S15_r67: TZ r6.7 — matched effort (смок: N_ASCENT=2, 1 primary-клетка)
        r67_blk = (s1d or {}).get("r6_7")
        msel_sm = (r67_blk or {}).get("matched_sel") or {}
        ok15 = (r67_blk is not None
                and msel_sm.get("sel_idx") is not None
                and len(msel_sm["sel_idx"]) == N_SHAM
                and len(set(msel_sm["sel_idx"])) == N_SHAM
                and msel_sm.get("A_Q_M0") is not None
                and 0.0 <= msel_sm["A_Q_M0"] <= 100.0
                and len(msel_sm.get("lam_t_ratio") or []) == N_SHAM
                and all(r is not None and np.isfinite(r)
                        for r in (msel_sm.get("lam_t_ratio") or []))
                and all(n <= N_ASCENT for n in (msel_sm.get("n_iters_used") or []))
                and msel_sm.get("v_norm_max_dev") is not None
                and msel_sm["v_norm_max_dev"] <= 1e-6
                and (r67_blk["matched_rand"]["A_Q_M0"]) is not None
                and r67_blk["A_Q_r65_report_only"] is not None
                and r67_blk["nonspecific_by_construction"] is True)
        smoke_checks(smoke, ok15, "S15_r67_matched",
                     {"sel_idx": msel_sm.get("sel_idx"),
                      "A_Q_M0": msel_sm.get("A_Q_M0"),
                      "A_Q_M1": msel_sm.get("A_Q_M1"),
                      "n_iters": msel_sm.get("n_iters_used"),
                      "lam_t_ratio": msel_sm.get("lam_t_ratio")})
    # ---- G-zero (wiki/0, t32, L23)
    fwd_g = fwds["wiki"]
    cell_g = next(c for c in cells if c["doc"] == "wiki" and c["L"] == 12 and c["t"] == 32
                  and c.get("amplitude_grid", "primary") == "primary")
    b0_g, _, _, _ = b0_full("wiki", 12, cell_g["cell_id"], baselines["wiki"]["hs"][12])
    gz = g_zero(fwd_g, 23, 32, b0_g[0], cell_g["a_hi"])
    logline(f"G-zero L23: max_dz_fut={gz['max_dz_fut']:.3e} gate={gz['gate_ok']}")
    if SMOKE:
        smoke_checks(smoke, gz["gate_ok"], "S9_gzero", gz["max_dz_fut"])

    # ---- r4 (TZ r6 §3.13): recovery-ветка по амплитуде — условная, ≤5 клеток
    # Триггер (запинено, r7/r9 N1): NOT_TESTABLE primary c mode=normal И linear-fail:
    # решательный κ (в окне, правило §3.5 r6) ИЛИ L1/L2-провал. ВНЕ: denom/below_floor-
    # провалы (причина не в нелинейности) и fallback. Сетка {1e-4, 3e-4}·‖h‖ (верхняя
    # точка = первичная a_lo); полный перепуск клетки той же per-cell-функцией (refs
    # ОБЯЗАНЫ перемеряться на recovery-амплитуде); fallback-правило не действует (r9 N1)
    # — только 10·floor denom-гейт.
    if not SMOKE and "recovery" not in stage_done:
        # r6.3 (ж): resume-dedup — если прогон упал внутри recovery-цикла (до
        # stage_done["recovery"]), в partial уже часть recovery-клеток; не дублируем
        # (иначе cells_r/global_recovery инфлируются дублями с тем же cell_id).
        existing_recovery_ids = {c["cell_id"] for c in cells
                                 if c.get("amplitude_grid") == "recovery"}
        recovery_targets = []
        for c in cells:
            if c.get("amplitude_grid", "primary") != "primary" \
                    or c["verdict"] != "NOT_TESTABLE":
                continue
            ver = c["verify"]
            if ver["mode"] != "normal":
                continue
            lin = ver["linear"]
            l12_fail = (lin.get("L1") is None or lin["L1"] > 0.10
                        or lin.get("L2") is None or not (1.9 <= lin["L2"] <= 2.1))
            if l12_fail or ver.get("kappa_blocked"):
                recovery_targets.append(c)
        tgt_ids = ", ".join(f"c{c['cell_id']}" for c in recovery_targets)
        over = (f" (бюджет 5 — {len(recovery_targets) - 5} не гоняется)"
                if len(recovery_targets) > 5 else "")
        logline(f"recovery: целей = {len(recovery_targets)} [{tgt_ids}]{over}")
        for c in recovery_targets[:5]:
            if c["cell_id"] in existing_recovery_ids:
                logline(f"recovery c{c['cell_id']}: skip (уже в partial, resume-dedup)")
                continue
            tstage(f"recovery_c{c['cell_id']}_start",
                   {"doc": c["doc"], "L": c["L"], "t": c["t"]})
            # t96: sibling=None — pos_spec перемеряет 16 направлений в t'=32 на
            # recovery-амплитуде (primary-референс sibling на иной амплитуде —
            # смешать линейное с нелинейным нельзя, r6 §3.13)
            rec_r = run_cell(fwds[c["doc"]], c["doc"], c["L"], c["t"], c["cell_id"],
                             baselines[c["doc"]]["z0"], baselines[c["doc"]]["hs"],
                             floor_map, floor_global,
                             a_lo_rel=A_LO_RECOVERY, a_hi_rel=A_HI_RECOVERY,
                             grid="recovery")
            cells.append(rec_r)
            existing_recovery_ids.add(c["cell_id"])
            partial["cells"] = cells
            save_partial()  # B2: чекпойнт после каждой recovery-клетки
            logline(f"recovery c{c['cell_id']}: verdict={rec_r['verdict']} "
                    f"mode={rec_r['verify']['mode']} linear_ok={rec_r['verify']['linear']['ok']} "
                    f"kappa_blocked={rec_r['verify'].get('kappa_blocked')}")
        stage_done["recovery"] = True
        save_partial()
    elif not SMOKE and "recovery" in stage_done:
        logline(f"recovery: skip (resume, stage_done) — "
                f"{sum(1 for c in cells if c.get('amplitude_grid') == 'recovery')} записей")

    # r4 (TZ r6 §3.13): разделение primary/recovery — ДО gates и вердиктов
    cells_p = [c for c in cells if c.get("amplitude_grid", "primary") == "primary"]
    cells_r = [c for c in cells if c.get("amplitude_grid") == "recovery"]

    # ---- main-only: secondary (K2), 1c, cext_ref (resume: stage_done-маркеры)
    secondary_res, s1c_res, cext_res = (partial["secondary_k2"], partial["nonlin_probe"],
                                        partial["cext_ref"])
    if not SMOKE:
        # r3 self-audit: мёртвая клетка (rec_min, eps0=0) — lam-вычисления дают 0/0;
        # отчётные блоки (secondary/s1c/cext) пропускают её с пометкой
        sec_cells = [(c["doc"], c["L"]) for c in cells
                     if c["t"] == 32 and c["doc"] in ("wiki", "math") and "ascent" in c
                     and c.get("amplitude_grid", "primary") == "primary"]
        for c in cells:
            if (c["t"] == 32 and c["doc"] in ("wiki", "math") and "ascent" not in c
                    and c.get("amplitude_grid", "primary") == "primary"):
                logline(f"secondary/s1c {c['doc']} L{c['L']}: SKIP — мёртвая клетка "
                        f"(eps0<=0, rec_min)")
        if "secondary" not in stage_done:
            for doc, L in sec_cells:
                c = next(x for x in cells if x["doc"] == doc and x["L"] == L and x["t"] == 32)
                fwd_c = fwds[doc]
                pwin = make_pwin(baselines[doc]["z0"], 32)
                b0_c, _, _, _ = b0_full(doc, L, c["cell_id"], baselines[doc]["hs"][L])
                logline(f"secondary {doc} L{L}: подъём на K2")
                sec_ctx = {"L": L, "t": 32, "a_hi": c["a_hi"], "pwin": pwin,
                           "z0": baselines[doc]["z0"], "eps0": c["eps0"],
                           "b0_q": _b0q_from_ref(c)}
                secondary_res[f"{doc}_L{L}_t32"] = secondary_k2(fwd_c, sec_ctx, b0_c, c["eps0"])
            stage_done["secondary"] = True
            save_partial()
        if "s1c" not in stage_done:
            for doc, L in sec_cells:
                c = next(x for x in cells if x["doc"] == doc and x["L"] == L and x["t"] == 32)
                fwd_c = fwds[doc]
                pwin = make_pwin(baselines[doc]["z0"], 32)
                ctx1c = {"L": L, "t": 32, "a_hi": c["a_hi"], "pwin": pwin,
                         "z0": baselines[doc]["z0"], "hnorm": c["hnorm"]}
                b0_c, _, _, _ = b0_full(doc, L, c["cell_id"], baselines[doc]["hs"][L])
                # r3 U2: v* из ascent (resume: list из JSON -> ndarray)
                vstar_c = np.asarray(c["ascent"]["v"], dtype=np.float64)
                s1c_res[f"{doc}_L{L}_t32"] = nonlin_probe_1c(fwd_c, ctx1c, b0_c, vstar_c)
            stage_done["s1c"] = True
            save_partial()
        if jcache is None:
            logline("cext_ref: SKIP — jcache не загружен (T4, TZ §6b: CPU-follow-up)")
        elif "cext" not in stage_done:
            for doc in DOCS:
                c12 = next(x for x in cells if x["doc"] == doc and x["L"] == 12 and x["t"] == 32)
                if "ascent" not in c12:
                    logline(f"cext_ref {doc}: SKIP — мёртвая клетка (eps0<=0, rec_min)")
                    continue
                pwin = make_pwin(baselines[doc]["z0"], 32)
                cext_res[doc] = cext_ref(fwds[doc], jcache, doc, baselines[doc]["z0"], pwin,
                                         12, 32, c12["a_hi"], c12["eps0"])
                logline(f"cext_ref {doc}: {cext_res[doc]['n_dirs']} dir")
            stage_done["cext"] = True
            save_partial()

    # N4 post-pass: eps0(t'=96)-диагностика для t32 клеток (0 доп. forward:
    # q пробы t' сохранены в pos_spec["probe_q_tprime"]); идемпотентен на resume
    for c in cells:
        if (c["t"] == 32 and c.get("pos_spec") is not None
                and "eps0_tprime_diag" not in c["pos_spec"]):
            sib96 = next((x for x in cells
                          if x["doc"] == c["doc"] and x["L"] == c["L"] and x["t"] == 96),
                         None)
            if (sib96 is not None and sib96["eps0"] > 0
                    and c["verify"]["per_amp"]["a_hi"]["lambda_K1_tau"][str(TAU_PRIMARY)] > 0):
                q96 = c["pos_spec"]["probe_q_tprime"]
                a_p = c["pos_spec"]["a_prime"]
                lam_v_t = c["verify"]["per_amp"]["a_hi"]["lambda_K1_tau"][str(TAU_PRIMARY)]
                Dden2 = a_p * a_p * TAU_PRIMARY * sib96["eps0"]
                lam2 = float(2.0 * np.mean([q96[str(k)] for k in K1])
                             / (q96["0"] + Dden2))
                c["pos_spec"]["eps0_tprime_diag"] = float(lam2 / lam_v_t)

    # ---- агрегированный gates-блок (M3 r5.2, схема TZ §13) — primary-only (r4: 
    # recovery-записи дублируют cell_id — деревья/глобальный счёт — первичная сетка)
    gates = {
        # r5.2.1 (E-m1): T4-skip — None («SKIP»), не False («провал»)
        "S1_sha": {"pool": pool_sha == POOL_SHA,
                   "jcache_l12": (None if no_jcache else (jc_sha == JCACHE_SHA)),
                   "fla_guard": guard_ok},
        "S1b_pool_fp": pool_fp_ok,
        "G_floor": {"n_unique": len(floor_map), "floor_global": floor_global,
                    "per_cell": {f"c{c['cell_id']}": c["floor"]["used"] for c in cells_p}},
        "G_b0_ortho": {f"c{c['cell_id']}": c["b0"]["checks"] for c in cells_p},
        "G_denom": {f"c{c['cell_id']}": {"cell": c["verify"]["denom_gate_cell"],
                                         "vstar": c["verify"]["denom_gate_vstar"]}
                    for c in cells_p},
        "G_linear": {f"c{c['cell_id']}": c["verify"]["linear"]["ok"] for c in cells_p},
        # r4 (TZ r6 §3.5): машинная видимость κ-гейта (решательный/шумовой + R1-гард)
        "G_kappa_r6": {f"c{c['cell_id']}": {
            "blocked": c["verify"].get("kappa_blocked"),
            "noise_unresolved_k": c["verify"].get("kappa_noise_unresolved_k"),
            "s_floor_degenerate_k": (c["verify"].get("s_floor") or {}).get("degenerate_k")}
            for c in cells_p},
        "G_vjp_fd": None,  # main: однократная FD-сверка VJP (ниже, 5 ф.-э.)
        "G_pos_spec_ref": {f"c{c['cell_id']}":
                           {"n_ref": c["pos_spec"]["n_ref"],
                            "n_ref_finite": c["pos_spec"].get("n_ref_finite", 0),
                            "ratios_finite": (bool(np.all(np.isfinite(c["pos_spec"]["ratio_ref"])))
                                              if c["pos_spec"]["ratio_ref"] else False)}
                           for c in cells_p if c.get("pos_spec") is not None},
    }
    if not SMOKE:
        # G_vjp_fd (main): каноническая FD-сверка на клетке c0 (wiki L12 t32):
        # 1 probe (2 fwd) + 1 vjp (grad-fwd + 2 bwd) = 5 ф.-э. (смета TZ §4 r5.2)
        tstage("g_vjp_fd")
        c0v = next(c for c in cells if c["doc"] == "wiki" and c["L"] == 12 and c["t"] == 32)
        fwd0v = fwds["wiki"]
        z0v = baselines["wiki"]["z0"]
        v5 = np.random.RandomState(SEED).standard_normal(D)
        v5 = (v5 / np.linalg.norm(v5)).astype(np.float32)
        a5 = c0v["a_hi"]
        pwin5 = make_pwin(z0v, 32)
        pr5 = fwd0v.probe(12, 32, v5, a5, z0v, pwin5)
        dz5 = {k: pr5[k]["dz"] for k in range(H + 1)}
        Ov5, Cv5 = vjp_leaf(fwd0v, 12, 32, dz5, a5, pwin5, v5, K1)
        Jv5 = {k: dz5[k] / a5 for k in range(H + 1)}
        c5 = {k: pwin5[32 + k] * Jv5[k] - (pwin5[32 + k] @ Jv5[k]) * pwin5[32 + k]
              for k in range(H + 1)}
        fd_ov = float(sum(float(c5[k] @ Jv5[k]) for k in K1))
        vjp_ov = float(Ov5 @ v5)
        fd_cv = float(c5[0] @ Jv5[0])
        vjp_cv = float(Cv5 @ v5)
        rel_ov = abs(vjp_ov - fd_ov) / max(abs(fd_ov), 1e-9)
        rel_cv = abs(vjp_cv - fd_cv) / max(abs(fd_cv), 1e-9)
        gates["G_vjp_fd"] = {"rel_ov": rel_ov, "rel_cv": rel_cv,
                             "ok": bool(rel_ov <= 0.05 and rel_cv <= 0.05)}
        logline(f"G_vjp_fd: rel_ov={rel_ov:.3e} rel_cv={rel_cv:.3e} "
                f"ok={gates['G_vjp_fd']['ok']}")
        assert gates["G_vjp_fd"]["ok"], ("G_vjp_fd FAIL: VJP отклоняется от "
                                         "централь. разностей >5% — подъёмы невалидны")

    # ---- вердикты (r4, TZ r6 §3.13: глобальный — ТОЛЬКО по первичной сетке)
    tstage("verdicts")
    # линейность провалилась на обеих сетках → NOT_TESTABLE (linear_fail_both_grids)
    for c in cells_p:
        cr = next((x for x in cells_r if x["cell_id"] == c["cell_id"]), None)
        if (cr is not None and c["verify"]["mode"] == "normal"
                and cr["verify"]["mode"] == "normal"):
            c["linear_fail_both_grids"] = bool(not c["verify"]["linear"]["ok"]
                                                and not cr["verify"]["linear"]["ok"])
    gverdict = global_verdict(cells_p)
    # TZ r6 §5: r6-дерево = r5.2 + SUB_THRESHOLD_FOUND (после SCRATCHPAD, до
    # n_found_sho=0-веток; DEAD_WEIGHT — как в r5.2). Оба дерева primary-only
    # (r9 N3). r6.3 (ж): единая функция global_verdict_r6 (инлайн-копия удалена —
    # 4 копии дерева = дедup-риск, аудит §6.6). Счётчики — для verdict_detail/лога.
    g_r6 = global_verdict_r6(cells_p)
    vs_p = [c["verdict"] for c in cells_p]
    found_p = [c for c in cells_p if c["verdict"] == "FOUND"]
    sho_p = [c for c in cells_p if c["verdict"] == "SHORT_HORIZON_ONLY"]
    n_found_sho_p = len(found_p) + len(sho_p)
    docs_found_p = sorted({c["doc"] for c in found_p + sho_p})
    n_pg_p = sum(1 for v in vs_p if v == "POSITION_GENERIC")
    n_red_p = sum(1 for v in vs_p if v == "REDUNDANT")
    n_nt_p = sum(1 for v in vs_p if v == "NOT_TESTABLE")
    n_nf_p = sum(1 for v in vs_p if v == "NOT_FOUND")
    n_ok8_p = sum(1 for c in cells_p
                  if c["verify"]["denom_gate_cell"] and c["verify"]["companion_ok"]
                  and c["verdict"] != "NOT_TESTABLE")
    n_dw_p = sum(1 for c in cells_p
                 if (c["verify"]["per_amp"]["a_hi"]["q"]["0"]
                     <= FLOOR_FACTOR * c["floor"]["used"]
                     and c["verify"]["per_amp"]["a_hi"]["qbar_fut"]
                     <= FLOOR_FACTOR * c["floor"]["used"]
                     and c["b0_qt_ahi_max"] <= FLOOR_FACTOR * c["floor"]["used"]
                     and c["b0_qbar_fut_max"] <= FLOOR_FACTOR * c["floor"]["used"]))
    def _blockers_p():
        return [f"n_found_sho={n_found_sho_p}≠0"] if n_found_sho_p > 0 else []
    gaps_p = {
        "SCRATCHPAD_CANDIDATE": {
            "n_found_sho": max(0, 4 - n_found_sho_p),
            "n_found": max(0, 2 - len(found_p)),
            "docs": max(0, 2 - len(docs_found_p)),
        },
        "POSITION_GENERIC_DOMINANT": {"n_found_sho": max(0, 1 - n_found_sho_p),
                                      "n_pg": max(0, 8 - n_pg_p),
                                      "blockers": _blockers_p()},
        "REDUNDANT_DOMINANT": {"n_found_sho": max(0, 1 - n_found_sho_p),
                               "n_red": max(0, 8 - n_red_p),
                               "blockers": _blockers_p()},
        "NOT_FOUND_IN_SUBSPACE": {"n_found_sho": max(0, 1 - n_found_sho_p),
                                  "n_ok8": max(0, 8 - n_ok8_p),
                                  "blockers": _blockers_p()},
    }
    logline(f"global verdict: {gverdict} (r5.2, primary-only) | r6-tree: {g_r6}"
            f" (r6, primary-only; r9 N3; recovery — exploratory, {len(cells_r)} записей)")
    logline("per-cell: " + " ".join(
        f"c{c['cell_id']}({c['doc']}L{c['L']}t{c['t']})={c['verdict']}" for c in cells_p))
    if cells_r:
        logline("recovery per-cell: " + " ".join(
            f"c{c['cell_id']}({c['doc']}L{c['L']}t{c['t']})={c['verdict']}" for c in cells_r))

    # ---- B5 (r5.2): дет-подмножество main (8 forward) ДО стадии 1b — reinit
    # null-весов in-place разрушил бы trained-baseline и md5-сверку гарантированно
    # бы «провалилась» на самом интересном прогоне.
    # r3 V3: det_main хранится в partial (на resume не теряется);
    # r3 V1: c0 без ascent (мёртвая клетка) — дет-блок пропускается с пометкой
    det_main = partial.get("det_main")
    if not SMOKE and "det_main" not in stage_done:
        doc0 = "wiki"
        c0 = next(c for c in cells if c["doc"] == doc0 and c["L"] == 12 and c["t"] == 32)
        if "ascent" not in c0:
            det_main = {"skipped": "c0 (wiki L12 t32) без ascent (мёртвая клетка)",
                        "all_ok": None}
            logline("det_main: SKIP — c0 без ascent (мёртвая клетка)")
        else:
            tstage("det_main")
            # 8 forward финального чек-блока: baseline(1) + b0 j=0,1 a_hi(4) +
            # verify v* a_hi(2) + floor(1); md5-сверка с сохранёнными
            fwd0 = fwds[doc0]
            z0r, hs0 = fwd0.baseline()
            md5 = {"baseline": md5_tensor(z0r)}
            b0_c, _, _, _ = b0_full(doc0, 12, c0["cell_id"], hs0[12])
            pwin0 = make_pwin(baselines[doc0]["z0"], 32)
            for j in (0, 1):
                pr = fwd0.probe(12, 32, b0_c[j], c0["a_hi"], baselines[doc0]["z0"], pwin0)
                md5[f"b0j{j}"] = md5_tensor(pr["zplus"])
            pwin0v = make_pwin(baselines[doc0]["z0"], 32)
            v0_arr = np.asarray(c0["ascent"]["v"], dtype=np.float64)  # resume: list из JSON
            prv = fwd0.probe(12, 32, v0_arr.astype(np.float32), c0["a_hi"],
                             baselines[doc0]["z0"], pwin0v)
            md5["verify_hi"] = md5_tensor(prv["zplus"])
            prf = fwd0.probe(12, 32, b0_c[0], A_FLOOR_REL * c0["hnorm"],
                             baselines[doc0]["z0"], pwin0v)
            md5["floor"] = md5_tensor(prf["zplus"])
            ok_all = (md5["baseline"] == baselines[doc0]["md5"]
                      and md5["b0j0"] == c0["det_md5"]["b0j0_hi"]
                      and md5["b0j1"] == c0["det_md5"]["b0j1_hi"]
                      and md5["verify_hi"] == c0["verify"]["det_md5"]["verify_a_hi"]
                      and md5["floor"] == c0["floor"]["at_t"]["md5"])
            det_main = {"md5": md5, "all_ok": bool(ok_all)}
            logline(f"det_main (8 forward): all_ok={ok_all}")
            if not ok_all:
                logline("det_main: ДЕТЕРМИНизм-сверка НЕ сошлась — артефакт помечен")
        partial["det_main"] = det_main
        stage_done["det_main"] = True
        save_partial()
    elif not SMOKE:
        logline(f"det_main: skip (resume, stage_done) — all_ok={det_main.get('all_ok') if det_main else None}")

    # ---- условная стадия 1b (только main, при SCRATCHPAD_CANDIDATE)
    # r4-fix (T4-main v2 crash): лок. переменные s1b_* — имя функции
    # stage1b_verdict НЕ затирается (v2: `stage1b_verdict = None` → вызов
    # None → TypeError; смок не покрывает (1b — main-only, требует
    # SCRATCHPAD_CANDIDATE))
    s1b_res, s1b_verdict = None, None
    if not SMOKE and gverdict == "SCRATCHPAD_CANDIDATE" and "stage1b" not in stage_done:
        tstage("stage1b_start")
        s1b_res = run_stage1b(model, pool_ids)
        s1b_verdict = stage1b_verdict(s1b_res, gverdict, cells)
        logline(f"stage 1b verdict: {s1b_verdict}")
        partial["stage1b"] = {"cells": s1b_res, "verdict": s1b_verdict}
        stage_done["stage1b"] = True
        save_partial()
    elif not SMOKE and "stage1b" in stage_done and partial.get("stage1b"):
        s1b_res = partial["stage1b"]["cells"]
        s1b_verdict = partial["stage1b"]["verdict"]
        logline(f"stage 1b: skip (resume) — verdict={s1b_verdict}")
    elif (not SMOKE and "stage1b" in stage_done
          and not partial.get("stage1b")):
        # r6.3 (е): fail-loud — stage_done без данных (класс kfail-бага, аудит §6.4):
        # ранее сценарий молча давал s1b_verdict=None в артефакт.
        raise SystemExit("stage1b: stage_done='stage1b' без данных в partial — "
                         "коррупция чекпоинта, артефакт не считается")

    # ---- TZ r6.5: Sham-FPR + qfut агрегаты (report-only)
    all_recs = list(cells) + (s1b_res if s1b_res else [])
    cos_sham_all = []
    for c in all_recs:
        s1d = c.get("stage1d")
        if s1d and "sham_fpr" in s1d:
            for s in s1d["sham_fpr"]["ascents"]:
                if s.get("cos_sham") is not None:
                    cos_sham_all.append(s["cos_sham"])
    cos_gate_r65 = (float(np.percentile(cos_sham_all, 90)) if cos_sham_all else None)
    # qfut co-диагностик: primary FOUND/SHO с qfut_pct >= 50 (would-be co-гейт)
    cells_p_all = [c for c in cells if c.get("amplitude_grid", "primary") == "primary"]
    qfut_found_sho = [c for c in cells_p_all
                      if c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY")]
    qfut_pass = [c for c in qfut_found_sho
                 if (c.get("b2") or {}).get("qfut_pct") is not None
                 and c["b2"]["qfut_pct"] >= 50]
    r6_5_diag = {
        "cos_gate_r65": cos_gate_r65,
        "cos_sham_n": len(cos_sham_all),
        "cos_sham_note": ("p90 всех cos_sham (60 значений (3 sham × 20 клеток); "
                          "слабый пилот — bootstrap-CI не считался); "
                          "r6.5-пасс — по 0.95"),
        "qfut": {
            "rule": "qfut_pct >= 50 (AND с 1d-гейтом) — would-be co-гейт (report-only)",
            "n_primary_found_sho": len(qfut_found_sho),
            "n_qfut_pass": len(qfut_pass),
            "cells": {f"c{c['cell_id']}": (c.get("b2") or {}).get("qfut_pct")
                      for c in qfut_found_sho},
            "note": "report-only (r6.5); драйвером — след. ревизия",
        },
    }
    logline(f"r6.5: cos_gate_r65={cos_gate_r65} (n={len(cos_sham_all)}); "
            f"qfut pass={len(qfut_pass)}/{len(qfut_found_sho)}")

    # ---- TZ r6.7: matched effort — X/X_M1/X_rand по 16 primary (verdict r6.7)
    _prereg_path = os.path.join(ROOT, "docs", "AT2e_prereg.md")
    prereg_sha = (sha256_file(_prereg_path) if os.path.exists(_prereg_path) else None)
    logline(f"r6.7: prereg_sha256={prereg_sha[:12] if prereg_sha else 'N/A (T4: файла в ядре нет; сверка post-hoc C1)'}")
    r67_prim = [c for c in cells_p_all
                if (c.get("stage1d") or {}).get("r6_7")]
    r67_null = [c for c in (s1b_res or [])
                if (c.get("stage1d") or {}).get("r6_7")]
    X = sum(1 for c in r67_prim if c["stage1d"]["r6_7"].get("strict_max") is True)
    X_M1 = (sum(1 for c in r67_prim
                if c["stage1d"]["r6_7"].get("strict_max_M1") is True)
            if R67_M1 else None)
    X_rand = sum(1 for c in r67_prim
                 if c["stage1d"]["r6_7"].get("strict_max_rand") is True)
    _r67_n = len(r67_prim)
    if SMOKE:
        verdict_r67, reason_r67 = "NOT_TESTABLE", f"смок (n={_r67_n} < 16 — предикат при n=16)"
    elif _r67_n < 16:
        verdict_r67, reason_r67 = "NOT_TESTABLE", (f"n={_r67_n} < 16 primary-клеток с "
                                                    f"r6_7-блоком — предикат рассчитан при n=16 (TZ r6.7 §3)")
    elif X >= 9:
        verdict_r67 = "SPECIFIC_TRANSFER"
        reason_r67 = (f"X={X}/16 ≥ 9 (P(H₀) = 0.00747 — верхняя граница type-I; "
                      f"тест консервативен: при H₀ ожидание ≤ 25%)")
    elif X <= 5:
        verdict_r67, reason_r67 = "NOT_SPECIFIC_TRANSFER", f"X={X}/16 ≤ 5 (P(H₀) = 0.81035)"
    else:
        verdict_r67, reason_r67 = "INCONCLUSIVE", f"X={X}/16 ∈ [6, 8] — тест не решён (публикуется как есть)"
    # оговорка (TZ r6.7 §3): ratio < 0.9 — вердикт SPECIFIC_TRANSFER ослабленный
    n_ratio_lt09 = sum(1 for c in r67_prim
                       if any(r is not None and r < 0.9
                              for r in (c["stage1d"]["r6_7"]["matched_sel"]["lam_t_ratio"] or [])))
    if verdict_r67 == "SPECIFIC_TRANSFER" and n_ratio_lt09 > 0:
        reason_r67 += (f"; ОСЛАБЛЕН: ratio<0.9 в {n_ratio_lt09}/16 клетках "
                       f"(выравнивание при t не достигнуто, TZ r6.7 §3)")
    transfer_only = bool(R67_M1 and X >= 9 and X_M1 is not None and X_M1 <= 5)
    if transfer_only:
        reason_r67 += (f"; TRANSFER_ONLY_ADVANTAGE: X={X}≥9 но X_M1={X_M1}≤5 — "
                       f"преимущество переноса исчезает при равном подъёме в t′")
    r6_7 = {
        "machine": MACHINE, "machine_subrevision": MACHINE_SUBREV,
        "prereg_sha256": prereg_sha,
        "script_sha": script_sha,
        "X": X, "X_M1": X_M1, "X_rand": X_rand,
        "n_primary": 16,  # правило (TZ r6.7 §3: предикат при n=16)
        "n_primary_with_block": _r67_n,
        "n_null_with_block": len(r67_null),
        "m1_enabled": R67_M1,
        "n_cells_ratio_lt09": n_ratio_lt09,
        "transfer_only_advantage": transfer_only,
        "verdict_r67": verdict_r67,
        "verdict_reason": reason_r67,
        "r6_7_null": {f"c{c['cell_id']}":
                      c["stage1d"]["r6_7"]["matched_sel"]["A_Q_M0"] for c in r67_null},
        "binom": {"p_ge9": 0.00747, "p_ge10": 0.00164, "p_ge8": 0.02713,
                  "p_le5": 0.81035, "rule": "H0: обменность по переносу, p=0.25, n=16"},
        "rule": ("X = #{primary-клеток: A_real — строгий максимум пула {real, 3×S_sel}, "
                 "M0, выровненное усилие}; SPECIFIC_TRANSFER ⇔ X≥9; "
                 "NOT_SPECIFIC_TRANSFER ⇔ X≤5; INCONCLUSIVE ⇔ 6≤X≤8 (TZ r6.7 §3)"),
    }
    logline(f"r6.7: X={X}/16 X_M1={X_M1} X_rand={X_rand} verdict={verdict_r67} "
            f"(n_ratio_lt09={n_ratio_lt09}"
            f"{', TRANSFER_ONLY_ADVANTAGE' if transfer_only else ''})")

    # ---- TZ r6.7 §5: in-run гейты C2/C3 (ABORT при провале; C0/C1/C4/C7 — post-hoc)
    r67_c2, r67_c3 = {}, {}
    c2_ok, c3_ok = True, True
    for c in r67_prim + r67_null:
        r67c = c["stage1d"]["r6_7"]
        msel = r67c["matched_sel"]
        tag = f"c{c['cell_id']}"
        # C2(б): ‖v‖−1 ≤ 1e-6 по всем стартам и финалам
        if msel["v_norm_max_dev"] is not None and msel["v_norm_max_dev"] > 1e-6:
            c2_ok = False
        # C2(в): sel_idx — три РАЗНЫХ индекса; не содержит v0_idx (если < 32)
        si = msel["sel_idx"]
        v0i = c["ascent"]["v0_idx"]
        if (len(si) != N_SHAM or len(set(si)) != N_SHAM
                or (v0i is not None and v0i < 32 and v0i in si)):
            c2_ok = False
        # C2(а): бюджеты — N_ASCENT режима; ранний выход только стандартными
        # механизмами (ascent_stop ∈ {rel_stop, eta_floor, power_limit})
        for k in range(len(msel["ascent_stop"])):
            st = msel["ascent_stop"][k]
            if st not in ("rel_stop", "eta_floor", "power_limit"):
                c2_ok = False
            if (not SMOKE and st == "power_limit"
                    and msel["n_iters_used"][k] < N_ASCENT):
                c2_ok = False
        if R67_M1 and msel["n_iters_real_M1"] is not None:
            st_m1 = msel["real_M1_ascent_stop"]
            if (st_m1 not in ("rel_stop", "eta_floor", "power_limit")
                    or (not SMOKE and st_m1 == "power_limit"
                        and msel["n_iters_real_M1"] < N_ASCENT)):
                c2_ok = False
        for k in range(len(r67c["matched_rand"]["ascent_stop_t"])):
            st_r = r67c["matched_rand"]["ascent_stop_t"][k]
            if (st_r not in ("rel_stop", "eta_floor", "power_limit")
                    or (not SMOKE and st_r == "power_limit"
                        and r67c["matched_rand"]["n_iters_t"][k] < N_ASCENT)):
                c2_ok = False
        # C3: A_sham_M0[j] не совпадает с A_real до 1e-12
        A_re = r67c["A_real"]
        n_eq = (sum(1 for a in msel["A_sham_M0"]
                    if a is not None and A_re is not None and abs(a - A_re) < 1e-12)
                if A_re is not None else 0)
        if n_eq > 0:
            c3_ok = False
        r67_c2[tag] = {"v_norm_max_dev": msel["v_norm_max_dev"],
                       "sel_idx": si, "n_iters_used": msel["n_iters_used"],
                       "ascent_stop": msel["ascent_stop"],
                       "n_iters_real_M1": msel["n_iters_real_M1"],
                       "real_M1_ascent_stop": msel["real_M1_ascent_stop"],
                       "rand_n_iters_t": r67c["matched_rand"]["n_iters_t"],
                       "rand_ascent_stop_t": r67c["matched_rand"]["ascent_stop_t"]}
        r67_c3[tag] = {"n_A_sham_M0_eq_A_real_1e12": n_eq, "sel_idx": si}
    gates["r67_C2"] = {"ok": bool(c2_ok), "per_cell": r67_c2}
    gates["r67_C3"] = {"ok": bool(c3_ok), "per_cell": r67_c3}
    logline(f"r6.7 in-run gates: C2 ok={c2_ok}, C3 ok={c3_ok} "
            f"(C0/C1/C4/C7 — post-hoc)")
    if not (c2_ok and c3_ok):
        raise SystemExit("r6.7 in-run gate FAIL (C2/C3) — status: abort, "
                         "вердикт r6.7 не публикуется (TZ r6.7 §5)")

    # ---- артефакт
    tstage("artifact")
    finished = time.time()
    artifact = {
        "header": {"run": RUN_NAME, "run_revision": f"{REVISION} (TZ {TZ_LABEL})",
                   "machine": MACHINE, "machine_subrevision": MACHINE_SUBREV,
                   "script_sha": script_sha, "seed": SEED, "device": DEVICE,
                   "model": MODEL_DIR,
                   "transformers_version": transformers.__version__,  # r3 V6
                   "canary": None,  # r3 V6: CPU-run (T4-canary — только в T4-обёртке, TZ §6b)
                   "forward_s": 4.33, "vjp_s": 8.41,  # r3 V6: провенанс (pre-study r1, TZ §6)
                   # TZ r6 §13 (р10 нитка): измеренные константы (pre-study r1/r3, TZ §6)
                   "measured_constants": {"cpu_iter_s": 28.1, "cpu_iter_fe": 6.5,
                                          "trial_fe": 2, "t4_iter_s": 1.48,
                                          "t4_fwd_s": 0.20, "t4_fe_per_min": 170,
                                          # r6.2 (ж): r5-измеренный темп: 9926 ф.-э. / 86.17 мин
                                          "t4_fe_per_min_r5": 115.2},
                   "log": os.path.join(RESULTS, f"{RUN_NAME}.log"),
                   "started_at": started_iso,
                   "finished_at": datetime.now().isoformat(),
                   "duration_s": round(finished - t_start, 1), "status": None},
        "config": cfg,
        "smoke": smoke if SMOKE else None,
        "gates": gates,
        "gzero_L23": gz,
        "cells": cells,
        "secondary_k2": secondary_res or None,
        "nonlin_probe": s1c_res or None,
        "cext_ref": cext_res or None,
        "det_main": det_main,
        "verdicts": {"per_cell": {f"c{c['cell_id']}": c["verdict"] for c in cells_p},
                     "per_cell_recovery": ({f"c{c['cell_id']}": c["verdict"] for c in cells_r}
                                           if cells_r else None),
                     "global": gverdict,
                     # TZ r6 §5: оба дерева primary-only (r9 N3); r5.2 = global
                     # (заморожено), r6 = +SUB_THRESHOLD_FOUND
                     "global_under_r5_2_tree": gverdict,
                     "global_under_r6_tree": g_r6,
                     # TZ r6 §5: verdict_detail — счётчики, gaps, split
                     "verdict_detail": {
                         "n_found": len(found_p), "n_sho": len(sho_p),
                         "n_found_sho": n_found_sho_p, "n_pg": n_pg_p,
                         "n_red": n_red_p, "n_not_testable": n_nt_p,
                         "n_not_found": n_nf_p, "n_ok8": n_ok8_p,
                         "docs_found": docs_found_p,
                         "gaps_to_labels": gaps_p,
                         "split": {"primary": len(cells_p), "recovery": len(cells_r)},
                     },
                     # r4 (TZ r6 §3.13): recovery — отдельный exploratory-счёт
                     # («линеен при 1/3 первичной дозы»), НЕ входит в глобальный
                     "global_recovery": ({
                         "n_cells": len(cells_r),
                         "n_found_sho": sum(1 for c in cells_r
                                            if c["verdict"] in ("FOUND", "SHORT_HORIZON_ONLY")),
                         "per_cell": {f"c{c['cell_id']}":
                                      f"{c['doc']} L{c['L']} t{c['t']}={c['verdict']}"
                                      for c in cells_r},
                         "note": ("exploratory (r6 §3.13): 'линеен при 1/3 первичной "
                                  "дозы'; не входит в глобальный вердикт — первичная "
                                  "сетка только")}
                        if cells_r else None),
                     "final": s1b_verdict if s1b_verdict else gverdict},
        "stage1b": ({"seed_null": SEED_NULL, "n_cells": len(s1b_res),
                     "cells": s1b_res,
                     "verdict": s1b_verdict} if s1b_res else None),
        # TZ r6.5 (б/в): Sham-FPR + qfut агрегаты (report-only)
        "r6_5": r6_5_diag,
        # TZ r6.7: matched effort — X/X_M1/X_rand + verdict r6.7
        "r6_7": r6_7,
        "invariants": {
            "1_fla_guard": guard_ok,
            "2_num_denom_one_forward": True,  # q_t и q_fut — из одного forward-пара (механика probe)
            "4_q_and_kappa_reported": True,
            "12_relative_amplitude": True,
            "14_rank_screen": True,
            "15_companion_abs": True,
            "16_single_ensemble": True,
            "18_transfer_gap": True,  # r3 минор: 1d гоняется и в смоке (force_1d, S13)
            "r4_s_floor_kappa": True,    # TZ r6 §3.5: S_floor самокалибровка + k-окно M2 + R1-гард
            "r5_sfloor_18dirs": False,   # TZ r6.1 (а) ЗАМОРОЖЕН: 18-направл. a_floor-прогон
                                         # исключён в r6.2+ (S_floor = ± асимметрия на a_hi)
            "r5_kappa_dual_threshold": False,  # TZ r6.1 (б) ЗАМОРОЖЕН: двойной порог отменён
                                               # в r6.2 (эмпирика первична); r6.3 (к) — a-scale r_D
            "r6_kappa_rdisc": True,       # TZ r6.3 (а): решательный = s_hi>0.5 И r_D>=6.75
            "r6_4_pos_robustness": True,  # TZ r6.4 (а): pos_robustness (principal
                                          # angles) + effort_test — report-поля;
                                          # 0.3-гейт — драйвер вердиктов (как в r6.3)
            "r6_5_gqr_docL": True,          # TZ r6.5 (а): gQR per (doc, L) — re-якорение
            # (B0(t)=B0(t')); null — SEED_NULL namespace (1235..1241)
            "r6_5_sham_fpr": True,          # TZ r6.5 (б): Sham-асцент FPR-калибровка
            # (A_Q/cos_Q/cos_gate_r65) + qfut co-диагностик (в) — report-only;
            # verdict-машина = r6.3/r6.4 (0.3-гейт — драйвер, не меняется)
            "r6_7_matched_effort": True,     # TZ r6.7: S_sel/S_rand/M1 — выровненное усилие;
            # X/X_M1/X_rand + verdict r6.7 (новый предикат); r6.5-машина —
            # report-only (nonspecific_by_construction)
            "r5_nascent_16": True,         # TZ r6.1 (в): N_ASCENT 8 → 16
            "r4_monotone_ascent": True,  # TZ r6 §3.4: backtracking — монотонная неубывающая траектория
        },
    }
    # r6.3 (е): не-finite в выведенных величинах — в артефакт (аудит §6.3);
    # _san молча даёт None — без этого списка коррумпированное поле неотличимо
    # от законного «нет значения»
    artifact["audit_nonfinite"] = _finite_derived(artifact)
    art_path = os.path.join(RESULTS, f"{RUN_NAME}.json")
    log_path = os.path.join(RESULTS, f"{RUN_NAME}.log")
    # предварительный dump (S12 проверяет его парсингом)
    with open(art_path, "w") as f:
        json.dump(_san(artifact), f, ensure_ascii=False, separators=(",", ":"),
                  allow_nan=False)  # r6.4: компактный (indent=1 = 10MB > git-порога); r6.7 C6: fail-loud на NaN
    # S12: артефакт валиден — парсинг + покрытие схемы (r5.2 M3: gates-блок на месте)
    if SMOKE:
        try:
            back = json.load(open(art_path))
            # r3 V6: S12 — schema-покрытие: gates + r3-поля (header/verify/ascent/b0)
            c0x = back["cells"][0]
            ok12 = (back.get("gates") is not None and back.get("cells") is not None
                    and back.get("verdicts") is not None and len(back["cells"]) == len(cells)
                    and back["header"].get("transformers_version") is not None
                    # canary: в CPU-ранге = None (легитимно, TZ §13) — проверяем КЛЮЧ
                    and "canary" in back["header"]
                    and back["header"].get("forward_s") is not None
                    and c0x["verify"]["per_amp"]["a_hi"].get("denom_eps_share_tau") is not None
                    and ("ascent" in c0x and c0x["ascent"].get("eps_ascent") is not None
                         or "ascent" not in c0x)
                    and len(c0x["b0"].get("per_dir", [])) == 32)
            smoke_checks(smoke, ok12, "S12_artifact",
                         {"gates_keys": sorted(back.get("gates", {}).keys())})
        except Exception as e:
            smoke_checks(smoke, False, "S12_artifact", str(e))
    smoke_ok = all(v["ok"] for v in smoke.values()) if SMOKE else True
    status = ("smoke" if smoke_ok else "smoke_fail") if SMOKE else "ok"
    # r3 минор: детерминизм-провал не гасится "ok"
    if (status == "ok" and det_main is not None
            and det_main.get("all_ok") is False):
        status = "ok_det_warn"
    # M4 (r5.2): маркер в _LOG ДО записи лог-файла (регресс AT2d m7: маркер
    # после write — вне файла)
    if SMOKE:
        if not smoke_ok:
            logline("SMOKE: есть провалы — артефакт не считается, стоп (пересмоук)")
        logline("AT2E_SMOKE_DONE" if smoke_ok else "AT2E_SMOKE_FAIL")
    else:
        logline("AT2E_MAIN_DONE")
    log_content = "\n".join(_LOG) + "\n"
    with open(log_path, "w") as f:
        f.write(log_content)
    artifact["header"]["status"] = status
    artifact["header"]["log_md5"] = hashlib.md5(log_content.encode()).hexdigest()
    if SMOKE:
        artifact["smoke"] = smoke
    with open(art_path, "w") as f:
        json.dump(_san(artifact), f, ensure_ascii=False, separators=(",", ":"),
                  allow_nan=False)  # r6.4: компактный (indent=1 = 10MB > git-порога); r6.7 C6: fail-loud на NaN
    # manifest — отдельный файл: sha256 финального артефакта
    manifest = {"script_sha": script_sha,
                "machine": MACHINE, "machine_subrevision": MACHINE_SUBREV,
                "log_sha": artifact["header"]["log_md5"],
                "artifact_sha": sha256_file(art_path),
                "trackio_run": RUN_NAME,
                "started_at": artifact["header"]["started_at"],
                "finished_at": artifact["header"]["finished_at"]}
    man_path = os.path.join(RESULTS, f"{RUN_NAME}.manifest.json")
    with open(man_path, "w") as f:
        json.dump(_san(manifest), f, ensure_ascii=False, indent=1, allow_nan=False)  # r6.7 C6
    if SMOKE:
        if not smoke_ok:
            trackio_finish("interrupted")
            raise SystemExit(1)
        trackio_finish("ok")
    else:
        trackio_finish("ok")

def _b0q_from_ref(c):
    """b0_q (per j: q per k при a_hi) из cell-rec (хранится явно, run_cell)."""
    return c["b0_q_hi"]


def canary_mode():
    """T4-canary (TZ §6b r3; review r3 §5.1): wiki/0 t=32, ОБЕ клетки L11+L12 (полный
    пайплайн — ascent с retain-двойным backward) + baseline всех 4 доков (VRAM-footprint:
    4 × 128 × 248320 × 4 B ≈ 0.5 GB, держатся в памяти на время клеток).
    Гейты: (1) VRAM_peak ≤ 12 GB; (2) GPU-дет — двойной forward md5; (3) wall-цена
    fwd/bwd → фиксация T4-бюджета. Провал → AT2E_T4_CANARY_FAIL + SystemExit(1)."""
    global _TRACK_RUN
    t_start = time.time()
    assert DEVICE == "cuda", "canary — T4-only (AT2E_DEVICE=cuda)"
    script_sha = (sha256_file(os.path.abspath(__file__)) if "__file__" in globals()
                  else (os.environ.get("AT2E_SCRIPT_SHA") or "embedded-no-sha"))
    started_iso = datetime.now().isoformat()
    cfg = {"device": DEVICE, "model": MODEL_DIR, "revision": REVISION,
           "tz": f"{TZ_LABEL} (canary)", "script_sha": script_sha, "seed": SEED,
           "started_at": started_iso, "canary": True}
    trackio_start(cfg)
    atexit.register(trackio_crash)
    logline(f"AT2e T4-canary: script_sha={script_sha[:12]}, device={DEVICE}")

    pool_sha = sha256_file(POOL)
    assert pool_sha == POOL_SHA, f"S1 FAIL: pool sha {pool_sha}"
    assert sys.modules.get("fla") is None, "S1 FAIL: fla guard"
    logline("S1: pool sha OK + fla guard (jcache — T4 skip, §6b)")

    model = load_model()
    pool, pool_ids = load_pool()
    # baseline всех 4 доков (footprint per review r3 §5.1)
    fwds, baselines = {}, {}
    for doc in DOCS:
        ids = torch.as_tensor(pool_ids[doc][None]).to(DEVICE)
        mask = torch.ones((1, S_LEN), dtype=torch.long).to(DEVICE)
        fwd = Fwd(model, ids, mask)
        z0, hs = fwd.baseline()
        fwds[doc] = fwd
        baselines[doc] = {"z0": z0, "hs": hs, "md5": md5_tensor(z0)}
    # (2) GPU-дет: двойной forward md5 (wiki)
    z0b, _ = fwds["wiki"].baseline(need_hidden=False)
    det_ok = bool(baselines["wiki"]["md5"] == md5_tensor(z0b))
    logline(f"GPU det (wiki baseline x2): {det_ok}")
    vram_after_baselines = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()

    # floor pre-pass wiki L11/L12 (4 замера, 8 fwd)
    floor_map = {}
    z0w, hsw = baselines["wiki"]["z0"], baselines["wiki"]["hs"]
    for li, L in enumerate(LAYERS):
        b0_f, _, _, _ = b0_full("wiki", L, 0, hsw[L])
        for t in (32, 96):
            ctx = {"L": L, "t": t, "hnorm": float(hsw[L][t].double().cpu().norm()),
                   "z0": z0w, "pwin": make_pwin(z0w, t)}
            floor_map[("wiki", L, t)] = measure_floor(fwds["wiki"], ctx, b0_f)
    floor_global = max(f["used"] for f in floor_map.values())
    logline(f"floor pre-pass (wiki, 4 замера): floor_global={floor_global:.3e}")

    # обе клетки L11+L12 t=32 — полный пайплайн (ascent: retain-двойной backward)
    cells = []
    for li, L in enumerate(LAYERS):
        tstage(f"canary_cell_L{L}_start")
        rec = run_cell(fwds["wiki"], "wiki", L, 32, li * 8, z0w, hsw,
                       floor_map, floor_global)
        cells.append(rec)
        logline(f"canary L{L}: eps0={rec.get('eps0')} verdict={rec.get('verdict')} "
                f"ascent={'yes' if 'ascent' in rec else 'NO (rec_min)'}")
    vram_peak = torch.cuda.max_memory_allocated() / 2**30

    # (3) wall-цена: fwd (baseline x2) и vjp (1 probe + 1 vjp_leaf)
    t0 = time.time()
    fwds["wiki"].baseline(need_hidden=False)
    fwds["wiki"].baseline(need_hidden=False)
    fwd_s = (time.time() - t0) / 2.0
    b0_c, _, _, _ = b0_full("wiki", 12, 0, hsw[12])
    a_c = 1e-3 * float(hsw[12][32].double().cpu().norm())
    t0 = time.time()
    pr_c = fwds["wiki"].probe(12, 32, b0_c[0], a_c, z0w, make_pwin(z0w, 32))
    t_probe = time.time() - t0
    dz_c = {k: pr_c[k]["dz"] for k in range(H + 1)}
    t0 = time.time()
    vjp_leaf(fwds["wiki"], 12, 32, dz_c, a_c, make_pwin(z0w, 32), b0_c[0], K1)
    vjp_s = time.time() - t0
    logline(f"wall: fwd={fwd_s:.2f}s vjp(1 grad-fwd + 2 bwd)={vjp_s:.2f}s "
            f"(probe={t_probe:.2f}s)")

    ok_vram = bool(vram_peak <= 12.0)
    ok_det = bool(det_ok)
    ok_cells = all("ascent" in c and c["eps0"] > 0 for c in cells)
    canary_ok = bool(ok_vram and ok_det and ok_cells)
    artifact = {
        "header": {"run": "at2e_t4_canary", "script_sha": script_sha,
                   "device": DEVICE, "model": MODEL_DIR,
                   "started_at": started_iso,
                   "finished_at": datetime.now().isoformat(),
                   "duration_s": round(time.time() - t_start, 1),
                   "vram_peak_gb": round(vram_peak, 3),
                   "vram_after_baselines_gb": round(vram_after_baselines, 3),
                   "fwd_s": round(fwd_s, 3), "vjp_s": round(vjp_s, 3),
                   "status": "ok" if canary_ok else "canary_fail"},
        "config": cfg,
        "gates": {"vram_peak_le_12gb": ok_vram, "gpu_det": ok_det,
                  "both_cells_ascent": ok_cells},
        "cells": [{"cell_id": c["cell_id"], "L": c["L"], "verdict": c["verdict"],
                   "eps0": c.get("eps0"),
                   "ascent": ({"vstar_argmax": c["ascent"]["vstar_argmax"],
                               "lambda_vstar": c["ascent"]["lambda_vstar"]}
                              if "ascent" in c else None)} for c in cells],
    }
    art_path = os.path.join(RESULTS, "at2e_t4_canary.json")
    os.makedirs(RESULTS, exist_ok=True)
    with open(art_path, "w") as f:
        json.dump(_san(artifact), f, ensure_ascii=False, separators=(",", ":"))  # r6.4: компактный (indent=1 = 10MB > git-порога)
    logline(f"canary: vram_peak={vram_peak:.2f}GB (<=12: {ok_vram}) det={ok_det} "
            f"cells_ok={ok_cells} -> {'PASS' if canary_ok else 'FAIL'}")
    if canary_ok:
        logline("AT2E_T4_CANARY_DONE")
    else:
        logline("AT2E_T4_CANARY_FAIL")
    # r3-fix (ревью-нота canary-r1): маркер ДО записи лога (main-порядок;
    # canary-r1 лог писался до маркерной logline — маркер был только в stdout)
    log_content = "\n".join(_LOG) + "\n"
    with open(os.path.join(RESULTS, "at2e_t4_canary.log"), "w") as f:
        f.write(log_content)
    if canary_ok:
        trackio_finish("ok")
    else:
        trackio_finish("interrupted")
        raise SystemExit(1)


def reanalysis_mode():
    """--reanalysis [path] [tree]: disk-реанализ frozen raw-артефакта БЕЗ форвардов —
    пересчёт вердиктов (чистые функции) по сохранённым метрикам + сверка со
    сохранёнными. r6.3 (ж): tree=r5.2|r6 (дефолт r6 — последний прогон); r6-дерево
    (global_under_r6_tree, SUB_THRESHOLD_FOUND) теперь воспроизводится."""
    i = sys.argv.index("--reanalysis")
    path = sys.argv[i + 1] if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--") \
        else os.path.join(RESULTS, "at2e_s1_r6.json")
    tree = "r6"
    for j in range(i + 1, len(sys.argv)):
        if sys.argv[j] in ("r5.2", "r6"):
            tree = sys.argv[j]
    gfun = global_verdict_r6 if tree == "r6" else global_verdict
    stored_key = "global_under_r6_tree" if tree == "r6" else "global"
    art = json.load(open(path))
    cells = art["cells"]
    cells_p = [c for c in cells if c.get("amplitude_grid", "primary") == "primary"]
    cells_r = [c for c in cells if c.get("amplitude_grid") == "recovery"]
    out, out_r = [], []
    mismatch = 0
    for c in cells_p:
        v = cell_verdict(c)
        if v != c["verdict"]:
            mismatch += 1
            logline(f"reanalysis c{c['cell_id']}: {c['verdict']} -> {v} (МИСМАТЧ)")
        out.append(v)
    for c in cells_r:
        v = cell_verdict(c)
        if v != c["verdict"]:
            mismatch += 1
            logline(f"reanalysis recovery c{c['cell_id']}: {c['verdict']} -> {v} (МИСМАТЧ)")
        out_r.append(v)
    g = gfun(cells_p)
    stored_g = art.get("verdicts", {}).get(stored_key, art.get("verdicts", {}).get("global"))
    logline(f"reanalysis global ({tree}): {g} (сохранено {stored_key}: {stored_g}), "
            f"mismatch={mismatch}")
    out_path = path.replace(".json", f"_reanalysis_{tree}.json")
    with open(out_path, "w") as f:
        json.dump(_san({"source": path, "tree": tree, "per_cell": out,
                        "per_cell_recovery": out_r or None,
                        "global": g, "stored_global": stored_g, "mismatch": mismatch}),
                  f, ensure_ascii=False, indent=1)
    logline(f"AT2E_REANALYSIS_DONE {out_path}")


if __name__ == "__main__":
    main()
