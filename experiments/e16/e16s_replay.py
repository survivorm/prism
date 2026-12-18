#!/usr/bin/env python3
"""E-16s P1: основной безобучательный реплей (ТЗ r21, `docs/dynamic/TZ_E16s.md`).

Три стадии — три ОТДЕЛЬНЫХ процесса (ТЗ §3.4; разделение фаз — условие корректности G17:
в одном процессе пик студента мерит не возвращённую арену учителя):

  teacher — 4B-учитель (bf16): `J_tgt`/`p_L` для ВСЕХ 460 позиций 8-документного пина
            (M-транспорт `J_U@M`, без `[256,V]`: G16/G16b, эталон G4b fp64 чанками,
            G4 fused, G17/A) + учительские `p_L` для 24 retention-запросов; пишет два кэша
            в /tmp (с sha256) и артефакт `results/E16s/p1_teacher_r2.json`;
  replay  — студент (fp32): сетка `BOTH/R/E` × 6 доз × 8 документов (поле + точка + exlast +
            p_L-взвешенное, KL, cos_e2e, phi_mid/phi_last, channel_mag) + нули N0–N5
            (N1: 3 сида гаусса со строчной дозой; N2: gauge u·vᵀ в fp64, только R/s=1;
            N5: равные веса 6 full-attention слоёв) + retention по 24 запросам +
            арифметическое тождество §4.1 по документу + гейты G1/G2b/G5/G6/G6b/G7/G8/G9/
            G14/G15b/G17/B/G18; артефакт `results/E16s/replay_r2.json`;
  p1b     — disk-only на числах P1: G10 (монотонность по дозе, допуск с mde_field),
            G12 (разрешение: все mde + капы + b_eq/b_u/Δφ_min), G13 (поведенческий прибор),
            G19/G20 (phi-санити и выбор слоя); артефакт `results/E16s/p1b_r2.json`.

Поле читается пином ПО ЯВНОМУ ПУТИ (pool_fp `b786760ba3d93547`, sha256 §0): через калибровочный
потоковый reader слаг строится из строки model_name и файла на диске нет (приборный факт ТЗ §0).
Гейт G6b: в этом файле нет вызова того reader'а (самопроверка строки при старте, строка
собирается в рантайме, чтобы проверка не находила сама себя).

Запуск (каждая стадия — свой прогон):
  ./run_one.sh e16s_p1_teacher ".venv/bin/python -u experiments/e16/e16s_replay.py teacher"
  ./run_one.sh e16s_p1_replay  ".venv/bin/python -u experiments/e16/e16s_replay.py replay"
  ./run_one.sh e16s_p1b        ".venv/bin/python -u experiments/e16/e16s_replay.py p1b"
"""
from __future__ import annotations

import atexit
import ctypes
import gc
import hashlib
import inspect
import json
import math
import os
import resource
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/_audit_checks"))
# phi_lib при импорте делает os.makedirs(OUT) — env обязан быть задан ДО импорта
# (та же механика, что в e16s_phi_feasibility.py; дефолт /kaggle/working сюда не ходит)
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/e16s_phi")

from tools.artifact_io import dump_json_atomic  # noqa: E402
from prism.model.jacobian import softmax_jacobian  # noqa: E402  (одна формула на репозиторий)
import e16s_p0_student as P0S   # noqa: E402  (fused_j_s, sha256_bytes/file, rss_gb)
import e16s_p0_teacher as P0T   # noqa: E402  (fused_u, build_M, literal_chunked, NumelGuard, read_safetensor)
import e16s_p0_bridge as P0B    # noqa: E402  (BridgeArms, rss_now_gb)
import e16s_p0_uniform as P0U   # noqa: E402  (_uniform_attention, STATE)
import phi_lib                  # noqa: E402  (phi_of_hidden)
import e16s_phi_feasibility as PHI_FEAS  # noqa: E402  (bag_hidden)
from prism.model.calibration import pool_fingerprint  # noqa: E402
from prism.core.nulls_and_stats import paired_bootstrap  # noqa: E402

MODEL_S = Path("/data/Qwen/Qwen3.5-0.8B")
MODEL_L = Path("/data/Qwen/Qwen3.5-4B")
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"
SNAPS_PT = ROOT / "results/exp16_deltas/exp16_dW_snapshots.pt"

V, D_S, D_L, K = 248320, 1024, 2560, 256
DOSES = (0.0, 0.10, 0.25, 0.50, 0.75, 1.00)
N_S, N_L, MID, ROWMIN = 24, 32, 12, 2
B_BOOT, SEED_BOOT = 2000, 0     # §7.0: B и seed фиксируются в протоколе P1b

EXP = {
    "pin_field": ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json",
    "pin_field_sha": "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4",
    "pin_field_fp": "b786760ba3d93547",
    "pin_ret": ROOT / "data/calib_pins/e16s_retention_q24.json",
    "pin_ret_sha": "505b741598b0ae42f772f1a47a3c2e2cc534d84cd82d34ab690da6c1919168fd",
    "pin_ret_fp": "06522118bae694d5",
    "T_d": [64, 64, 42, 64, 64, 64, 50, 64],
    "d_star": 161.85190737449375, "d_star_tol": 1e-6,        # §0.1
    "d_K_fact": 13.955305058783392, "d_K_tol": 1e-6,          # §5 N2 (перемер r4c, fp64)
    "anchor_base": 0.5999650210142136, "anchor_final": 0.9139889180660248,
    "anchor_tol": 1e-3,
    "g16b_delta_gb": 1.1, "g17_a_gb": 14.0, "g17_b_gb": 8.0,
    "chunk_v": 8192, "chunk_rows": 32768,
    "g13_band": (0.25, 0.90), "g14_band": (0.60, 0.95),
    "n1_seeds": (42, 43, 44), "n2_seed": 42,
    "phi_kmax": 10, "phi_skip": 0, "ret_frac": 0.9,
    "tol_fused_rel": 1e-6, "tol_g4b_rel": 1e-6,
    "tol_rms_rel": 1e-3, "tol_weight_spread": 1e-7,
    "tol_identity_fp64": 1e-9, "tol_identity_fp32": 1e-6,
}

TARGETS_CACHE = Path(os.environ.get("E16S_P1_TARGETS_CACHE", "/tmp/e16s_p1_teacher_targets.pt"))
RET24_CACHE = Path(os.environ.get("E16S_P1_RET24_CACHE", "/tmp/e16s_p1_ret24_teacher.pt"))
ART_TEACHER = Path(os.environ.get("E16S_P1_TEACHER_OUT", str(ROOT / "results/E16s/p1_teacher_r2.json")))
ART_REPLAY = Path(os.environ.get("E16S_P1_REPLAY_OUT", str(ROOT / "results/E16s/replay_r2.json")))
ART_P1B = Path(os.environ.get("E16S_P1B_OUT", str(ROOT / "results/E16s/p1b_r2.json")))


# ------------------------------------------------------------------- утилиты
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rss_now_gb() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        pages = int(f.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def d_star_of(dW: torch.Tensor) -> float:
    """§0.1 (исполняемый метод): fp64-норма ‖ΔW‖_F = sqrt(math.fsum(сумм квадратов по строкам))
    после .double(). Вход — fp16-тензор .pt (upcast точен)."""
    x = dW.double()
    row_sq = (x * x).sum(dim=1)
    return math.sqrt(math.fsum(row_sq.tolist()))


def row_fro64(dW: torch.Tensor, idx: torch.Tensor) -> float:
    """Строчная fp64-норма по строкам idx (тот же метод, что §0.1, на подмножестве строк)."""
    x = dW[idx].double()
    return math.sqrt(math.fsum((x * x).sum(dim=1).tolist()))


def retention_values(p_L_full: torch.Tensor, p_model_full: torch.Tensor, frac: float) -> dict:
    """Точная копия `retention_values` из `e16s_p0_retention.py` (P0 заморожен; его импорт
    sys.exit'ит без аргумента teacher|student — дублирование 15 строк осознанно, провенанс здесь).
    T_q — минимальный префикс по убыванию p_L (ничьи — по возрастанию token_id), масса ≥ frac."""
    assert p_L_full.numel() == V and p_model_full.numel() == V
    p = p_L_full.double()
    order = torch.argsort(p, descending=True, stable=True)
    cum = torch.cumsum(p[order], 0)
    hit = (cum >= frac).nonzero()
    if hit.numel() == 0:
        raise AssertionError(f"масса p_L не достигла {frac}: сумма={float(cum[-1]):.9f}")
    k = int(hit[0]) + 1
    T_q = order[:k]
    mass = float(p_model_full.double()[T_q].sum())
    return {"k": k, "retention": mass, "teacher_mass": float(cum[k - 1]),
            "T_q_head": [int(x) for x in T_q[:5]]}


def load_field_checked(tok) -> tuple[list, dict]:
    """Гейт G6b/G5: поле — пин по явному пути, sha256 + pool_fp сверены, T_d совпали."""
    pin = json.loads(EXP["pin_field"].read_text(encoding="utf-8"))
    sha = sha256_file(EXP["pin_field"])
    fp = pool_fingerprint(list(pin["texts"]))
    assert sha == EXP["pin_field_sha"], f"пин поля: sha256={sha} != {EXP['pin_field_sha']}"
    assert fp == EXP["pin_field_fp"], f"пин поля: pool_fp={fp} != {EXP['pin_field_fp']}"
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=64).input_ids for t in pin["texts"]]
    lens = [int(d.shape[1]) for d in docs]
    assert lens == EXP["T_d"], f"T_d={lens} != {EXP['T_d']}"
    return docs, {"path": str(EXP["pin_field"]), "sha256": sha, "pool_fp": fp}


def load_ret_pin() -> tuple[dict, dict]:
    """G1b_ret_set: пин retention по явному пути, sha256 + fp + 24 запроса."""
    raw = EXP["pin_ret"].read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    pin = json.loads(raw)
    assert sha == EXP["pin_ret_sha"], f"пин retention: sha256={sha} != {EXP['pin_ret_sha']}"
    assert pin["fp"] == EXP["pin_ret_fp"], f"пин retention: fp={pin['fp']}"
    assert pin["n"] == 24 == len(pin["texts"]) == len(pin["token_lengths"])
    assert pin["measured_at"] == "last prompt token"
    return pin, {"path": str(EXP["pin_ret"]), "sha256": sha, "fp": pin["fp"],
                 "n": pin["n"], "declared_lengths": pin["token_lengths"]}


def load_token_set() -> tuple[list, torch.Tensor]:
    token_set = [int(x) for x in torch.load(SNAPS_PT, map_location="cpu", weights_only=False)["token_set"]]
    assert len(token_set) == K and token_set == sorted(token_set) and max(token_set) < V
    return token_set, torch.as_tensor(token_set)


def phi_pair(hs: torch.Tensor) -> tuple[dict, dict]:
    """phi_mid по hs[12] (первичный слой, ТЗ §4 п.11), phi_last по hs[24]; kmax=10, skip=0."""
    mid = phi_lib.phi_of_hidden(hs[12][0], kmax=EXP["phi_kmax"], skip=EXP["phi_skip"])
    last = phi_lib.phi_of_hidden(hs[24][0], kmax=EXP["phi_kmax"], skip=EXP["phi_skip"])
    return ({"phi": mid["phi"], "rho1": mid["rho1"], "n": mid["n"]},
            {"phi": last["phi"], "rho1": last["rho1"], "n": last["n"]})


def kl_field_point(logits_ed: torch.Tensor, p_base: torch.Tensor) -> tuple[float, float]:
    """KL(p_ed ‖ p_base) по позициям [ROWMIN, T), fp64; p_base — кэш s=0 того же плеча.
    [1,T,V] → [0, ROWMIN:] = [T-2, V]; KL по позициям (sum по vocab), затем средняя;
    point — KL последней позиции. p_base клампится в 1e-30 (влияние только при точном нуле);
    терм p_ed=0 = 0."""
    pe = torch.softmax(logits_ed, dim=-1).double()[0, ROWMIN:]
    pb = p_base.double()[0, ROWMIN:]
    m = pe > 0
    logpe = pe.log().masked_fill(~m, 0.0)
    logpb = pb.clamp_min(1e-30).log()
    kl = (pe * (logpe - logpb)).sum(dim=1)
    return float(kl.mean()), float(kl[-1])


def cos_e2e_field(logits_ed: torch.Tensor, logits_base: torch.Tensor) -> float:
    """(1 − cos(logits_ed, logits_base)) по всем позициям [ROWMIN, T), полный вокабуляр, fp64."""
    a = logits_ed[0, ROWMIN:].double()
    b = logits_base[0, ROWMIN:].double()
    cos = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
    return float((1.0 - cos).mean())


def per_pos_bridge(h24: torch.Tensor, W_K_now: torch.Tensor, g_S: torch.Tensor, eps_S: float,
                   drec: dict, T: int, keep: bool, guard=None) -> dict:
    """Позиционный мост (ТЗ §4): по каждой позиции tt∈[ROWMIN,T) — fused J_S, softmax_jacobian,
    cos по 256 строкам против J_tgt; возвращает point/exlast/field + (keep) per-position значения.
    h24 = hs[n_layers] (После финальной нормы; двойная нормировка воспроизведена, якоря G9/G1).
    guard — NumelGuard G16: внутри цикла не появляется тензор > [K,V]."""
    vals, wvals, per = [], [], []
    for tt in range(ROWMIN, T):
        J_S = P0S.fused_j_s(h24[0, tt], W_K_now, g_S, eps_S)["J_S"]
        if guard is not None:
            J_S = guard(J_S, "J_S")
        Jp = softmax_jacobian(J_S, drec["p_L"][tt])
        if guard is not None:
            Jp = guard(Jp, "Jp")
        cos = torch.nn.functional.cosine_similarity(Jp, drec["J_tgt_p"][tt], dim=1)
        v = float(cos.mean())
        vals.append(v)
        p = drec["p_L"][tt].double()
        w = p / p.sum()
        wvals.append(float((w * cos.double()).sum()))
        if keep:
            per.append(v)
        del J_S, Jp, cos
    return {"point": vals[-1], "exlast": math.fsum(vals[:-1]) / (len(vals) - 1),
            "field": math.fsum(vals) / len(vals),
            "field_w": math.fsum(wvals) / len(wvals),
            "per_pos": per if keep else None,
            "n_pos": len(vals)}


class Trackio:
    """trackio (правило 7.2): run name e16s_<phase>_run<K>, stage-точки, crash-финиш в finally.
    log_path — лог run_one.sh (имя БЕЗ суффикса run1: ./run_one.sh e16s_p1_teacher → /tmp/e16s_p1_teacher_r2.log)."""

    def __init__(self, run_name: str, cfg: dict, log_path: str):
        import trackio
        os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
        self.run_name = run_name
        self.tr = trackio.init(project="prism", name=run_name, group="E16s", config=cfg)
        self.t0 = time.time()
        self.log_path = log_path
        self.done = False
        self.stages: list[dict] = []
        atexit.register(self._on_exit)

    def t(self) -> float:
        return time.time() - self.t0

    def stage(self, name: str) -> None:
        self.tr.log({"stage": name, "stage_s": round(self.t(), 1)}, step=round(self.t(), 1))
        self.stages.append({"stage": name, "stage_s": round(self.t(), 1)})

    def finish(self, extra: dict | None = None) -> None:
        if self.done:
            return
        d = {"finished_at": datetime.now().isoformat(), "status": "ok"}
        if Path(self.log_path).exists():
            d["log_md5"] = md5_file(Path(self.log_path))
        if extra:
            d.update(extra)
        self.tr.log(d, step=round(self.t(), 1))
        self.tr.finish()
        self.done = True

    def _on_exit(self) -> None:
        if not self.done:
            try:
                self.tr.log({"finished_at": datetime.now().isoformat(), "status": "crash",
                             "error": "unhandled exception / abort (fin-точка не записана)"},
                            step=round(self.t(), 1))
                self.tr.finish()
                self.done = True
            except Exception:
                pass


# ------------------------------------------------------------------- стадия: teacher
def cmd_teacher() -> int:
    """P1-teacher (отрезок A): 4B bf16, 8 форвардов поля + M + 460 позиций + 24 retention-запроса.
    Пишет TARGETS_CACHE + RET24_CACHE (с sha256) и артефакт ART_TEACHER."""
    t_all = time.time()
    bad: list[str] = []
    tr = Trackio("e16s_p1_teacher_run2", {
        "started_at": datetime.now().isoformat(), "revision": "run2",
        "script_sha": sha256_file(Path(__file__).resolve()),
        "seed": 42, "device": "cpu", "model": "Qwen3.5-4B (bf16, teacher) / Qwen3.5-0.8B (field pin)",
        "log": "/tmp/e16s_p1_teacher_r2.log",
        "note": "md5 лога — в финишной точке (лог пишется в процессе)"},
        log_path="/tmp/e16s_p1_teacher_r2.log")
    res: dict = {"phase": "P1-teacher", "revision": "run2", "machine": "e16s", "machine_subrevision": "r22",
                 "tz": "docs/dynamic/TZ_E16s.md @ r21", "started_at": datetime.now().isoformat(),
                 "python": sys.version.split()[0], "torch": torch.__version__,
                 "threads": torch.get_num_threads(),
                 "loadavg_at_start": Path("/proc/loadavg").read_text().split()[:3]}

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prism.model.jacobian import compute_hidden_jacobian

    tr.stage("load")
    tokS = AutoTokenizer.from_pretrained(str(MODEL_S))
    docs, field_prov = load_field_checked(tokS)
    res["field_pin"] = field_prov
    pin_ret, ret_prov = load_ret_pin()
    res["retention_pin"] = ret_prov
    token_set, ts_idx = load_token_set()
    res["token_set"] = {"n": len(token_set), "source": str(SNAPS_PT)}
    print(f"[teacher] поле: 8 док, T_d={[int(d.shape[1]) for d in docs]}, pool_fp={field_prov['pool_fp']}", flush=True)

    tr.stage("E_S_G")
    t = time.time()
    E_S = P0T.read_safetensor(MODEL_S, "model.embed_tokens.weight").float().contiguous()
    assert list(E_S.shape) == [V, D_S]
    G32 = torch.zeros(D_S, D_S)
    for lo in range(0, V, EXP["chunk_v"]):
        hi = min(lo + EXP["chunk_v"], V)
        c = E_S[lo:hi].T @ E_S[lo:hi]
        G32 += c
        del c
    G_inv = torch.linalg.pinv(G32.double()).float()
    res["E_S"] = {"shape": list(E_S.shape), "dtype": str(E_S.dtype), "sha": P0S.sha256_bytes(E_S),
                  "G_S_cond_est": float(torch.linalg.cond(G32.double())), "s": round(time.time() - t, 1)}
    res["stage_rss"] = {"E_S_G": round(rss_now_gb(), 2)}
    print(f"[teacher] E_S/G_S_inv: {res['E_S']['s']}s, cond≈{res['E_S']['G_S_cond_est']:.3g}", flush=True)

    tr.stage("teacher_load")
    t = time.time()
    mL = AutoModelForCausalLM.from_pretrained(str(MODEL_L), dtype=torch.bfloat16).eval()
    n_layers_L = int(mL.config.num_hidden_layers)
    hidden_L = int(mL.config.hidden_size)
    if n_layers_L != N_L or hidden_L != D_L:
        bad.append(f"учитель: n_layers={n_layers_L} hidden={hidden_L} (ожидалось {N_L}/{D_L})")
    E_L = mL.get_input_embeddings().weight.detach()
    W_L = mL.lm_head.weight.detach()
    tie_L = W_L.data_ptr() == E_L.data_ptr()
    if list(E_L.shape) != [V, D_L] or not tie_L:
        bad.append(f"учитель: E_L {list(E_L.shape)} tie={tie_L}")
    res["teacher_object"] = {"n_layers": n_layers_L, "hidden": hidden_L, "tie_word_embeddings": tie_L,
                             "E_L_dtype": str(E_L.dtype), "load_s": round(time.time() - t, 1),
                             "rss_after_load_gb": round(rss_now_gb(), 2)}

    norm_L = mL.model.norm
    g_L = (1.0 + norm_L.weight.detach().float()).contiguous()
    eps_L = float(getattr(norm_L, "eps", 1e-6))
    W_LK = W_L[ts_idx].float().contiguous()

    tr.stage("M_build")
    M64, M_info = P0T.build_M(E_L, E_S, G_inv, EXP["chunk_v"])
    M32 = M64.float().contiguous()
    M_ptr0, M_shape0 = M32.data_ptr(), tuple(M32.shape)
    M_info["sha_fp32"] = P0S.sha256_bytes(M32)
    M_info["fro_rel_vs_fp64"] = float((M32.double() - M64).norm() / M64.norm())
    res["M"] = M_info
    res["stage_rss"]["M"] = round(rss_now_gb(), 2)
    print(f"[teacher] M: {M_info['s']}s, sha={M_info['sha_fp32'][:12]}…", flush=True)

    tr.stage("teacher_field")
    guard = P0T.NumelGuard(K * V - 1)
    J_tgt_p: dict[tuple[int, int], torch.Tensor] = {}
    p_L: dict[tuple[int, int], torch.Tensor] = {}
    rss_loop0 = None
    fuse_rec: dict[str, dict] = {}
    for i in range(8):
        t_doc = time.time()
        ids = docs[i]
        mask = torch.ones(1, int(ids.shape[1]), dtype=torch.long)
        with torch.no_grad():
            out = mL(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        if rss_loop0 is None:
            rss_loop0 = rss_now_gb()      # точка отсчёта Г16b — ПОСЛЕ первого форварда (мmap-прогрев)
        h_pn = out.hidden_states[N_L]      # hs[n_layers] — после финальной нормы (конвенция §3.3)
        logits = out.logits
        guard(logits, "logits")
        T = int(ids.shape[1])
        for tt in range(ROWMIN, T):
            p = torch.softmax(logits[0, tt, ts_idx].float(), dim=-1)
            h_bf = h_pn[0, tt].to(torch.bfloat16).float().contiguous()
            J_U = guard(P0T.fused_u(h_bf, W_LK, g_L, eps_L), "J_U")
            J_t = guard(J_U @ M32, "J_tgt")
            J_p = guard(softmax_jacobian(J_t, p), "J_tgt_p")
            J_tgt_p[(i, tt)] = J_p.clone()
            p_L[(i, tt)] = p.clone()
        del out, h_pn, logits
        fuse_rec[str(i)] = {"T": T, "forward_s": round(time.time() - t_doc, 1),
                            "rss_gb": round(rss_now_gb(), 2)}
        res["teacher_docs"] = fuse_rec
        print(f"[teacher] doc {i}: T={T} {fuse_rec[str(i)]['forward_s']}s", flush=True)
    res["G16_no_dense"] = {"guard_limit_numel": guard.limit, "guard_calls": guard.n_calls,
                           "max_intermediate_numel": guard.max_numel,
                           "M_computed_once": int(M32.data_ptr()) == M_ptr0 and tuple(M32.shape) == M_shape0,
                           "M_shape": list(M_shape0), "n_positions": len(J_tgt_p)}
    if not res["G16_no_dense"]["M_computed_once"]:
        bad.append("G16: M пересчитан внутри цикла (data_ptr/shape изменились)")
    n_pos_want = sum(t - ROWMIN for t in EXP["T_d"])
    if len(J_tgt_p) != n_pos_want:
        bad.append(f"G16/G5: J_tgt посчитан для {len(J_tgt_p)} позиц. != {n_pos_want}")

    cache = TARGETS_CACHE
    torch.save({"meta": {"l_L": N_L - 1, "l_S": N_S - 1, "K": len(token_set), "rowmin": ROWMIN,
                         "anchor_base": EXP["anchor_base"], "anchor_final": EXP["anchor_final"],
                         "h_convention": "h_pn = hidden_states[n_layers_L] (после нормы), норма дважды",
                         "source": "e16s_replay.py teacher run1"},
                "token_set": token_set,
                "docs": {i: {"ids": docs[i], "T": int(docs[i].shape[1]),
                             "p_L": {t: v for (ii, t), v in p_L.items() if ii == i},
                             "J_tgt_p": {t: v for (ii, t), v in J_tgt_p.items() if ii == i}}
                         for i in range(8)}}, cache)
    res["targets_cache"] = {"path": str(cache), "size_mb": round(cache.stat().st_size / 1024 ** 2, 1),
                            "sha256": sha256_file(cache), "n_positions": len(J_tgt_p)}
    print(f"[teacher] кэш целей: {res['targets_cache']['size_mb']} MB, sha={res['targets_cache']['sha256'][:12]}…", flush=True)

    tr.stage("ret24")
    t = time.time()
    tokL = AutoTokenizer.from_pretrained(str(MODEL_L))
    ids_q = [tokL(t, return_tensors="pt").input_ids for t in pin_ret["texts"]]
    lens_q = [int(x.shape[1]) for x in ids_q]
    res["ret24_token_lengths_measured"] = lens_q
    if lens_q != pin_ret["token_lengths"]:
        bad.append(f"длины токенизации retention {lens_q} != объявленных {pin_ret['token_lengths']}")
    p_L_q: list[torch.Tensor] = []
    for qi, ids in enumerate(ids_q):
        tq = time.time()
        with torch.no_grad():
            logits_q = mL(input_ids=ids, attention_mask=torch.ones(1, int(ids.shape[1]), dtype=torch.long),
                          use_cache=False).logits[0, -1]
        p = torch.softmax(logits_q.float(), dim=-1)
        assert p.numel() == V and 0.999 < float(p.sum()) < 1.001
        p_L_q.append(p)
        del logits_q
        print(f"[teacher] ret q{qi}: T={int(ids.shape[1])} {round(time.time() - tq, 1)}s", flush=True)
    torch.save({"meta": {"pin_sha": ret_prov["sha256"], "fp": ret_prov["fp"],
                         "measured_at": "last prompt token",
                         "source": "e16s_replay.py teacher run1"},
                "texts": pin_ret["texts"], "token_lengths": lens_q,
                "p_L_full": torch.stack(p_L_q)}, RET24_CACHE)
    res["ret24_cache"] = {"path": str(RET24_CACHE), "size_mb": round(RET24_CACHE.stat().st_size / 1024 ** 2, 1),
                          "sha256": sha256_file(RET24_CACHE), "s": round(time.time() - t, 1)}

    tr.stage("g4_g4b")
    ids0, T0 = docs[0], int(docs[0].shape[1])
    # hs для сверки G4 (документ 0) — переиспользуем трассу из цикла: пересчитаем одним форвардом
    with torch.no_grad():
        out0 = mL(input_ids=ids0, attention_mask=torch.ones(1, T0, dtype=torch.long),
                  output_hidden_states=True, use_cache=False)
    hs0 = out0.hidden_states[N_L].detach().clone()
    del out0
    g4: dict = {"positions": {}, "T": T0}
    for tt in (T0 - 1, 7, 20):
        h_bf = hs0[0, tt].to(torch.bfloat16).float().contiguous()
        J_fused = P0T.fused_u(h_bf, W_LK, g_L, eps_L)
        # J_ref проходит через norm-веса модели (requires_grad=True) — no_grad:
        # скаляр rel_fro без графа (иначе UserWarning при float())
        with torch.no_grad():
            J_norm_ref = compute_hidden_jacobian(mL, N_L - 1, ids0[:, : tt + 1],
                                                 torch.ones(1, tt + 1, dtype=torch.long),
                                                 h=hs0[:, tt:tt + 1, :])
            J_ref = (W_LK.double() @ J_norm_ref.double())
            rel_fro = float((J_fused.double() - J_ref).norm() / J_ref.norm())
            jref_fro = float(J_ref.norm())
        rec = {"rel_fro": rel_fro, "J_ref_fro": jref_fro, "h_norm": float(h_bf.norm())}
        if rec["rel_fro"] > EXP["tol_fused_rel"]:
            bad.append(f"G4_teacher: t={tt} rel_fro={rec['rel_fro']:.3g} > 1e-6")
        g4["positions"][str(tt)] = rec
        del J_norm_ref, J_ref
    res["G4_teacher_fused"] = g4

    G_inv64 = G_inv.double()
    g4b: dict = {"chunk_v": EXP["chunk_v"], "V": V, "positions": {}}
    for tt in (T0 - 1, 7):
        h_bf = hs0[0, tt].to(torch.bfloat16).float().contiguous()
        J_U64 = P0T.fused_u(h_bf.double(), W_LK.double(), g_L.double(), eps_L)
        lit, peak = P0T.literal_chunked(J_U64, E_L, E_S, G_inv64, EXP["chunk_v"])
        exe = J_U64 @ M64
        rel64 = float((exe - lit).norm() / lit.norm())
        rec = {"rel_fro_fp64_exec_vs_literal": rel64, "literal_fro": float(lit.norm()),
               "peak_chunk_numel": int(peak)}
        if rel64 > EXP["tol_g4b_rel"]:
            bad.append(f"G4b: t={tt} fp64 rel={rel64:.3g} > 1e-6")
        g4b["positions"][str(tt)] = rec
        del lit, exe, J_U64
    res["G4b_teacher_transport"] = g4b
    res["G4b_note"] = "эталон — V-чанковый fp64 (ч. 8192), [256,V] не материализуется (G16)"

    tr.stage("g16b")
    peak_before_free = rss_now_gb()
    del J_tgt_p, p_L, p_L_q, hs0, E_S, M64, M32, G32, G_inv, G_inv64
    gc.collect()
    malloc_trim()
    rss_loop1 = rss_now_gb()
    res["G16b_peak_loop"] = {"rss_before_gb": round(rss_loop0, 2), "rss_after_gb": round(rss_loop1, 2),
                             "delta_gb": round(rss_loop1 - rss_loop0, 2), "threshold_gb": EXP["g16b_delta_gb"],
                             "n_positions": res["targets_cache"]["n_positions"],
                             "peak_before_free_gb": round(peak_before_free, 2),
                             "freeing": "цели + E_S/M/G + gc.collect() + malloc_trim(0)",
                             "note": "обе точки — после первого форварда (веса резидентны)"}
    if res["G16b_peak_loop"]["delta_gb"] > EXP["g16b_delta_gb"]:
        bad.append(f"G16b: дельта RSS {res['G16b_peak_loop']['delta_gb']} ГБ > {EXP['g16b_delta_gb']}")
    teacher_peak = max(max(r["rss_gb"] for r in fuse_rec.values()),
                       max(v for v in res["stage_rss"].values()),
                       res["teacher_object"]["rss_after_load_gb"])
    res["G17_memory_A"] = {"teacher_peak_gb": round(teacher_peak, 2), "gate_A_gb": EXP["g17_a_gb"],
                           "ru_maxrss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2),
                           "measure": "/proc/self/statm на границах этапов (не ru_maxrss: high-water mark процесса)"}
    if teacher_peak > EXP["g17_a_gb"]:
        bad.append(f"G17/A: пик {teacher_peak:.2f} ГБ > {EXP['g17_a_gb']}")

    res["finished_at"] = datetime.now().isoformat()
    res["elapsed_s"] = round(time.time() - t_all, 1)
    res["trackio"] = {"run_name": tr.run_name, "stages": tr.stages,
                      "log_md5_at_artifact": md5_file(Path(tr.log_path)) if Path(tr.log_path).exists() else None}
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, ART_TEACHER)
    tr.finish({"gate": res["gate"]["status"], "bad_n": len(bad)})
    print(f"P1_TEACHER: {res['gate']['status']} {bad}")
    print(f"  G4 rel={ {k: round(v['rel_fro'], 9) for k, v in g4['positions'].items()} }")
    print(f"  G4b rel64={ {k: v['rel_fro_fp64_exec_vs_literal'] for k, v in g4b['positions'].items()} }")
    print(f"  G16 max_numel={guard.max_numel} (limit {guard.limit}), G16b Δrss={res['G16b_peak_loop']['delta_gb']}")
    print(f"  G17/A teacher_peak={res['G17_memory_A']['teacher_peak_gb']} GB (гейт {EXP['g17_a_gb']})")
    print(f"  goals: {res['targets_cache']}; ret24: {res['ret24_cache']}")
    print(f"elapsed={res['elapsed_s']} s, artifact={ART_TEACHER}")
    print("E16S_P1_TEACHER_R2_DONE")
    return 0 if not bad else 1


# ------------------------------------------------------------------- стадия: replay
class SparseArms(P0B.BridgeArms):
    """BridgeArms + спарсенное применение правки с поддержкой на 256 строках token_set (N1/N2):
    строки вне K остаются базой."""

    def set_sparse(self, arm: str, s: float, dW_K: torch.Tensor) -> None:
        """Спарсенное применение: строки вне K — база, на K — base + s·dW_K (256 строк).
        ВАЖНО: `t[idx].add_()` — NO-OP (аванс-индексация возвращает копию); правка — через
        index_add_ (in-place на самом тензоре, без материализации [V,D])."""
        assert self.untied and arm in ("BOTH", "R", "E")
        c_lm = s if arm in ("BOTH", "R") else 0.0
        c_emb = s if arm in ("BOTH", "E") else 0.0
        d = dW_K.float()
        with torch.no_grad():
            for lo in range(0, V, EXP["chunk_rows"]):
                hi = min(lo + EXP["chunk_rows"], V)
                seg = self.base[lo:hi].float()
                self.lm.weight[lo:hi].copy_(seg)
                self.emb.weight[lo:hi].copy_(seg)
            if c_lm:
                self.lm.weight.index_add_(0, self._ts, d, alpha=c_lm)
            if c_emb:
                self.emb.weight.index_add_(0, self._ts, d, alpha=c_emb)
        self.arm, self.s = arm, s


def cmd_replay() -> int:
    """P1-replay (отрезок B): студент fp32, сетка + нули + retention + phi + гейты.
    Читает кэши целей/retention от стадии teacher (sha256 сверяется с артефактом, fail-closed)."""
    t_all = time.time()
    bad: list[str] = []
    tr = Trackio("e16s_p1_replay_run2", {
        "started_at": datetime.now().isoformat(), "revision": "run2",
        "script_sha": sha256_file(Path(__file__).resolve()),
        "seed": 42, "device": "cpu", "model": "Qwen3.5-0.8B (fp32, un-tied)",
        "log": "/tmp/e16s_p1_replay_r2.log",
        "note": "md5 лога — в финишной точке (лог пишется в процессе)"},
        log_path="/tmp/e16s_p1_replay_r2.log")
    res: dict = {"phase": "P1-replay", "revision": "run2", "machine": "e16s", "machine_subrevision": "r22",
                 "tz": "docs/dynamic/TZ_E16s.md @ r21", "started_at": datetime.now().isoformat(),
                 "python": sys.version.split()[0], "torch": torch.__version__,
                 "threads": torch.get_num_threads(),
                 "loadavg_at_start": Path("/proc/loadavg").read_text().split()[:3],
                 "not_an_experiment_run": False}

    # G6b: в этом файле нет вызова калибровочного потокового reader'а (самопроверка;
    # строка собирается в рантайме — иначе проверка находила бы сама себя)
    _forbidden = "load_calibration" + "_data"
    src = Path(__file__).read_text(encoding="utf-8")
    res["G6b_pin"] = {"no_calib_stream_reader_in_source": _forbidden not in src}
    if not res["G6b_pin"]["no_calib_stream_reader_in_source"]:
        bad.append("G6b: в коде e16s_replay.py найдена строка, которой быть не должно")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    tr.stage("load")
    tok = AutoTokenizer.from_pretrained(str(MODEL_S))
    docs, field_prov = load_field_checked(tok)
    res["field_pin"] = field_prov
    pin_ret, ret_prov = load_ret_pin()
    res["retention_pin"] = ret_prov
    token_set, ts_idx = load_token_set()
    res["token_set"] = {"n": len(token_set), "source": str(SNAPS_PT)}

    # кэши учителя — провенанс (fail-closed)
    tch_art = json.loads(ART_TEACHER.read_text(encoding="utf-8")) if ART_TEACHER.exists() else None
    cache = torch.load(TARGETS_CACHE, map_location="cpu", weights_only=False)
    ret_cache = torch.load(RET24_CACHE, map_location="cpu", weights_only=False)
    res["targets_cache"] = {"path": str(TARGETS_CACHE), "sha256": sha256_file(TARGETS_CACHE),
                            "meta": cache["meta"], "n_positions": sum(len(d["p_L"]) for d in cache["docs"].values())}
    res["ret24_cache"] = {"path": str(RET24_CACHE), "sha256": sha256_file(RET24_CACHE)}
    if tch_art is None:
        bad.append("артефакт teacher не найден — провенанс кэшей целей не проверить (fail-closed)")
    else:
        if res["targets_cache"]["sha256"] != tch_art["targets_cache"]["sha256"]:
            bad.append("кэш целей: sha256 != артефакта teacher")
        if res["ret24_cache"]["sha256"] != tch_art["ret24_cache"]["sha256"]:
            bad.append("кэш retention: sha256 != артефакта teacher")
    if cache["meta"]["l_L"] != N_L - 1 or cache["meta"]["l_S"] != N_S - 1:
        bad.append(f"кэш целей не от пары 31_23: {cache['meta']}")
    if [int(x) for x in cache["token_set"]] != token_set:
        bad.append("token_set в кэше целей != пин exp16_dW_snapshots.pt")
    if list(ret_cache["meta"]["pin_sha"]) and ret_cache["meta"]["pin_sha"] != ret_prov["sha256"]:
        bad.append("кэш retention не от того же пина")
    if list(ret_cache["p_L_full"].shape) != [24, V]:
        bad.append(f"p_L в кэше retention {list(ret_cache['p_L_full'].shape)} != [24,{V}]")
    for di, drec in cache["docs"].items():
        if not torch.equal(drec["ids"], docs[int(di)]):
            bad.append(f"ids документа {di} в кэше целей != токенизация пина")

    dW = torch.load(FINAL_PT, map_location="cpu", weights_only=False)["delta_W"]
    assert list(dW.shape) == [V, D_S]
    res["objects"] = {"delta_W_path": str(FINAL_PT), "delta_W_sha256": sha256_file(FINAL_PT),
                      "delta_W_shape": list(dW.shape),
                      "delta_W_dtype": str(dW.dtype),
                      "delta_W_gb": round(dW.numel() * dW.element_size() / 1024 ** 3, 3),
                      "token_set_sha256": sha256_file(SNAPS_PT)}

    # доза d* (G1, часть 1) и строчная доза d_K (N1/N2)
    d_star = d_star_of(dW)
    d_K = row_fro64(dW, ts_idx)
    res["d_star"] = {"value": d_star,
                     "method": "sqrt(math.fsum(sum-of-squares per row)) после .double(), вход fp16",
                     "dtype_in": str(dW.dtype), "threads": torch.get_num_threads(),
                     "published": EXP["d_star"], "abs_diff": abs(d_star - EXP["d_star"]),
                     "tol": EXP["d_star_tol"]}
    if abs(d_star - EXP["d_star"]) > EXP["d_star_tol"]:
        bad.append(f"G1: d*={d_star} != {EXP['d_star']} (Δ={abs(d_star - EXP['d_star']):.3e})")
    res["d_K"] = {"value": d_K, "method": "row_fro64(dW, token_set) — тот же метод §0.1 на 256 строках",
                  "published_fact": EXP["d_K_fact"], "abs_diff": abs(d_K - EXP["d_K_fact"]),
                  "note": "доза N1/N2 берётся ИЗ ПРОГОНА в fp64, не константой (р4: округление проваливает G15b)"}
    if abs(d_K - EXP["d_K_fact"]) > EXP["d_K_tol"]:
        bad.append(f"d_K: {d_K} != опубликованного факта {EXP['d_K_fact']} (Δ={abs(d_K - EXP['d_K_fact']):.3e})")

    tr.stage("student_load")
    t = time.time()
    mS = AutoModelForCausalLM.from_pretrained(str(MODEL_S), dtype=torch.float32).eval()
    n_layers = int(mS.config.num_hidden_layers)
    if n_layers != N_S:
        bad.append(f"n_layers={n_layers}")
    layer_types = list(mS.config.layer_types)
    full_layers = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    res["model_layers"] = {"n_layers": n_layers, "full_attention": full_layers,
                           "linear_attention_n": len(layer_types) - len(full_layers),
                           "default_attn_implementation": str(mS.config._attn_implementation)}
    norm = mS.model.norm
    g_S = (1.0 + norm.weight.detach().float()).contiguous()
    eps_S = float(getattr(norm, "eps", 1e-6))
    res["student_object"] = {"load_s": round(time.time() - t, 1), "rss_gb": round(rss_now_gb(), 2),
                             "norm_class": type(norm).__name__, "eps": eps_S}
    peaks: list[float] = [rss_now_gb()]

    arms = SparseArms(mS, dW)
    arms._ts = ts_idx
    ids0 = docs[0]
    mask0 = torch.ones(1, int(ids0.shape[1]), dtype=torch.long)

    tr.stage("g2_base")
    # G3 (часть «tied»): до un-tie lm_head и эмбеддинг — ОДИН тензор (Qwen3.5-0.8B: tie=True)
    tie_ptr_before = (mS.get_input_embeddings().weight.data_ptr() == mS.lm_head.weight.data_ptr())
    base = arms.fwd(ids0, mask0)      # база ДО un-tie (tie)
    logits0 = base["logits"].detach()      # для channel_mag: ‖Δlogits‖/‖logits‖
    res["base"] = {"logits_sha": P0S.sha256_bytes(base["logits"]),
                   "hidden_sha": P0S.sha256_bytes(base["hidden"][-1])}
    emb_sha_before = P0S.sha256_bytes(arms.emb.weight)
    g2 = arms.untie()
    g2["tie_ptr_before_untie"] = tie_ptr_before
    g2["embed_sha_before"] = emb_sha_before
    g2["embed_sha_after"] = P0S.sha256_bytes(arms.emb.weight)
    g2["embed_sha_unchanged"] = g2["embed_sha_before"] == g2["embed_sha_after"]
    g2["ptr_differs"] = (g2["lm_ptr_before"] != g2["lm_ptr_after"] and g2["lm_ptr_after"] != g2["embed_ptr"])
    # ‖Δe‖ = 0: emb не правится un-tie; база — bf16-копия (upcast точен, assert в конструкторе)
    g2["delta_embed_zero"] = all(
        torch.equal(arms.emb.weight[lo:hi], arms.base[lo:hi].float())
        for lo in range(0, V, EXP["chunk_rows"]) for hi in [min(lo + EXP["chunk_rows"], V)])
    res["G2_untie"] = g2
    if not (g2["embed_sha_unchanged"] and g2["ptr_differs"] and g2["delta_embed_zero"]
            and g2["value_preserved"] and tie_ptr_before):
        bad.append(f"G2_untie/G3_tied: {g2}")

    # G3 (применение правки): при BOTH s=1 — строки emb И lm = base + dW битово
    # (fp32-сложение тех же операндов, что и add_() внутри set()); support(dW) = все строки;
    # доля энергии строки token_set (факт §0: ~0.7434 %).
    arms.set("BOTH", 1.0)
    expected_ts = arms.base[ts_idx].float() + dW[ts_idx].float()    # [256,1024] fp32 (разовый)

    def _dW_energy(chunk: int = 16384) -> float:
        tot = 0.0
        for lo in range(0, V, chunk):
            hi = min(lo + chunk, V)
            d64 = dW[lo:hi].double()
            tot += math.fsum((d64 * d64).sum(dim=1).tolist())
            del d64
        return tot

    g3 = {
        "emb_ts_bitwise": bool(torch.equal(arms.emb.weight[ts_idx], expected_ts)),
        "lm_ts_bitwise": bool(torch.equal(arms.lm.weight[ts_idx], expected_ts)),
        "dW_nonzero_rows": int((dW.norm(dim=1) > 0).sum()), "V": V,
        "energy_share_token_set": math.fsum((dW[ts_idx].double() ** 2).sum(dim=1).tolist())
        / _dW_energy(),
        "energy_share_published_fact": 0.007434350377873548,
        "published_fact_source": "results/E16s/p0_student_probe_r1.json (P0, sha в артефакте)"}
    res["G3_edit_application"] = g3
    if not (g3["emb_ts_bitwise"] and g3["lm_ts_bitwise"]):
        bad.append("G3: строки emb/lm на token_set не равны base+dW битово")
    if g3["dW_nonzero_rows"] != V:
        bad.append(f"G3: support(dW) = {g3['dW_nonzero_rows']} != {V} строк")
    if abs(g3["energy_share_token_set"] - g3["energy_share_published_fact"]) > 1e-9:
        bad.append(f"G3: доля энергии {g3['energy_share_token_set']:.9f} != опубликованного факта "
                   f"{g3['energy_share_published_fact']:.9f}")
    arms.set("BOTH", 0.0)

    # G2b: при ΔW=0 каждая конфигурация заново битово равна базе
    g2b: dict = {}
    for arm in ("BOTH", "R", "E"):
        arms.set(arm, 0.0)
        out = arms.fwd(ids0, mask0)
        eq = bool(torch.equal(base["logits"], out["logits"])) and all(
            torch.equal(a, b) for a, b in zip(base["hidden"], out["hidden"]))
        g2b[arm] = {"bitwise_equal": eq,
                    "max_abs_dlogits": float((base["logits"].float() - out["logits"].float()).abs().max())}
        if not eq:
            bad.append(f"G2b/{arm}: не битово равно базе")
    res["G2b_fwd_identity"] = g2b
    del base, out

    # G5: поле
    positions = [(i, t) for i, d in enumerate(docs) for t in range(ROWMIN, int(d.shape[1]))]
    res["G5_field"] = {"n_docs": len(docs), "T_d": [int(d.shape[1]) for d in docs],
                       "positions": len(positions), "rowmin": ROWMIN, "subsampled": False,
                       "excluded_rows": [(i, t) for i, d in enumerate(docs) for t in range(ROWMIN)]}
    if len(positions) != 460:
        bad.append(f"G5: позиций {len(positions)} != 460")

    # G6: sha ids/маски по всем (arm, dose, doc) + N5 (заполняется по ходу)
    mask_prov: dict[str, str] = {}
    n5_mask_prov: dict[str, str] = {}
    grid_ids_by_doc: dict[int, set] = {}     # G6: инвариант — ids документа ОДИН для всех (arm, dose)
    grid_mask_by_T: dict[int, set] = {}      # G6: маска = ones(1,T): sha зависит только от длины T
    n5_mask_by_doc: dict[int, set] = {}      # G6/N5: 4D-маска зависит только от документа

    # phi-детерминизм (G19): форвард базы ДО сетки; сверка с сеткой s=0 в конце
    arms.set("BOTH", 0.0)
    out_pre = arms.fwd(ids0, mask0)
    phi_pre = phi_pair(out_pre["hidden"])
    del out_pre

    tr.stage("grid")
    drecs = {i: cache["docs"][i] for i in range(8)}
    grid: dict[str, dict] = {}     # grid[arm][str(s)] = per_doc
    field_guard = P0T.NumelGuard(K * V - 1)   # G16: в цикле по 460 позициям нет [K,V] (и крупнее)
    g2b_logits_sha: dict[str, str] = {}
    for arm in ("BOTH", "R", "E"):
        grid[arm] = {}
        for i, drec in drecs.items():
            ids, T = drec["ids"], int(drec["T"])
            mask = torch.ones(1, T, dtype=torch.long)
            ids_sha_i = P0S.sha256_bytes(ids)
            mask_prov[f"{arm}/s=0.0/{i}"] = ids_sha_i
            grid_ids_by_doc.setdefault(i, set()).add(ids_sha_i)
            grid_mask_by_T.setdefault(T, set()).add(P0S.sha256_bytes(mask))
            keep = arm in ("BOTH", "R")
            p_base = None
            logits_base = None
            row0 = {}
            for s in DOSES:
                mask_prov[f"{arm}/s={s}/{i}"] = ids_sha_i
                grid_ids_by_doc.setdefault(i, set()).add(ids_sha_i)
                grid_mask_by_T.setdefault(T, set()).add(P0S.sha256_bytes(mask))
                arms.set(arm, s)
                out = arms.fwd(ids, mask)
                if s == 0.0:
                    g2b_logits_sha[f"{arm}/{i}"] = P0S.sha256_bytes(out["logits"])
                h24 = out["hidden"][N_S]
                W_K_now = arms.lm.weight.detach()[ts_idx].float()
                pb = per_pos_bridge(h24, W_K_now, g_S, eps_S, drec, T, keep=keep and s in (0.0, 1.0),
                                    guard=field_guard)
                if s == 0.0:
                    p_base = torch.softmax(out["logits"], dim=-1).detach()
                    logits_base = out["logits"].detach()
                    pf = phi_pair(out["hidden"])
                    row0 = {"kl_field": 0.0, "kl_point": 0.0, "cos_e2e": 0.0, "phi_mid": pf[0], "phi_last": pf[1]}
                else:
                    kl_f, kl_p = kl_field_point(out["logits"], p_base)
                    c2e = cos_e2e_field(out["logits"], logits_base)
                    pf = phi_pair(out["hidden"])
                    row0 = {"kl_field": kl_f, "kl_point": kl_p, "cos_e2e": c2e,
                            "phi_mid": pf[0], "phi_last": pf[1]}
                rec = {"doc": i, "T": T, **pb, **{k: row0[k] for k in ("kl_field", "kl_point", "cos_e2e")},
                       "phi_mid": row0["phi_mid"], "phi_last": row0["phi_last"]}
                grid[arm].setdefault(str(s), []).append(rec)
                del out, h24, W_K_now
            del p_base, logits_base, drec
            peaks.append(rss_now_gb())
        print(f"[replay] сетка {arm} готова", flush=True)
    # G2b (по-документный logits-часть): на каждом документе s=0 битово равен по плечам
    g2b_doc: dict = {}
    for i in range(8):
        shas = {arm: g2b_logits_sha[f"{arm}/{i}"] for arm in ("BOTH", "R", "E")}
        eq = len(set(shas.values())) == 1
        g2b_doc[str(i)] = {"shas": shas, "bitwise_equal_across_arms": eq}
        if not eq:
            bad.append(f"G2b/doc{i}: logits s=0 различаются по плечам")
    res["G2b_fwd_identity"]["per_doc_logits_sha"] = g2b_doc
    if not all(v["bitwise_equal_across_arms"] for v in g2b_doc.values()):
        bad.append("G2b: есть документ, где s=0 не битово равен по плечам")
    cache.pop("docs", None)
    gc.collect()

    # агрегаты по (arm, s)
    def agg(key):
        out = {}
        for arm in ("BOTH", "R", "E"):
            for s in DOSES:
                rows = grid[arm][str(s)]
                out[f"{arm}/s={s}"] = {
                    "per_doc": [r[key] for r in rows],
                    "mean_over_docs": math.fsum(r[key] for r in rows) / len(rows)}
        return out

    res["bridge_point4"] = {
        f"{arm}/s={s}": {"per_doc_first4": [grid[arm][str(s)][i]["point"] for i in range(4)],
                         "mean_first4": math.fsum(grid[arm][str(s)][i]["point"] for i in range(4)) / 4}
        for arm in ("BOTH", "R", "E") for s in DOSES}
    res["bridge_point8"] = {f"{arm}/s={s}": {"per_doc": [r["point"] for r in grid[arm][str(s)]],
                                             "mean_over_docs": math.fsum(r["point"] for r in grid[arm][str(s)]) / 8}
                            for arm in ("BOTH", "R", "E") for s in DOSES}
    res["bridge_field"] = agg("field")
    res["bridge_field_w"] = agg("field_w")
    res["bridge_field_exlast"] = agg("exlast")
    res["kl_field"] = agg("kl_field")
    res["kl_point"] = agg("kl_point")
    res["cos_e2e"] = agg("cos_e2e")
    res["phi"] = {f"{arm}/s={s}": {"per_doc": [{"doc": r["doc"],
                                                "phi_mid": r["phi_mid"]["phi"], "phi_last": r["phi_last"]["phi"]}
                                               for r in grid[arm][str(s)]]}
                     for arm in ("BOTH", "R", "E") for s in DOSES}
    res["per_pos_bridge"] = {f"{arm}/s={s}": {str(r["doc"]): r["per_pos"]
                                               for r in grid[arm][str(s)]}
                             for arm in ("BOTH", "R") for s in (0.0, 1.0)}

    tr.stage("g8_g9_g7")
    # G8: ΔW=0 — bridge/KL/retention/phi битово равны базе, по каждой конфигурации заново.
    # Сеточные s=0 строки — и есть пересчёт по каждой конфигурации; сверяем битово между плечами.
    g8: dict = {}
    ref = grid["BOTH"]["0.0"]
    for arm in ("R", "E"):
        rows = grid[arm]["0.0"]
        eq = (all(r["point"] == a["point"] and r["field"] == a["field"] and r["field_w"] == a["field_w"]
                  and r["exlast"] == a["exlast"] and r["kl_field"] == a["kl_field"]
                  and r["kl_point"] == a["kl_point"] and r["cos_e2e"] == a["cos_e2e"]
                  and r["phi_mid"]["phi"] == a["phi_mid"]["phi"]
                  and r["phi_last"]["phi"] == a["phi_last"]["phi"]
                  for r, a in zip(rows, ref)))
        g8[arm] = {"bitwise_equal_to_BOTH_s0": eq}
        if not eq:
            bad.append(f"G8/{arm}: s=0 не битово равен s=0 BOTH")
    res["G8_identity"] = {"BOTH": "reference", **g8,
                          "note": "retention s=0 сверяется отдельно (24 значения, ниже)"}

    # G9: база; G1: конец кривой (BOTH s=1)
    b0 = res["bridge_point4"]["BOTH/s=0.0"]["mean_first4"]
    b1 = res["bridge_point4"]["BOTH/s=1.0"]["mean_first4"]
    res["G9_teacher"] = {"bridge_point4_s0": b0, "anchor": EXP["anchor_base"],
                         "delta": b0 - EXP["anchor_base"], "tol": EXP["anchor_tol"],
                         "per_doc": res["bridge_point4"]["BOTH/s=0.0"]["per_doc_first4"]}
    if abs(res["G9_teacher"]["delta"]) > EXP["anchor_tol"]:
        bad.append(f"G9: {b0:.9f} vs {EXP['anchor_base']:.9f} Δ={res['G9_teacher']['delta']:+.3e}")
    res["G1_pin"] = {"d_star": res["d_star"]["value"], "d_star_ok": res["d_star"]["abs_diff"] <= EXP["d_star_tol"],
                     "bridge_point4_s1": b1, "anchor": EXP["anchor_final"],
                     "delta": b1 - EXP["anchor_final"], "tol": EXP["anchor_tol"],
                     "per_doc": res["bridge_point4"]["BOTH/s=1.0"]["per_doc_first4"]}
    if abs(res["G1_pin"]["delta"]) > EXP["anchor_tol"]:
        bad.append(f"G1: {b1:.9f} vs {EXP['anchor_final']:.9f} Δ={res['G1_pin']['delta']:+.3e}")

    # G7: h при s=0 и s=0.5 различаются (BOTH, doc 0) + детерминизм (два s=0-форварда битово равны)
    # + самоаудит источника: в per_pos_bridge нет кэша h.
    # h не хранится в сетке — пересчёт на doc 0 (3 форварда):
    arms.set("BOTH", 0.0)
    hh0 = arms.fwd(ids0, mask0)["hidden"][N_S]
    hh0b = arms.fwd(ids0, mask0)["hidden"][N_S]      # второй s=0 форвард: без кэша h ⇒ битово тот же
    arms.set("BOTH", 0.5)
    hh05 = arms.fwd(ids0, mask0)["hidden"][N_S]
    dmax = float((hh0 - hh05).abs().max())
    det = bool(torch.equal(hh0, hh0b))
    src_ppb = inspect.getsource(per_pos_bridge)
    no_cache = "cache" not in src_ppb.lower()
    res["G7_hfresh"] = {"max_abs_dh_last_layer": dmax, "doc": 0, "s": [0.0, 0.5],
                        "s0_double_forward_bitwise": det,
                        "per_pos_bridge_no_cache_in_source": no_cache,
                        "note": "каждая сеточная строка — свежий форвард; два s=0-прогона битово равны (детерминизм)"}
    if dmax <= 0:
        bad.append("G7: h при s=0 и s=0.5 не различается")
    if not det:
        bad.append("G7: два s=0-форварда не битово равны — кэш h или недетерминизм")
    if not no_cache:
        bad.append("G7: в источнике per_pos_bridge нашлась строка 'cache'")
    del hh0, hh0b, hh05

    tr.stage("channel_mag")
    # G3b: channel_mag в BOTH и E при s=1 (три части: все строки / срез 256 / доля энергии + Δlogits)
    ch: dict = {}
    for arm in ("BOTH", "E"):
        arms.set(arm, 1.0)
        e_row = torch.empty(V, dtype=torch.float64)
        d_row = torch.empty(V, dtype=torch.float64)
        energy_all = 0.0
        for lo in range(0, V, 16384):
            hi = min(lo + 16384, V)
            d64 = dW[lo:hi].double()
            e64 = arms.base[lo:hi].float().double()      # bf16-база: upcast точен (assert в конструкторе)
            d_row[lo:hi] = d64.norm(dim=1)
            e_row[lo:hi] = e64.norm(dim=1)
            energy_all += math.fsum((d64 * d64).sum(dim=1).tolist())
        rel_all = d_row / e_row.clamp_min(1e-30)
        rel_K = rel_all[ts_idx]
        energy_K = math.fsum((dW[ts_idx].double() ** 2).sum(dim=1).tolist())
        out1 = arms.fwd(ids0, mask0)
        dlog = (out1["logits"].double() - logits0.double()).norm()
        logn = logits0.double().norm()
        ch[arm] = {
            "all_rows": {"median": float(rel_all.median()),
                         "p90": float(rel_all.kthvalue(int(0.9 * rel_all.numel())).values),
                         "share_gt_50pct": float((rel_all > 0.5).double().mean())},
            "token_set_256": {"median": float(rel_K.median()),
                              "p90": float(rel_K.kthvalue(int(0.9 * rel_K.numel())).values),
                              "share_gt_50pct": float((rel_K > 0.5).double().mean())},
            "energy_share_token_set": energy_K / energy_all,
            "delta_logits_rel_fro": float(dlog / logn)}
        del out1, e_row, d_row
        peaks.append(rss_now_gb())
    res["channel_mag"] = ch
    res["G3b_channel"] = {"present": all(all(k in ch[a] for k in ("all_rows", "token_set_256",
                                                                  "energy_share_token_set",
                                                                  "delta_logits_rel_fro")) for a in ("BOTH", "E")),
                          "note": "три части (все строки / срез 256 / доля энергии) + ‖Δlogits‖/‖logits‖"}
    if not res["G3b_channel"]["present"]:
        bad.append("G3b: не все части channel_mag")

    tr.stage("n1")
    # N1: гауссов ΔW, ненулевые только 256 строк token_set, строчная доза = d_K (из прогона, fp64),
    # 3 сида, s=1, BOTH/R/E. Отделяет «сила канала» от «направления».
    n1: dict = {}
    for seed in EXP["n1_seeds"]:
        X = torch.Generator().manual_seed(seed)
        Xg = torch.randn(K, D_S, generator=X, dtype=torch.float64)
        Xg = Xg * (d_K / Xg.norm())
        n1[str(seed)] = {"applied_row_norm_fp64": float(Xg.norm()),
                         "applied_row_norm_fp32": float(Xg.float().norm())}
        for arm in ("BOTH", "R", "E"):
            arms.set_sparse(arm, 1.0, Xg)
            vals = []
            for i, drec in drecs.items():
                ids, T = drec["ids"], int(drec["T"])
                out = arms.fwd(ids, torch.ones(1, T, dtype=torch.long))
                pb = per_pos_bridge(out["hidden"][N_S], arms.lm.weight.detach()[ts_idx].float(),
                                    g_S, eps_S, drec, T, keep=False, guard=field_guard)
                vals.append({"doc": i, "field": pb["field"], "point": pb["point"], "exlast": pb["exlast"]})
                del out, pb
            n1[str(seed)][arm] = {"per_doc": vals,
                                  "bridge_field": math.fsum(v["field"] for v in vals) / len(vals)}
    res["nulls_N1"] = n1
    arms.set("BOTH", 0.0)
    peaks.append(rss_now_gb())

    tr.stage("n2")
    # N2: gauge u·vᵀ в fp64 (seed 42), support(u)=token_set, ‖u‖=1, v = d_K·mean_row(W[K])/‖mean_row‖,
    # знак ⟨u,1_K⟩>0; только R, только s=1. G15b — обе нормы в fp64 против d_K из прогона.
    W_K_base = arms.base[ts_idx].float().double()
    rng2 = torch.Generator().manual_seed(EXP["n2_seed"])
    u = torch.randn(K, generator=rng2, dtype=torch.float64)
    if float(u.sum()) <= 0:
        u = -u
    u = u / u.norm()
    mean_row = W_K_base.mean(dim=0)
    v = d_K * mean_row / mean_row.norm()
    dW_K_n2 = (u.unsqueeze(1) * v.unsqueeze(0))     # [K,D_S] fp64
    full_norm = float(dW_K_n2.norm())
    row_norm = float(dW_K_n2.norm())                # support = K ⇒ полная == строчная точно
    g15b = {
        "construction_dtype": "float64", "seed": EXP["n2_seed"],
        "u_norm": float(u.norm()), "inner_u_1K": float(u.sum()),
        "v_norm": float(v.norm()),
        "full_norm_fp64": full_norm, "row_norm_fp64": row_norm,
        "d_K_run": d_K,
        "row_rel_err": abs(row_norm / d_K - 1.0),
        "full_vs_row_rel": abs(full_norm / row_norm - 1.0),
        "support_nonzero_outside_K": 0,
        "applied_row_norm_fp32": float(dW_K_n2.float().norm())}
    res["G15b_gauge_norm"] = g15b
    if g15b["row_rel_err"] > 1e-9:
        bad.append(f"G15b: |row_norm/d_K − 1| = {g15b['row_rel_err']:.3e} > 1e-9")
    if not (g15b["inner_u_1K"] > 0):
        bad.append("G15b: знак ⟨u,1_K⟩ ≤ 0")
    arms.set_sparse("R", 1.0, dW_K_n2)
    n2_vals = []
    for i, drec in drecs.items():
        ids, T = drec["ids"], int(drec["T"])
        out = arms.fwd(ids, torch.ones(1, T, dtype=torch.long))
        pb = per_pos_bridge(out["hidden"][N_S], arms.lm.weight.detach()[ts_idx].float(),
                            g_S, eps_S, drec, T, keep=False, guard=field_guard)
        n2_vals.append({"doc": i, "field": pb["field"], "point": pb["point"], "exlast": pb["exlast"]})
        del out, pb
    res["nulls_N2"] = {"config": "R, s=1", "per_doc": n2_vals,
                       "bridge_field": math.fsum(v_["field"] for v_ in n2_vals) / len(n2_vals),
                       "bridge_point": math.fsum(v_["point"] for v_ in n2_vals) / len(n2_vals)}
    arms.set("BOTH", 0.0)
    peaks.append(rss_now_gb())

    tr.stage("n5")
    # N5: равные веса внимания в 6 full-attention слоях (G18): BOTH/R × s∈{0,1}, 460 строк поля.
    ALL_ATTENTION_FUNCTIONS.register("prism_uniform", P0U._uniform_attention)
    prev_impl = str(mS.config._attn_implementation)
    default_impl = prev_impl

    def make_doc_mask(i: int):
        """4D-маска на документ i (длина T_i). Формат — как у eager (P0-факт: под своим именем
        create_causal_mask в Qwen3_5Model возвращает None — маска строится здесь и передаётся словарём)."""
        ids_i, T_i = drecs[i]["ids"], int(drecs[i]["T"])
        mk = {"config": mS.config, "inputs_embeds": mS.get_input_embeddings()(ids_i),
              "attention_mask": torch.ones(1, T_i, dtype=torch.long),
              "past_key_values": None, "position_ids": None}
        mS.config._attn_implementation = "eager"
        mm = {"full_attention": create_causal_mask(**mk),
              "linear_attention": create_recurrent_attention_mask(**mk)}
        mS.config._attn_implementation = default_impl
        return mm

    mask_maps = {i: make_doc_mask(i) for i in range(8)}
    if any(mm["full_attention"] is None for mm in mask_maps.values()):
        bad.append("маска full_attention не построена — форвард был бы без причинности")

    def run_n5(mode: str, arm: str, s: float, ref_p: list | None = None) -> dict:
        """mode: fact_prism | uniform; все 8 документов, по-документные маски.
        fact-прогон держит p по документам (ref_p=None); uniform-прогон принимает ref_p и
        считает max|Δp| по документу на лету (без хранения обеих карт [460,V] одновременно)."""
        P0U.STATE.update({"mode": mode, "patched": [], "weight_spread_max": 0.0, "attn_dp_max": 0.0})
        mS.config._attn_implementation = "prism_uniform"
        arms.set(arm, s)
        per_doc_bridge: list[list[float]] = []
        hid_f = []
        p_keep: list = []
        phi_rows = []
        dp_max = 0.0
        for i, drec in drecs.items():
            ids, T = drec["ids"], int(drec["T"])
            mm = mask_maps[i]
            n5_mask_prov[f"{mode}/{arm}/s={s}/{i}"] = P0S.sha256_bytes(mm["full_attention"])
            n5_mask_by_doc.setdefault(i, set()).add(n5_mask_prov[f"{mode}/{arm}/s={s}/{i}"])
            out = arms.fwd(ids, mm)
            h24 = out["hidden"][N_S]
            W_K_now = arms.lm.weight.detach()[ts_idx].float()
            vals = []
            for tt in range(ROWMIN, T):
                J_S = P0S.fused_j_s(h24[0, tt], W_K_now, g_S, eps_S)["J_S"]
                J_S = field_guard(J_S, "J_S/n5")
                Jp = softmax_jacobian(J_S, drec["p_L"][tt])
                Jp = field_guard(Jp, "Jp/n5")
                vals.append(float(torch.nn.functional.cosine_similarity(
                    Jp, drec["J_tgt_p"][tt], dim=1).mean()))
                del J_S, Jp
            per_doc_bridge.append(vals)
            hid_f.append(h24[0, ROWMIN:].double().contiguous())
            p_doc = torch.softmax(out["logits"][0, ROWMIN:].float(), dim=-1)
            if ref_p is not None:
                dp_max = max(dp_max, float((p_doc - ref_p[i]).abs().max()))
                del p_doc
            else:
                p_keep.append(p_doc)
            pf = phi_pair(out["hidden"])
            phi_rows.append({"doc": i, "phi_mid": pf[0]["phi"], "phi_last": pf[1]["phi"]})
            del out, h24, W_K_now
        hid = torch.cat(hid_f, 0)
        flat = [v for doc_vals in per_doc_bridge for v in doc_vals]
        return {"per_doc_bridge": per_doc_bridge, "hidden": hid,
                "p_per_doc": p_keep if ref_p is None else None,
                "max_abs_dp_model": dp_max,
                "bridge_field": math.fsum(flat) / len(flat),
                "phi": phi_rows, "patched": list(P0U.STATE["patched"]),
                "weight_spread_max": P0U.STATE["weight_spread_max"],
                "attn_dp_max": P0U.STATE["attn_dp_max"],
                "n_rows": len(flat)}

    n5: dict = {}
    for arm in ("BOTH", "R"):
        for s in (0.0, 1.0):
            fact = run_n5("fact_prism", arm, s)
            uni = run_n5("uniform", arm, s, ref_p=fact["p_per_doc"])
            rms_f = float(fact["hidden"].pow(2).mean().sqrt())
            rms_d = float((uni["hidden"] - fact["hidden"]).pow(2).mean().sqrt())
            max_dh = float((uni["hidden"] - fact["hidden"]).abs().max())
            dpm = uni["max_abs_dp_model"]
            key = f"{arm}_s{s}"
            r = {
                "rms_rel": rms_d / rms_f if rms_f else float("inf"),
                "rms_fact": rms_f, "rms_delta": rms_d, "max_abs_dh": max_dh,
                "max_abs_dp_model": dpm,
                "bridge_field_fact": fact["bridge_field"], "bridge_field_uniform": uni["bridge_field"],
                "delta_bridge_field": uni["bridge_field"] - fact["bridge_field"],
                "bridge_fact_per_doc": [math.fsum(dv) / len(dv) for dv in fact["per_doc_bridge"]],
                "bridge_uniform_per_doc": [math.fsum(dv) / len(dv) for dv in uni["per_doc_bridge"]],
                "phi_fact": fact["phi"], "phi_uniform": uni["phi"],
                "patched_layers": uni["patched"], "patched_count": len(uni["patched"]),
                "weight_spread_max": uni["weight_spread_max"], "attn_dp_max": uni["attn_dp_max"],
                "n_rows": fact["n_rows"]}
            n5[key] = r
            if sorted(r["patched_layers"]) != full_layers:
                bad.append(f"G18/{key}: пропатчены {sorted(r['patched_layers'])} != full_attention {full_layers}")
            if r["weight_spread_max"] > EXP["tol_weight_spread"]:
                bad.append(f"G18/{key}: разброс весов {r['weight_spread_max']:.3e} > 1e-7")
            if r["attn_dp_max"] <= 0:
                bad.append(f"G18/{key}: attention-уровень не изменился")
            if r["rms_rel"] < EXP["tol_rms_rel"]:
                bad.append(f"G18/{key}: RMS|ΔH|/RMS|H| = {r['rms_rel']:.3e} < 1e-3")
            if r["max_abs_dp_model"] <= 0:
                bad.append(f"G18/{key}: max|Δp_model| = 0")
            del fact, uni
            print(f"[n5] {key}: rms_rel={r['rms_rel']:.3e} dp={r['max_abs_dp_model']:.3e} "
                  f"Δbridge={r['delta_bridge_field']:+.6f}", flush=True)
        # same_code_control: default impl vs prism fact (doc 0, s=1) — харнесс-эффект < 1e-3
        P0U.STATE.update({"mode": "fact", "patched": [], "weight_spread_max": 0.0, "attn_dp_max": 0.0})
        mS.config._attn_implementation = default_impl
        arms.set(arm, 1.0)
        outd = arms.fwd(ids0, mask0)
        hid_d = outd["hidden"][N_S][0, ROWMIN:].double().contiguous()
        mS.config._attn_implementation = "prism_uniform"
        P0U.STATE.update({"mode": "fact", "patched": [], "weight_spread_max": 0.0, "attn_dp_max": 0.0})
        outp = arms.fwd(ids0, mask_maps[0])
        hid_p = outp["hidden"][N_S][0, ROWMIN:].double().contiguous()
        n5[f"{arm}_s1.0"]["same_code_control"] = {
            "max_abs_dh_default_vs_prism": float((hid_d - hid_p).abs().max()),
            "note": "каноны сетки — default impl; N5-сравнение fact vs uniform — prism fact (один код)"}
        if n5[f"{arm}_s1.0"]["same_code_control"]["max_abs_dh_default_vs_prism"] > 1e-3:
            bad.append(f"G18/{arm}: свап реализации сдвигает h > 1e-3")
        del outd, outp, hid_d, hid_p
    mS.config._attn_implementation = default_impl
    arms.set("BOTH", 0.0)
    res["uniform_null"] = n5
    res["nulls_N5"] = "см. uniform_null"
    res["G18_uniform_valid"] = {
        "coverage": {"patched_layers": full_layers, "patched": len(full_layers),
                     "total_layers": len(layer_types), "fraction": len(full_layers) / len(layer_types)},
        "conditions": {k: {"rms_rel": v["rms_rel"], "max_abs_dp": v["max_abs_dp_model"],
                           "weight_spread_max": v["weight_spread_max"],
                           "delta_bridge_field": v["delta_bridge_field"],
                           "n_rows": v["n_rows"]} for k, v in n5.items()}}
    peaks.append(rss_now_gb())

    tr.stage("retention")
    # retention: 24 запроса; BOTH/R — все 6 доз, E — s=0 (G14 битовое равенство).
    # (retention(E, s>0) не считается: не требуется ни одним гейтом/вердиктом — N3 описателен,
    #  V1/V2/V4 используют только B и R; зафиксировано здесь, не после данных.)
    p_L_all = ret_cache["p_L_full"]
    tokS_ids = [tok(t, return_tensors="pt").input_ids for t in pin_ret["texts"]]
    lens_r = [int(x.shape[1]) for x in tokS_ids]
    res["ret24_token_lengths_measured"] = lens_r
    if lens_r != pin_ret["token_lengths"]:
        bad.append(f"длины retention {lens_r} != объявленных {pin_ret['token_lengths']}")
    ret_out: dict = {}
    for arm, doses in (("BOTH", DOSES), ("R", DOSES), ("E", (0.0,))):
        ret_out[arm] = {}
        for s in doses:
            arms.set(arm, s)
            rows = []
            for qi, ids in enumerate(tokS_ids):
                with torch.no_grad():
                    logits_q = mS(input_ids=ids,
                                  attention_mask=torch.ones(1, int(ids.shape[1]), dtype=torch.long),
                                  use_cache=False).logits[0, -1]
                p_m = torch.softmax(logits_q.float(), dim=-1)
                r = retention_values(p_L_all[qi], p_m, EXP["ret_frac"])
                rows.append({"q": qi, **r})
                del logits_q, p_m
            vals = [r["retention"] for r in rows]
            ret_out[arm][str(s)] = {"per_query": rows,
                                    "mean": math.fsum(vals) / len(vals),
                                    "median": statistics.median(vals),
                                    "sd": statistics.stdev(vals)}
    res["retention"] = ret_out
    arms.set("BOTH", 0.0)
    # G14: base_ret = retention(R, s=0) ∈ [0.6, 0.95]; три плеча s=0 битово равны
    base_ret = ret_out["R"]["0.0"]["mean"]
    ret_b0 = [r["retention"] for r in ret_out["BOTH"]["0.0"]["per_query"]]
    ret_r0 = [r["retention"] for r in ret_out["R"]["0.0"]["per_query"]]
    ret_e0 = [r["retention"] for r in ret_out["E"]["0.0"]["per_query"]]
    ret_bitwise = all(a == b == c for a, b, c in zip(ret_b0, ret_r0, ret_e0))
    res["G14_ret_base"] = {"base_ret": base_ret, "band": list(EXP["g14_band"]),
                           "retention_s0_bitwise_BOTH_R_E": ret_bitwise}
    if not (EXP["g14_band"][0] <= base_ret <= EXP["g14_band"][1]):
        bad.append(f"G14: base_ret={base_ret:.6f} вне {EXP['g14_band']}")
    if not ret_bitwise:
        bad.append("G14: retention s=0 не битово равны по плечам BOTH/R/E")
    res["G8_identity"]["retention_s0_bitwise"] = ret_bitwise
    peaks.append(rss_now_gb())

    tr.stage("identity_field_icc")
    # §4.1: тождество Δf_d = [Δp_d + Δfe_d·(n_d−1)]/n_d ПО ДОКУМЕНТУ (BOTH и R).
    ident = {}
    for arm in ("BOTH", "R"):
        per = res["per_pos_bridge"][f"{arm}/s=1.0"]
        per0 = res["per_pos_bridge"][f"{arm}/s=0.0"]
        rows = []
        for i in range(8):
            v1 = per[str(i)]
            v0 = per0[str(i)]
            n_d = EXP["T_d"][i] - ROWMIN
            p_d1 = v1[-1]
            fe_d1 = math.fsum(v1[:-1]) / (n_d - 1)
            f_d1 = math.fsum(v1) / n_d
            p_d0 = v0[-1]
            fe_d0 = math.fsum(v0[:-1]) / (n_d - 1)
            f_d0 = math.fsum(v0) / n_d
            dp = p_d1 - p_d0
            dfe = fe_d1 - fe_d0
            df = f_d1 - f_d0
            resid = abs(df - (dp + dfe * (n_d - 1)) / n_d)
            rows.append({"doc": i, "n_d": n_d, "delta_p": dp, "delta_fe": dfe, "delta_f": df,
                         "residual_fp64": resid})
            if resid > EXP["tol_identity_fp64"]:
                bad.append(f"§4.1/{arm}/doc{i}: резидуал {resid:.3e} > 1e-9")
        ident[arm] = rows
    res["identity_41"] = ident

    # field_icc: однофакторный ICC(1) (группы = 8 документов) по 460 по-позиционным значениям
    # (BOTH, s=1); n_eff = 460 / (1 + (n̄−1)·ICC) — дизайн-эффект. Описательно (не гейт),
    # публикуется рядом с mde_field (ТЗ §4 п.10, §7.2: C_F(1)≈0.996 ⇒ n_eff≈8).
    vals1 = []
    for i in range(8):
        vals1.extend(res["per_pos_bridge"]["BOTH/s=1.0"][str(i)])
    vals0 = []
    for i in range(8):
        vals0.extend(res["per_pos_bridge"]["BOTH/s=0.0"][str(i)])

    def icc1(vals):
        groups = []
        off = 0
        for i in range(8):
            n_i = EXP["T_d"][i] - ROWMIN
            groups.append(vals[off:off + n_i])
            off += n_i
        G = math.fsum(sum(g) for g in groups) / len(vals)
        ssb = math.fsum(n_i * (math.fsum(g) / n_i - G) ** 2 for g, n_i in zip(groups, [len(g) for g in groups]))
        ssw = math.fsum(math.fsum((x - math.fsum(g) / n_i) ** 2 for x in g) for g, n_i in zip(groups, [len(g) for g in groups]))
        msb = ssb / (len(groups) - 1)
        msw = ssw / (len(vals) - len(groups))
        icc = (msb - msw) / (msb + msw)
        n_bar = len(vals) / len(groups)
        deff = 1.0 + (n_bar - 1.0) * icc
        return {"MSB": msb, "MSW": msw, "ICC1": icc, "n": len(vals), "n_bar": n_bar,
                "DEFF": deff, "n_eff": len(vals) / deff,
                "formula": "однофакторный ICC(1), группы=8 документов (неравные n), абсолютное согласие: "
                           "(MSB−MSW)/(MSB+MSW); n_eff = n/(1+(n̄−1)·ICC)"}

    res["field_icc"] = {"BOTH_s1": icc1(vals1), "BOTH_s0": icc1(vals0)}

    tr.stage("v5_v6")
    # V6: Δu(s) = bridge_field(N5, s) − bridge_field(fact, s); BOTH/R, s∈{0,1}; CI по 8 документам.
    # per-doc значения — из прогонов N5 (per_doc_bridge), без доп. форвардов.
    v6: dict = {}
    for arm in ("BOTH", "R"):
        for s in (0.0, 1.0):
            f_pd = n5[f"{arm}_s{s}"]["bridge_fact_per_doc"]
            u_pd = n5[f"{arm}_s{s}"]["bridge_uniform_per_doc"]
            du = np.asarray(u_pd) - np.asarray(f_pd)
            ci = paired_bootstrap(du, lambda x: float(x.mean()), B=B_BOOT, seed=SEED_BOOT)
            v6[f"{arm}/s={s}"] = {"per_doc": [float(x) for x in du],
                                  "point": float(du.mean()),
                                  "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                                  "sd": float(du.std(ddof=1)), "B": B_BOOT, "seed": SEED_BOOT}
    res["v6"] = v6

    # V5 channel_table — по ВСЕМ 6 дозам сетки (ТЗ §7.6): BOTH: Δfe × Δphi; R: Δφ ≡ 0 (явная строка);
    # E: только φ-ось. Пороги — оценочные (точечный mde; канонические — P1b G12, таблица там перепечатана).
    def dose_delta(arm: str, kind: str) -> dict:
        out = {}
        for s in DOSES:
            if kind == "fe":
                d1 = np.asarray(res["bridge_field_exlast"][f"{arm}/s={s}"]["per_doc"])
                d0 = np.asarray(res["bridge_field_exlast"][f"{arm}/s=0.0"]["per_doc"])
            elif kind == "p":
                d1 = np.asarray(res["bridge_point8"][f"{arm}/s={s}"]["per_doc"])
                d0 = np.asarray(res["bridge_point8"][f"{arm}/s=0.0"]["per_doc"])
            else:
                d1 = np.asarray([d["phi_mid"] for d in res["phi"][f"{arm}/s={s}"]["per_doc"]])
                d0 = np.asarray([d["phi_mid"] for d in res["phi"][f"{arm}/s=0.0"]["per_doc"]])
            d = d1 - d0
            ci = paired_bootstrap(d, lambda x: float(x.mean()), B=B_BOOT, seed=SEED_BOOT)
            out[f"s={s}"] = {"per_doc": [float(x) for x in d], "point": float(d.mean()),
                             "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                             "sd": float(d.std(ddof=1))}
        return out

    t8 = float(_tq(0.95, 7) + _tq(0.80, 7))
    fe_b1 = (np.asarray(res["bridge_field_exlast"]["BOTH/s=1.0"]["per_doc"])
             - np.asarray(res["bridge_field_exlast"]["BOTH/s=0.0"]["per_doc"]))
    phi_b1 = (np.asarray([d["phi_mid"] for d in res["phi"]["BOTH/s=1.0"]["per_doc"]])
              - np.asarray([d["phi_mid"] for d in res["phi"]["BOTH/s=0.0"]["per_doc"]]))
    mde_field_est = float(t8 * fe_b1.std(ddof=1) / math.sqrt(8))
    mde_phi_est = float(t8 * phi_b1.std(ddof=1) / math.sqrt(8))
    b_u_est = max(0.03, 1.5 * mde_field_est)
    dphi_min_est = max(0.05, 1.5 * mde_phi_est)

    def bucket_fe(pt, lo, hi):
        if lo >= b_u_est:
            return "рост"
        if hi <= -b_u_est:
            return "падение"
        return "не различимо"

    def bucket_phi(pt, lo, hi):
        if lo > 0 and pt >= dphi_min_est:
            return "рост"
        if hi < 0 and pt <= -dphi_min_est:
            return "падение"
        return "не различимо"

    dfe_both = dose_delta("BOTH", "fe")
    dphi_both = dose_delta("BOTH", "phi")
    dfe_r = dose_delta("R", "fe")
    dphi_r = dose_delta("R", "phi")
    dphi_e = dose_delta("E", "phi")
    max_abs_dphi_r = max(abs(a - b) for a, b in zip(
        [d["phi_mid"] for d in res["phi"]["R/s=1.0"]["per_doc"]],
        [d["phi_mid"] for d in res["phi"]["R/s=0.0"]["per_doc"]]))
    ct = {"per_dose": {},
          "thresholds_est": {"b_u": b_u_est, "dphi_min": dphi_min_est,
                             "mde_field_est": mde_field_est, "mde_phi_est": mde_phi_est,
                             "note": "оценки; канонические пороги — P1b G12"}}
    for s in DOSES:
        k = f"s={s}"
        ct["per_dose"][k] = {
            "BOTH": {"dfe": dfe_both[k], "dphi": dphi_both[k],
                     "bucket": f"Δfe: {bucket_fe(dfe_both[k]['point'], dfe_both[k]['ci_low'], dfe_both[k]['ci_high'])} × "
                               f"Δphi: {bucket_phi(dphi_both[k]['point'], dphi_both[k]['ci_low'], dphi_both[k]['ci_high'])}"},
            "R": {"dfe": dfe_r[k], "dphi": dphi_r[k],
                  "note": "Δφ ≡ 0 по конструкции (G2b: h не зависит от lm_head)"},
            "E_phi_only": dphi_e[k]}
    ct["R_zero_row"] = {"max_abs_dphi_R_mid": max_abs_dphi_r,
                        "note": "R: Δφ ≡ 0 по конструкции (ожидаемо); фактический максимум отклонения — числом"}
    res["channel_table"] = ct

    
    tr.stage("gates")
    # G16 (реплей): весь 460-позиционный цикл (сетка + N1 + N2 + N5) под одним guard'ом;
    # публикация — ПОСЛЕ N5, чтобы счётчик вызовов покрывал все циклы
    res["G16_no_dense"] = {"guard_limit_numel": field_guard.limit, "guard_calls": field_guard.n_calls,
                           "max_intermediate_numel": field_guard.max_numel,
                           "note": "весь 460-позиционный цикл (сетка + N1 + N2 + N5) под одним guard'ом"}
    # G6: маска/позиции/input_ids sha одинаковы во всех плечах/дозах/N5
    # ИНВАРИАНТ G6 (канон): сравнение идёт ВНУТРИ документа, а не между документами —
    # ids разных документов различны ПО ПОСТРОЕНИЮ (r1-версия гейта требовала «один sha на все
    # 144 записи» и падала на корректных данных: дефект прибора, r22).
    grid_ids_ok = all(len(v) == 1 for v in grid_ids_by_doc.values()) and len(grid_ids_by_doc) == 8
    grid_mask_ok = all(len(v) == 1 for v in grid_mask_by_T.values()) and len(grid_mask_by_T) >= 1
    n5_mask_ok = all(len(v) == 1 for v in n5_mask_by_doc.values()) and len(n5_mask_by_doc) == 8
    res["G6_mask"] = {
        "grid_records": len(mask_prov),
        "grid_docs": len(grid_ids_by_doc),
        "grid_ids_same_within_doc": grid_ids_ok,
        "grid_ids_shas": {str(i): sorted(v)[0] for i, v in grid_ids_by_doc.items()},
        "grid_distinct_ids_across_docs": len({sorted(v)[0] for v in grid_ids_by_doc.values()}),
        "grid_mask_shas_by_T": {str(T): sorted(v)[0] for T, v in grid_mask_by_T.items()},
        "grid_mask_same_within_T": grid_mask_ok,
        "n5_records": len(n5_mask_prov),
        "n5_docs": len(n5_mask_by_doc),
        "n5_mask_same_within_doc": n5_mask_ok,
        "n5_mask_shas": {str(i): sorted(v)[0] for i, v in n5_mask_by_doc.items()},
        "note": "инвариант: ids документа ОДИН для всех (arm, dose) — 8 групп по 1 sha; маска grid — "
                "ones(1,T), sha зависит только от T; 4D-маска N5 зависит только от документа "
                "(8 групп). Число различных ids между документами = 8 (разные тексты)."}
    if not grid_ids_ok:
        bad.append(f"G6: внутри документа ids различаются между плечами/дозами: "
                   f"{ {i: sorted(v) for i, v in grid_ids_by_doc.items() if len(v) > 1} }")
    if not grid_mask_ok:
        bad.append(f"G6: маска ones(1,T) различается при одной длине T: "
                   f"{ {T: sorted(v) for T, v in grid_mask_by_T.items() if len(v) > 1} }")
    if not n5_mask_ok:
        bad.append(f"G6: 4D-маски N5 различаются внутри документа: "
                   f"{ {i: sorted(v) for i, v in n5_mask_by_doc.items() if len(v) > 1} }")
    if res["G6_mask"]["grid_distinct_ids_across_docs"] != 8:
        bad.append(f"G6: различных ids между документами {res['G6_mask']['grid_distinct_ids_across_docs']} != 8")

    # N4 (данные для G10, вердикт — в P1b: допуск зависит от mde_field)
    res["nulls_N4"] = {arm: {f"s={s}": res["bridge_field"][f"{arm}/s={s}"]["mean_over_docs"]
                             for s in DOSES} for arm in ("BOTH", "R")}
    res["nulls_N3"] = {"config": "E arm сетки (readout-канал нуль): см. bridge_field E/*, retention E/0.0"}
    res["nulls_N0"] = {"config": "s=0 строки сетки по каждой конфигурации; G8: битовое равенство базам"}
    res["gates_deferred_to_p1b"] = ["G10 (данные: nulls_N4; допуск max(1e-6, 0.1·mde_field))",
                                    "G12 (mde + капы; данные: per_doc/per_query выше)",
                                    "G13 (монотонность retention + полоса [0.25,0.90])",
                                    "G19 (phi 8/8 + bitwise-rerun + phi_bag + зазор)",
                                    "G20 (phi_mid ≠ phi_last)"]

    # G17/B: пик отрезка студента < 8 ГБ
    res["peaks_rss"] = {"B_peak_gb": round(max(peaks), 2), "B_gate_gb": EXP["g17_b_gb"],
                        "samples": [round(p, 2) for p in peaks],
                        "ru_maxrss_gb": round(P0S.rss_gb(), 2),
                        "A_peak_gb": tch_art["G17_memory_A"]["teacher_peak_gb"] if tch_art else None,
                        "C": "P2/P3 — не в P1"}
    if max(peaks) > EXP["g17_b_gb"]:
        bad.append(f"G17/B: пик {max(peaks):.2f} ГБ > {EXP['g17_b_gb']}")

    # phi-детерминизм (G19, часть, исполняемая только в P1): форвард базы до сетки vs сетка s=0
    phi_s0 = {"phi_mid": grid["BOTH"]["0.0"][0]["phi_mid"], "phi_last": grid["BOTH"]["0.0"][0]["phi_last"]}
    res["phi_rerun_bitwise"] = {
        "pre_grid_forward": {"phi_mid": phi_pre[0]["phi"], "phi_last": phi_pre[1]["phi"],
                             "rho1_mid": phi_pre[0]["rho1"], "rho1_last": phi_pre[1]["rho1"]},
        "grid_s0_doc0": {"phi_mid": phi_s0["phi_mid"]["phi"], "phi_last": phi_s0["phi_last"]["phi"],
                         "rho1_mid": phi_s0["phi_mid"]["rho1"], "rho1_last": phi_s0["phi_last"]["rho1"]},
        "bitwise": (phi_pre[0]["phi"] == phi_s0["phi_mid"]["phi"]
                    and phi_pre[1]["phi"] == phi_s0["phi_last"]["phi"]
                    and phi_pre[0]["rho1"] == phi_s0["phi_mid"]["rho1"]
                    and phi_pre[1]["rho1"] == phi_s0["phi_last"]["rho1"])}
    if not res["phi_rerun_bitwise"]["bitwise"]:
        bad.append("G19: phi(base) не воспроизведён битово при повторном форварде")
    # phi_bag (санити G19): суррогат «мешка эмбеддингов» на doc 0 (как P0-зонд)
    Hb = PHI_FEAS.bag_hidden(mS, ids0[0].numpy())      # 1-D [T] — как в P0-зонде
    phi_bag = phi_lib.phi_of_hidden(Hb, kmax=EXP["phi_kmax"], skip=EXP["phi_skip"])["phi"]
    phi_base_mid = float(np.mean([r["phi_mid"] for r in res["phi"]["BOTH/s=0.0"]["per_doc"]
                                  if r["phi_mid"] is not None]))
    res["phi_bag"] = {"value": phi_bag, "doc": 0, "surrogate": "bag_hidden (окно 4 эмбеддинга, P0-зонд)",
                      "phi_base_mean": phi_base_mid,
                      "gap": phi_bag - phi_base_mid,
                      "sanity": phi_base_mid < phi_bag - 0.10}
    if not res["phi_bag"]["sanity"]:
        bad.append(f"G19: phi_base {phi_base_mid:.4f} не ниже phi_bag − 0.10 = {phi_bag - 0.10:.4f}")

    res["next"] = ("P2/P3: V3 = RUN — P2/P3 исполняются ВСЕГДА, кроме снятия V3 по явной причине "
                   "(нет CPU/времени, отказ оператора, провал гейта, dose_not_reached) — ТЗ §3.4. "
                   "Причина пропуска: нет. Далее P3b (только при V3=поддержана), затем P4 (машина).")
    res["finished_at"] = datetime.now().isoformat()
    res["elapsed_s"] = round(time.time() - t_all, 1)
    res["trackio"] = {"run_name": tr.run_name, "stages": tr.stages,
                      "log_md5_at_artifact": md5_file(Path(tr.log_path)) if Path(tr.log_path).exists() else None}
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, ART_REPLAY)
    tr.finish({"gate": res["gate"]["status"], "bad_n": len(bad)})
    print(f"P1_REPLAY: {res['gate']['status']} {bad}")
    print(f"  G9 base={b0:.12f} Δ={res['G9_teacher']['delta']:+.3e}; G1 s1={b1:.12f} Δ={res['G1_pin']['delta']:+.3e}")
    print(f"  d*={d_star:.12f} (Δ={res['d_star']['abs_diff']:.3e}), d_K={d_K:.12f}")
    print(f"  base_ret={base_ret:.6f}, G14 bitwise={ret_bitwise}")
    print(f"  field_icc BOTH_s1 ICC={res['field_icc']['BOTH_s1']['ICC1']:.4f} n_eff={res['field_icc']['BOTH_s1']['n_eff']:.2f}")
    print(f"  peaks B={res['peaks_rss']['B_peak_gb']} GB (гейт 8)")
    print(f"elapsed={res['elapsed_s']} s, artifact={ART_REPLAY}")
    print("E16S_P1_REPLAY_R2_DONE")
    return 0 if not bad else 1


def _tq(p: float, nu: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(p, nu))


# ------------------------------------------------------------------- стадия: p1b
def cmd_p1b() -> int:
    """P1b: disk-only на числах P1. G10/G12/G13/G19/G20 (ТЗ §3.4: «немедленно после P1, на тех же числах»).
    Ни одного форварда: все данные — из replay_r2.json (с его sha256)."""
    t_all = time.time()
    bad: list[str] = []
    tr = Trackio("e16s_p1b_run2", {
        "started_at": datetime.now().isoformat(), "revision": "run2",
        "script_sha": sha256_file(Path(__file__).resolve()),
        "seed": SEED_BOOT, "device": "disk", "model": "replay_r2.json (disk-only)",
        "log": "/tmp/e16s_p1b_r2.log",
        "note": "md5 лога — в финишной точке"},
        log_path="/tmp/e16s_p1b_r2.log")
    res: dict = {"phase": "P1b", "revision": "run2", "machine": "e16s", "machine_subrevision": "r22",
                 "tz": "docs/dynamic/TZ_E16s.md @ r21", "started_at": datetime.now().isoformat(),
                 "disk_only": True}

    tr.stage("load_artifacts")
    replay_raw = ART_REPLAY.read_text(encoding="utf-8")
    R = json.loads(replay_raw)
    res["sources"] = {"replay": {"path": str(ART_REPLAY), "sha256": sha256_file(ART_REPLAY),
                                 "gate": R["gate"]["status"]},
                      "teacher": {"path": str(ART_TEACHER), "sha256": sha256_file(ART_TEACHER),
                                  "gate": json.loads(ART_TEACHER.read_text(encoding="utf-8"))["gate"]["status"]}}
    if R["gate"]["status"] != "PASS":
        bad.append(f"P1 гейт = {R['gate']['status']} — P1b не ставит вердикты (fail-closed)")

    tr.stage("g12")
    ret_b1 = [q["retention"] for q in R["retention"]["BOTH"]["1.0"]["per_query"]]
    ret_r1 = [q["retention"] for q in R["retention"]["R"]["1.0"]["per_query"]]
    ret_base = [q["retention"] for q in R["retention"]["R"]["0.0"]["per_query"]]
    field_b1 = R["bridge_field"]["BOTH/s=1.0"]["per_doc"]
    field_b0 = R["bridge_field"]["BOTH/s=0.0"]["per_doc"]
    point_b1 = R["bridge_point8"]["BOTH/s=1.0"]["per_doc"]
    point_b0 = R["bridge_point8"]["BOTH/s=0.0"]["per_doc"]
    exlast_b1 = R["bridge_field_exlast"]["BOTH/s=1.0"]["per_doc"]
    exlast_b0 = R["bridge_field_exlast"]["BOTH/s=0.0"]["per_doc"]
    field_n2 = [d["field"] for d in R["nulls_N2"]["per_doc"]]
    field_r0 = R["bridge_field"]["R/s=0.0"]["per_doc"]
    phi_b1 = [d["phi_mid"] for d in R["phi"]["BOTH/s=1.0"]["per_doc"]]
    phi_b0 = [d["phi_mid"] for d in R["phi"]["BOTH/s=0.0"]["per_doc"]]

    axes = {
        "ret24_V1": (np.asarray(ret_b1) - np.asarray(ret_base), 24),
        "ret_RmB": (np.asarray(ret_r1) - np.asarray(ret_b1), 24),
        "field8": (np.asarray(field_b1) - np.asarray(field_b0), 8),
        "point8": (np.asarray(point_b1) - np.asarray(point_b0), 8),
        "fe8_V3": (np.asarray(exlast_b1) - np.asarray(exlast_b0), 8),
        "diff8": ((np.asarray(exlast_b1) - np.asarray(exlast_b0))
                  - (np.asarray(point_b1) - np.asarray(point_b0)), 8),
        "g_N2_V4": (np.asarray(field_n2) - np.asarray(field_r0), 8),
        "dphi8": (np.asarray(phi_b1) - np.asarray(phi_b0), 8),
    }
    mdes: dict = {}
    for name, (d, n) in axes.items():
        sd = float(d.std(ddof=1))
        mde = float((_tq(0.95, n - 1) + _tq(0.80, n - 1)) * sd / math.sqrt(n))
        mdes[name] = {"sd": sd, "n": n, "mde": mde,
                      "t_q": float(_tq(0.95, n - 1) + _tq(0.80, n - 1))}
    g12 = {
        "mde_V1": mdes["ret24_V1"]["mde"], "mde_ret": mdes["ret24_V1"]["mde"],
        "mde_ret_RmB": mdes["ret_RmB"]["mde"],
        "mde_field": mdes["field8"]["mde"], "mde_point": mdes["point8"]["mde"],
        "mde_V3": mdes["fe8_V3"]["mde"], "mde_diff": mdes["diff8"]["mde"],
        "mde_V4": mdes["g_N2_V4"]["mde"], "mde_phi": mdes["dphi8"]["mde"],
        "axes": mdes,
        "b_eq": min(0.09, max(0.02, 1.5 * mdes["ret24_V1"]["mde"])),
        "b_u": max(0.03, 1.5 * mdes["field8"]["mde"]),
        "dphi_min": max(0.05, 1.5 * mdes["dphi8"]["mde"]),
        "delta_ret": min(0.09, max(0.02, 1.5 * mdes["ret24_V1"]["mde"])),
        "delta_gain": max(0.10, 1.5 * mdes["fe8_V3"]["mde"]),
        "B": B_BOOT, "seed": SEED_BOOT,
        "bootstrap": "percentile, resampling unit: запрос (24) / документ (8) — §7.0"}
    caps = [("mde_V1", g12["mde_V1"], 0.06), ("mde_field", g12["mde_field"], 0.05),
            ("mde_V3", g12["mde_V3"], 0.095), ("mde_V4", g12["mde_V4"], 0.033),
            ("mde_ret", g12["mde_ret"], 0.06), ("mde_point", g12["mde_point"], 0.05),
            ("mde_diff", g12["mde_diff"], 0.05), ("mde_ret_RmB", g12["mde_ret_RmB"], 0.10),
            ("mde_phi", g12["mde_phi"], 0.06)]
    too_coarse = [f"INSTRUMENT_TOO_COARSE(mde={name}={val:.6f} > {cap})"
                  for name, val, cap in caps if val > cap]
    g12["caps"] = {name: {"value": val, "cap": cap, "ok": val <= cap} for name, val, cap in caps}
    g12["INSTRUMENT_TOO_COARSE"] = too_coarse
    res["G12_resolution"] = g12
    bad.extend(too_coarse)
    print("[p1b] mde: " + " ".join(f"{k}={v:.4f}" for k, v in
                                     ((k, g12[k]) for k in
                                      ("mde_V1", "mde_field", "mde_V3", "mde_V4", "mde_point",
                                       "mde_diff", "mde_ret_RmB", "mde_phi"))), flush=True)

    tr.stage("g10")
    g10 = {}
    tol10 = max(1e-6, 0.1 * g12["mde_field"])
    for arm in ("BOTH", "R"):
        seq = [R["bridge_field"][f"{arm}/s={s}"]["mean_over_docs"] for s in DOSES]
        drops = [seq[i] - seq[i + 1] for i in range(len(seq) - 1)]
        g10[arm] = {"bridge_field_by_dose": dict(zip([f"s={s}" for s in DOSES], seq)),
                    "max_drop": max(drops), "tol": tol10,
                    "ok": all(d <= tol10 for d in drops)}
        if not g10[arm]["ok"]:
            bad.append(f"G10/{arm}: max_drop={max(drops):.3e} > tol={tol10:.3e}")
    res["G10_dose"] = g10

    tr.stage("g13")
    ret_seq = [R["retention"]["BOTH"][str(s)]["mean"] for s in DOSES]
    mono = all(ret_seq[i + 1] <= ret_seq[i] + 1e-6 for i in range(len(ret_seq) - 1))
    base_ret = R["G14_ret_base"]["base_ret"]
    delta_ret = base_ret - ret_seq[-1]
    in_band = EXP["g13_band"][0] <= delta_ret <= EXP["g13_band"][1]
    res["G13_behavior"] = {"retention_BOTH_by_dose": dict(zip([f"s={s}" for s in DOSES], ret_seq)),
                           "non_increasing_tol_1e-6": mono,
                           "base_ret": base_ret, "delta_ret_s1": delta_ret,
                           "band": list(EXP["g13_band"]), "in_band": in_band}
    if not mono:
        bad.append(f"G13a: retention(BOTH,s) возрастает по s: {ret_seq}")
    if not in_band:
        bad.append(f"G13b: Δ_ret(s=1)={delta_ret:.4f} вне [0.25, 0.90] → BEHAVIOR_INSTRUMENT_UNVERIFIED, STOP")

    tr.stage("g19_g20")
    phi_all = R["phi"]
    n_defined = sum(1 for arm in ("BOTH", "R", "E") for s in DOSES
                    for d in phi_all[f"{arm}/s={s}"]["per_doc"]
                    if d["phi_mid"] is not None and d["phi_last"] is not None)
    n_cells = 3 * len(DOSES) * 8
    g19 = {"defined": f"{n_defined}/{n_cells}", "all_defined": n_defined == n_cells,
           "phi_rerun_bitwise": R["phi_rerun_bitwise"]["bitwise"],
           "phi_bag": R["phi_bag"]["value"], "phi_base_mean": R["phi_bag"]["phi_base_mean"],
           "gap": R["phi_bag"]["gap"], "sanity_gap_gt_0.10": R["phi_bag"]["sanity"]}
    if not g19["all_defined"]:
        bad.append(f"G19: phi определён на {n_defined}/{n_cells} (нужно 8/8 во всех плечах/дозах)")
    if not g19["phi_rerun_bitwise"]:
        bad.append("G19: phi(base) не воспроизведён битово (флаг P1)")
    if not g19["sanity_gap_gt_0.10"]:
        bad.append("G19: phi_base < phi_bag − 0.10 не выполнено")
    res["G19_phi_res"] = g19

    g20_rows = []
    for i in range(8):
        a = R["phi"]["BOTH/s=0.0"]["per_doc"][i]["phi_mid"]
        b = R["phi"]["BOTH/s=0.0"]["per_doc"][i]["phi_last"]
        diff = abs(a - b)
        g20_rows.append({"doc": i, "phi_mid": a, "phi_last": b, "abs_diff": diff})
        if diff <= 1e-9:
            bad.append(f"G20: doc{i}: phi_mid ≈ phi_last (Δ={diff:.3e} ≤ 1e-9) — ошибка выбора слоя, STOP")
    res["G20_phi_layer"] = {"primary_layer": "mid (12)", "rows": g20_rows,
                            "all_differ": all(r["abs_diff"] > 1e-9 for r in g20_rows)}

    tr.stage("consistency")
    # сверка v6 (CI из P1) с пересчётом на диске: те же per_doc, тот же seed/B
    cons = {}
    for arm in ("BOTH", "R"):
        for s in (0.0, 1.0):
            a = R["v6"][f"{arm}/s={s}"]
            d = np.asarray(a["per_doc"])
            ci = paired_bootstrap(d, lambda x: float(x.mean()), B=B_BOOT, seed=SEED_BOOT)
            ok = (abs(ci["ci_low"] - a["ci_low"]) < 1e-12 and abs(ci["ci_high"] - a["ci_high"]) < 1e-12
                  and abs(float(d.mean()) - a["point"]) < 1e-12)
            cons[f"{arm}/s={s}"] = {"ok": ok}
            if not ok:
                bad.append(f"consistency/v6 {arm} s={s}: пересчёт на диске не совпал с артефактом")
    res["consistency_v6"] = cons

    res["finished_at"] = datetime.now().isoformat()
    res["elapsed_s"] = round(time.time() - t_all, 1)
    res["trackio"] = {"run_name": tr.run_name, "stages": tr.stages,
                      "log_md5_at_artifact": md5_file(Path(tr.log_path)) if Path(tr.log_path).exists() else None}
    res["gate"] = {"status": "PASS" if not bad else "FAIL", "bad": bad}
    dump_json_atomic(res, ART_P1B)
    tr.finish({"gate": res["gate"]["status"], "bad_n": len(bad)})
    print(f"P1B: {res['gate']['status']} {bad}")
    print("  G10: " + " ".join(f"{a}: max_drop={g10[a]['max_drop']:.3e} (tol {g10[a]['tol']:.3e})"
                                 for a in ("BOTH", "R")))
    print(f"  G13: monotone={res['G13_behavior']['non_increasing_tol_1e-6']}, "
          f"Δret={res['G13_behavior']['delta_ret_s1']:.4f} in_band={res['G13_behavior']['in_band']}")
    print(f"  G19: {g19['defined']}, bitwise={g19['phi_rerun_bitwise']}, gap={g19['gap']:.4f}")
    print(f"  G20: all_differ={res['G20_phi_layer']['all_differ']}")
    print(f"elapsed={res['elapsed_s']} s, artifact={ART_P1B}")
    print("E16S_P1B_R2_DONE")
    return 0 if not bad else 1


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "teacher":
        return cmd_teacher()
    if cmd == "replay":
        return cmd_replay()
    if cmd == "p1b":
        return cmd_p1b()
    print("нужен аргумент teacher|replay|p1b")
    return 2


if __name__ == "__main__":
    sys.exit(main())
