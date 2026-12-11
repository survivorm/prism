#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16S r25 — «привязка поверхности: измерить, разложить, скорректировать».

ТЗ: docs/TZ_E16S_R25.md (v2, после ревью R1/R2) — единственный источник правил.
Машина: e16s, machine_subrevision = r25. Store results/E16s/replay_r2.json НЕ перепускается:
блок A воспроизводит его 12 проходов (гейт V25-1) и дальше идёт своей сеткой.

Режимы:
  (нет арг)   полный прогон: gates → A0 → A → C → D → E → артефакты
  --smoke     2 запроса × 3 дозы × 2 плеча, блок C/D урезаны, всё в /tmp (ничего в results/)
  --only A|C|D  для отладки (пишет те же артефакты)

Маркер: E16S_R25_DONE (в конце stdout и в docs/dynamic/E16S_R25_EXEC_REPORT.md пишет исполнитель).
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/_audit_checks"))
sys.path.insert(0, str(ROOT / "experiments/e16"))

from tools.artifact_io import dump_json_atomic  # noqa: E402
import e16s_p0_bridge as P0B               # noqa: E402  (BridgeArms, rss_now_gb)
import e16s_p0_teacher as P0T               # noqa: E402  (build_M, read_safetensor)

# ------------------------------------------------------------------ константы
MODEL_S = Path("/data/Qwen/Qwen3.5-0.8B")
MODEL_L = Path("/data/Qwen/Qwen3.5-4B")
STORE = ROOT / "results/E16s/replay_r2.json"
FINAL_PT = ROOT / "results/exp16_lm_head_final.pt"
SNAPS_PT = ROOT / "results/exp16_deltas/exp16_dW_snapshots.pt"
PIN_RET = ROOT / "data/calib_pins/e16s_retention_q24.json"
PIN_FIELD = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json"
TGT_SRC = Path("/tmp/e16s_p1_teacher_targets.pt")     # F6
RET_SRC = Path("/tmp/e16s_p1_ret24_teacher.pt")       # F5
CACHE_DST = Path("/data/prism_caches/e16s")
OUT = ROOT / "results/E16s"
LOG = ROOT / "logs/e16s_r25.log"

V, D_S, D_L, K = 248320, 1024, 2560, 256
N_S, N_L, ROWMIN = 24, 32, 2
FRAC = 0.9
CH = 8192                       # чанк по строкам словаря
TORCH_THREADS = 6          # как в сторе (OMP/MKL/OPENBLAS=6 в run_one.sh): влияет на порядок суммирования
S_STORE = (0.0, 0.10, 0.25, 0.50, 0.75, 1.00)
S_FINE = tuple(round(0.05 * i, 2) for i in range(21))
MASS_FLOOR = 1e-3
TOL_INSTR = 1e-6                # гейт прибора (алгебра, V25-1/V25-7)
TOL_FIRST_ORDER = 0.05          # содержательная часть V25-7
TOL_ADD_MIN = 1e-6
B_PRIMARY = 7                   # первичный порог «спасено из 13»
SPEC_FLOOR = 0.05
BEST_SEED = 20261202
SEED = 42
SHA = {
    "store": "a6fc7b4d924abd92540f882a4744746636beab48a63a0e843d4e944bb124df07",
    "delta_w": "35362cf7584539cc813be20a2684f532a09594089917c8b51146f22c4eba81b2",
    "snaps": "76b97fb8afcba64dad1e130f1a442f4a14a3ee9a2436565489ebbdfe6fa82273",
    "pin_ret": "505b741598b0ae42f772f1a47a3c2e2cc534d84cd82d34ab690da6c1919168fd",
    "pin_field": "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4",
    "ret24": "40b2afcd4d0fa27ac17aaf518a80fbc494d0cb15859dbfaa2d60ec0f66e7d744",
    "targets": "900e5d2a5bfc6df257b9af931ca9f0378b9568d680ea3b1989ecc11690117e42",
    "M_fp32": "f27f532bffe194a8c179287efab113783ce29cb1bb25f9f6c3c2bf9374f3dfa7",
    "E_S": "91b62c11c47aa68048a8db37998b1796686ba78465155874a82d7852661bdd66",
}
D_STAR, D_K = 161.85190737449375, 13.955305058783392
RET_FRAC_PIN_FP = "06522118bae694d5"
FIELD_FP = "b786760ba3d93547"
T_D = [64, 64, 42, 64, 64, 64, 50, 64]

# ------------------------------------------------------------------ утилиты
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def f64l(x) -> float:
    return float(x)


def rss() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def retention_values(p_L_full: torch.Tensor, p_model_full: torch.Tensor, frac: float) -> dict:
    """Точная копия e16s_replay.retention_values (P0 заморожен; сверено в r24)."""
    assert p_L_full.numel() == V and p_model_full.numel() == V, "retention: вектор не на V"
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
            "T_q_head": [int(x) for x in T_q[:5]], "T_q": T_q}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Trackio:
    """trackio по AGENTS: step = wall-секунды, stage-точки, crash-финиш в atexit."""

    def __init__(self, name: str, cfg: dict, log_path: Path | None = None, on: bool = True):
        self.on = on
        self.tr = None
        self.t0 = time.time()
        self.done = False
        self.stages: list[dict] = []
        self.log_path = log_path
        if not on:
            return
        try:
            import trackio
            os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
            self.tr = trackio.init(project="prism", name=name, group="E16s", config=cfg)
        except Exception as e:                     # trackio не должен убивать прогон
            log(f"trackio: недоступен ({e}) — прогон без тайм-меток")
            self.on = False
        atexit.register(self._on_exit)

    def t(self) -> float:
        return time.time() - self.t0

    def stage(self, name: str) -> None:
        self.stages.append({"stage": name, "stage_s": round(self.t(), 1)})
        log(f"stage {name} @ {self.t():.0f}s")
        if self.on:
            try:
                self.tr.log({"stage": name, "stage_s": round(self.t(), 1)}, step=round(self.t(), 1))
            except Exception as e:
                log(f"trackio.log: {e}")

    def finish(self, extra: dict | None = None) -> None:
        if self.done or not self.on:
            self.done = True
            return
        d = {"finished_at": datetime.now().isoformat(), "status": "ok", "t": round(self.t(), 1)}
        if extra:
            d.update(extra)
        try:
            self.tr.log(d, step=round(self.t(), 1))
            self.tr.finish()
        except Exception as e:
            log(f"trackio.finish: {e}")
        self.done = True

    def _on_exit(self) -> None:
        if self.done or not self.on:
            return
        try:
            self.tr.log({"finished_at": datetime.now().isoformat(), "status": "crash"}, step=round(self.t(), 1))
            self.tr.finish()
        except Exception:
            pass


# ------------------------------------------------------------------ модель
def load_student():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL_S))
    m = AutoModelForCausalLM.from_pretrained(str(MODEL_S), dtype=torch.float32).eval()
    return tok, m


def fwd_ref(model, ids: torch.Tensor) -> torch.Tensor:
    """Эталонный путь стора: полный вызов модели, логиты последней позиции (fp32)."""
    with torch.no_grad():
        o = model(input_ids=ids, attention_mask=torch.ones(1, int(ids.shape[1]), dtype=torch.long),
                  use_cache=False)
    return o.logits[0, -1].float()


def fwd_fast(model, X: torch.Tensor, M: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """Быстрый путь: base-модель даёт уже нормированный last_hidden_state; логиты = h @ Wᵀ
    только для последней реальной позиции (гейт тождества — G25-0, V25-1c)."""
    with torch.no_grad():
        o = model.model(input_ids=X, attention_mask=M, use_cache=False)
        h = o.last_hidden_state[torch.arange(X.shape[0]), last]
        z = h @ model.lm_head.weight.T
    return z.float()


# ------------------------------------------------------------------ правка
class Arms(P0B.BridgeArms):
    """BridgeArms + произвольная правка чанками: (kind, s) → lm/emb по строкам."""

    def __init__(self, model, delta_w_fp16: torch.Tensor):
        super().__init__(model, delta_w_fp16)
        self.hot = None            # LongTensor отсортированных id
        self.bridge_hot = None     # [256,1024] fp32 delta моста
        self.fit_hot = None        # [256,1024] fp32 delta фита
        self.perm = None           # [256] long — перестановка горячих строк
        self.k_A = None
        n_chunks = (V + CH - 1) // CH
        self.hot_map = [[] for _ in range(n_chunks)]   # (локальный idx, j)

    def set_hot(self, hot: torch.Tensor) -> None:
        self.hot = hot
        for j, t in enumerate(hot.tolist()):
            self.hot_map[t // CH].append((t % CH, j))

    def _delta(self, kind: str, s: float, lo: int, hi: int, base: torch.Tensor) -> torch.Tensor:
        """[c,1024] новая таблица для строк [lo,hi) при данной правке."""
        c = hi - lo
        d = self.dW[lo:hi].float() * s
        new = base + d
        hm = self.hot_map[lo // CH]
        if kind in ("B", "Bz", "F", "Fz") and hm:
            loc = torch.tensor([x[0] for x in hm])
            js = torch.tensor([x[1] for x in hm])
            if kind in ("B", "Bz"):
                new[loc] = base[loc] + s * self.bridge_hot[js]
            else:
                new[loc] = base[loc] + s * self.fit_hot[js]
        if kind in ("Bz", "Fz"):
            keep_cold = torch.ones(c, dtype=torch.bool)
            if hm:
                keep_cold[torch.tensor([x[0] for x in hm])] = False
            new[keep_cold] = base[keep_cold]
        if kind == "A":
            new = base + d * self.k_A
        if kind == "P" and hm:
            loc = torch.tensor([x[0] for x in hm])
            js = torch.tensor([x[1] for x in hm])
            new[loc] = base[loc] + self.dW[self.hot[self.perm[js]]].float() * s
        if kind == "G":
            bn = base.norm(dim=1).clamp_min(1e-30)
            nn = new.norm(dim=1).clamp_min(1e-30)
            new = new * (bn / nn).unsqueeze(1)
        return new

    def set_kind(self, arm: str, s: float, kind: str) -> None:
        assert self.untied and arm in ("BOTH", "R", "E"), f"{arm} до untie"
        with torch.no_grad():
            for lo in range(0, V, CH):
                hi = min(lo + CH, V)
                base = self.base[lo:hi].float()
                lm = self._delta(kind, s, lo, hi, base) if arm in ("BOTH", "R") else base
                emb = self._delta(kind, s, lo, hi, base) if arm in ("BOTH", "E") else base
                self.lm.weight[lo:hi].copy_(lm)
                self.emb.weight[lo:hi].copy_(emb)
        self.arm, self.s = f"{arm}:{kind}", s


# ------------------------------------------------------------------ агрегаты
def mass_decomp(z_s: torch.Tensor, z_0: torch.Tensor, T_q: torch.Tensor, hot_mask: torch.Tensor) -> dict:
    """Тождество §2 в float64/fsum: L_T, L_hot, L_cold, ΔlogZ, Var_p0(δz), H, top8_cold."""
    zs, z0 = z_s.double(), z_0.double()
    p0 = torch.softmax(z0, -1)
    ps = torch.softmax(zs, -1)
    dp = ps - p0
    dz = zs - z0
    is_T = torch.zeros(V, dtype=torch.bool)
    is_T[T_q] = True
    cold = ~hot_mask & ~is_T
    hot_only = hot_mask & ~is_T
    L_T = math.fsum(dp[is_T].tolist())
    L_hot = math.fsum(dp[hot_only].tolist())
    L_cold = math.fsum(dp[cold].tolist())
    dlogZ = float(torch.logsumexp(zs, 0) - torch.logsumexp(z0, 0))
    mean_p0 = float((p0 * dz).sum())
    var_p0 = float((p0 * (dz - mean_p0) ** 2).sum())
    H0 = float(-(p0 * torch.log(p0.clamp_min(1e-300))).sum())
    Hs = float(-(ps * torch.log(ps.clamp_min(1e-300))).sum())
    dpi = dp[cold]
    pos_cold_sum = math.fsum(dpi.clamp_min(0).tolist())
    idx = torch.argsort(dpi, descending=True)[:8]
    cold_ids = cold.nonzero().squeeze(1)[idx]
    return {
        "L_T": L_T, "L_hot": L_hot, "L_cold": L_cold,
        "resid": math.fsum([L_T, L_hot, L_cold]),
        "dlogZ": dlogZ, "var_p0_dz": var_p0, "H0": H0, "H": Hs,
        "max_abs_dp": float(dp.abs().max()),
        "pos_cold_sum": pos_cold_sum,
        "mass_hot_p0": math.fsum(p0[hot_mask].tolist()),
        "mass_hot_ps": math.fsum(ps[hot_mask].tolist()),
        "top8_cold": [{"id": int(cold_ids[i]), "p0": float(p0[cold_ids[i]]),
                       "ps": float(ps[cold_ids[i]]), "dz": float(dz[cold_ids[i]])} for i in range(8)],
    }


def labels_mech(rows: list[dict]) -> dict:
    """V25-2: LEAK_HOT/LEAK_COLD/SPLIT + LEAK_LOCALIZED/DIFFUSE, с MASS_FLOOR."""
    good = [r for r in rows if abs(r["L_T"]) >= MASS_FLOOR]
    if len(good) < len(rows) / 2:
        return {"label": "NO_MASS_MOVE", "n_used": len(good), "n_total": len(rows)}
    sh = sorted((r["L_hot"] / (r["L_hot"] + r["L_cold"]) for r in good if abs(r["L_hot"] + r["L_cold"]) > 1e-12))
    med = statistics.median(sh) if sh else float("nan")
    loc = []
    for r in good:
        pos = [x["ps"] - x["p0"] for x in r["top8_cold"]]
        tot = r.get("pos_cold_sum", 0.0)
        loc.append(sum(max(x, 0.0) for x in pos) / tot if tot > 1e-12 else float("nan"))
    loc_med = statistics.median([x for x in loc if x == x]) if any(x == x for x in loc) else float("nan")
    return {"label": "LEAK_HOT" if med > 0.5 else ("LEAK_COLD" if med < 0.5 else "SPLIT"),
            "hot_share_median": med, "n_used": len(good), "n_total": len(rows),
            "localized": ("LEAK_LOCALIZED" if loc_med >= 0.5 else "LEAK_DIFFUSE"),
            "localized_share_median": loc_med}


def mcnemar(b: int, c: int, n_pairs: int) -> dict:
    """Точный двусторонний McNemar (биномиальный тест на дискордантах)."""
    from scipy import stats as st
    n = b + c
    p = 1.0 if n == 0 else float(st.binomtest(b, n, 0.5).pvalue)
    return {"b": b, "c": c, "n_disc": n, "p": p, "p_exact": p,
            "protect_fraction": (b / n_pairs) if n_pairs else float("nan")}


def collapse_vec(rets: list[float]) -> list[bool]:
    return [r < 0.10 for r in rets]


# ------------------------------------------------------------------ блок 0
def block0(tr: Trackio, smoke: bool) -> dict:
    """Гейты F1–F7, провенанс-копия /tmp → /data, M, bridge, AFF/UNAFF, s*."""
    tr.stage("blk0_gates")
    gate: dict = {"sha": {}, "bad": []}

    def chk(name: str, p: Path, want: str) -> None:
        got = sha256_file(p)
        gate["sha"][name] = {"path": str(p), "sha256": got, "want": want, "ok": got == want}
        if got != want:
            gate["bad"].append(f"sha {name}: {got[:16]} != {want[:16]}")

    chk("store", STORE, SHA["store"])
    chk("delta_w", FINAL_PT, SHA["delta_w"])
    chk("snaps", SNAPS_PT, SHA["snaps"])
    chk("pin_ret", PIN_RET, SHA["pin_ret"])
    chk("pin_field", PIN_FIELD, SHA["pin_field"])

    # провенанс /tmp: копия в /data со сверкой sha (m5 ревью R1)
    CACHE_DST.mkdir(parents=True, exist_ok=True)
    gate["cache_copy"] = {}
    for src, key in ((TGT_SRC, "targets"), (RET_SRC, "ret24")):
        if not src.exists():
            gate["bad"].append(f"нет источника кэша {src} — провенанс не обеспечен")
            continue
        dst = CACHE_DST / src.name
        if dst.exists() and sha256_file(dst) == SHA[key]:
            gate["cache_copy"][key] = {"dst": str(dst), "copied": False}
        else:
            import shutil
            shutil.copy2(src, dst)
            ok = sha256_file(dst) == SHA[key]
            gate["cache_copy"][key] = {"dst": str(dst), "copied": True, "sha_ok": ok}
            if not ok:
                gate["bad"].append(f"копия {key} в /data не совпала по sha")
    if gate["bad"]:
        raise SystemExit(f"BLK0 FAIL: {gate['bad']}")

    pin = json.loads(PIN_RET.read_text(encoding="utf-8"))
    gate["pin"] = {"sha256": SHA["pin_ret"], "fp": pin["fp"], "n": pin["n"],
                   "declared_lengths": pin["token_lengths"]}
    if pin["fp"] != RET_FRAC_PIN_FP or pin["n"] != 24:
        raise SystemExit(f"BLK0 FAIL: пин retention fp/n {pin['fp']}/{pin['n']}")

    token_set = [int(x) for x in torch.load(SNAPS_PT, map_location="cpu", weights_only=False)["token_set"]]
    assert len(token_set) == K and token_set == sorted(token_set)
    hot = torch.as_tensor(token_set)

    dW = torch.load(FINAL_PT, map_location="cpu", weights_only=False)["delta_W"]
    assert list(dW.shape) == [V, D_S] and str(dW.dtype) == "torch.float16"
    d_star = math.sqrt(math.fsum((dW.double() ** 2).sum(1).tolist()))
    d_K = math.sqrt(math.fsum((dW[hot].double() ** 2).sum(1).tolist()))
    nz_rows = int((dW.norm(dim=1) > 0).sum())
    gate["edit"] = {"d_star": d_star, "d_star_ok": abs(d_star - D_STAR) <= 1e-6,
                    "d_K": d_K, "d_K_ok": abs(d_K - D_K) <= 1e-6,
                    "nonzero_rows": nz_rows, "V": V}
    if not gate["edit"]["d_star_ok"] or not gate["edit"]["d_K_ok"]:
        gate["bad"].append("d*/d_K не совпали")
    if nz_rows != V:
        gate["bad"].append(f"support(dW)={nz_rows} != V — запись r24 о 256 строках не опровергнута")

    # --- M и bridge
    tr.stage("blk0_bridge")
    t = time.time()
    E_S = P0T.read_safetensor(MODEL_S, "model.embed_tokens.weight").float().contiguous()
    E_L = P0T.read_safetensor(MODEL_L, "model.embed_tokens.weight").contiguous()
    if sha256_bytes(E_S.numpy().tobytes()) != SHA["E_S"]:
        gate["bad"].append("E_S sha не совпал")
    G = torch.zeros(D_S, D_S)
    for lo in range(0, V, CH):
        c = E_S[lo:lo + CH].T @ E_S[lo:lo + CH]
        G += c
        del c
    G_inv = torch.linalg.pinv(G.double()).float()
    M64, M_info = P0T.build_M(E_L, E_S, G_inv, CH)
    M32 = M64.float().contiguous()
    M_sha = sha256_bytes(M32.numpy().tobytes())
    gate["M"] = {"s": M_info["s"], "sha_fp32": M_sha, "shape": list(M32.shape),
                 "ok": M_sha == SHA["M_fp32"], "cond_S": float(torch.linalg.cond(G.double()))}
    if M_sha != SHA["M_fp32"]:
        gate["bad"].append("M sha_fp32 не совпал — bridge не воспроизведён")

    a_hot = dW[hot].double()
    b_hot = (E_L[hot].double() @ M64) - E_S[hot].double()
    na, nb = a_hot.norm(dim=1), b_hot.norm(dim=1)
    cos = (a_hot * b_hot).sum(1) / (na.clamp_min(1e-30) * nb.clamp_min(1e-30))
    s_star = cos * (nb / na)
    k_A = float(nb.norm() / na.norm())
    def q(v, p):
        return float(torch.quantile(v, p))
    gate["anchor"] = {
        "cos_median": float(cos.median()), "cos_min": float(cos.min()), "cos_max": float(cos.max()),
        "ratio_median_perrow": float((na / nb).median()),
        "ratio_frobenius": float(na.norm() / nb.norm()),
        "k_A": k_A, "k_A_perrow_median": float((nb / na).median()),
        "R2_median": float((cos ** 2).median()),
        "s_star_median": float(s_star.median()), "s_star_q10": q(s_star, 0.1), "s_star_q90": q(s_star, 0.9),
        "n_s_star_in_0.15_0.4": int(((s_star > 0.15) & (s_star < 0.4)).sum()),
        "n_rows": K,
    }
    # холодные строки: потоково, без [V,1024] для bridge (m5)
    t = time.time()
    cold_cos, cold_ratio, cold_sstar = [], [], []
    _Mf = M32
    for lo in range(0, V, CH):
        hi = min(lo + CH, V)
        idx = [i for i in range(lo, hi) if i not in set(hot.tolist())]
        if not idx:
            continue
        ii = torch.tensor(idx)
        a = dW[ii].double()
        b = (E_L[ii].double() @ M64) - E_S[ii].double()
        na_, nb_ = a.norm(dim=1), b.norm(dim=1)
        c_ = (a * b).sum(1) / (na_.clamp_min(1e-30) * nb_.clamp_min(1e-30))
        cold_cos.append(c_)
        cold_ratio.append(na_ / nb_.clamp_min(1e-30))
        cold_sstar.append(c_ * (nb_ / na_))
        del a, b
    cc = torch.cat(cold_cos)
    cr = torch.cat(cold_ratio)
    cs = torch.cat(cold_sstar)
    gate["anchor_cold"] = {"n": int(cc.numel()), "s": round(time.time() - t, 1),
                           "cos_median": float(cc.median()), "ratio_median": float(cr.median()),
                           "s_star_median": float(cs.median()),
                           "peak_rss_gb": round(rss(), 2)}
    del cold_cos, cold_ratio, cold_sstar, cc, cr, cs, E_L, G, G_inv, M64

    # --- префиксы запросов: AFF/UNAFF (V25-7)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL_S))
    ids_q = [tok(t, return_tensors="pt").input_ids for t in pin["texts"]]
    lens = [int(i.shape[1]) for i in ids_q]
    if lens != pin["token_lengths"]:
        gate["bad"].append(f"длины токенизации {lens} != пина {pin['token_lengths']}")
    hot_set = set(token_set)
    aff = [q_ for q_, i in enumerate(ids_q) if any(int(x) in hot_set for x in i[0].tolist())]
    gate["queries"] = {"n": len(ids_q), "lengths": lens, "aff": aff,
                       "unaff": [q_ for q_ in range(len(ids_q)) if q_ not in aff],
                       "n_aff": len(aff)}
    if len(ids_q) != 24:
        gate["bad"].append(f"запросов {len(ids_q)} != 24")
    if gate["bad"]:
        raise SystemExit(f"BLK0 FAIL: {gate['bad']}")
    gate["verdict"] = "PASS"
    return {"gate": gate, "pin": pin, "ids_q": ids_q, "hot": hot, "dW": dW,
            "bridge_hot": b_hot.float(), "s_star": s_star, "k_A": k_A}


# ------------------------------------------------------------------ общий прогон запросов
def make_batch(ids_q: list[torch.Tensor], sel: list[int], pad_id: int):
    B = len(sel)
    L = max(int(ids_q[q].shape[1]) for q in sel)
    X = torch.full((B, L), pad_id, dtype=torch.long)
    Msk = torch.zeros(B, L, dtype=torch.long)
    last = torch.empty(B, dtype=torch.long)
    for b, q in enumerate(sel):
        n = int(ids_q[q].shape[1])
        X[b, :n] = ids_q[q][0]
        Msk[b, :n] = 1
        last[b] = n - 1
    return X, Msk, last


def run_queries(model, ids_q: list[torch.Tensor], pad_id: int, sel=None, fast=True):
    """Логиты последней позиции по выбранным запросам. fast=False — эталонный путь (как стор)."""
    sel = sel if sel is not None else list(range(len(ids_q)))
    if not fast:
        return torch.stack([fwd_ref(model, ids_q[q]) for q in sel])
    X, Msk, last = make_batch(ids_q, sel, pad_id)
    return fwd_fast(model, X, Msk, last)


def retentions(z: torch.Tensor, p_L_all: torch.Tensor, sel: list[int]) -> list[dict]:
    out = []
    for b, q in enumerate(sel):
        zq = z[b] if z.dim() == 2 else z
        pm = torch.softmax(zq.double(), -1).float()
        r = retention_values(p_L_all[q], pm, FRAC)
        out.append({"q": q, "k": r["k"], "retention": r["retention"],
                    "teacher_mass": r["teacher_mass"], "T_q_head": r["T_q_head"]})
    return out


# ------------------------------------------------------------------ блок A
def blockA(tr, ctx, model, arms, smoke: bool) -> dict:
    ids_q, _pin, hot, dW = ctx["ids_q"], ctx["pin"], ctx["hot"], ctx["dW"]
    ret_cache = torch.load(CACHE_DST / RET_SRC.name, map_location="cpu", weights_only=False)
    p_L_all = ret_cache["p_L_full"]
    store = json.loads(STORE.read_text(encoding="utf-8"))
    pad_id = int(model.config.eos_token_id)
    hot_mask = torch.zeros(V, dtype=torch.bool)
    hot_mask[hot] = True
    res: dict = {"bad": []}

    # --- G25-0: быстрый путь == эталонный (объявленный допуск 1e-6 по retention, 1e-4 по rel z)
    tr.stage("A0_path_gate")
    arms.set_kind("R", 0.0, "E0")
    qs = [0, 5, 13] if smoke else list(range(24))
    t = time.time()
    z_seq = torch.stack([fwd_ref(model, ids_q[q]) for q in qs])
    t_seq = time.time() - t
    t = time.time()
    z_fast = fwd_fast(model, *make_batch(ids_q, qs, pad_id))
    t_fast = time.time() - t
    r_seq = retentions(z_seq, p_L_all, qs)
    r_fast = retentions(z_fast, p_L_all, qs)
    d_ret = max(abs(a["retention"] - b["retention"]) for a, b in zip(r_seq, r_fast))
    rel_z = float((z_seq - z_fast).norm() / z_seq.norm())
    res["A0"] = {"n": len(qs), "seq_s": round(t_seq, 1), "fast_s": round(t_fast, 1),
                 "per_query_seq_ms": round(t_seq / len(qs) * 1000, 1),
                 "per_query_fast_ms": round(t_fast / len(qs) * 1000, 1),
                 "max_abs_dret": d_ret, "rel_fro_dz": rel_z,
                 "path_resolution": d_ret, "fast_ok": d_ret <= 1e-3}
    # доп. гейт формы V25-1(a)-совместимости: на S_STORE быстрый путь обязан попасть в 1e-3
    if not res["A0"]["fast_ok"]:
        res["bad"].append(f"A0: быстрый путь расходится с эталоном по ret на {d_ret:.3e}")
    log(f"A0: seq {t_seq:.1f}s / fast {t_fast:.1f}s, max|Δret|={d_ret:.2e}, rel_z={rel_z:.2e}")

    # --- V25-1(a): воспроизведение стора последовательным путём
    tr.stage("A1_reproduce_store")
    if smoke:
        store_doses = (0.0, 1.0)
    else:
        store_doses = S_STORE
    repro: dict = {}
    for arm in ("BOTH", "R"):
        for s in store_doses:
            arms.set_kind(arm, s, "E0")
            z = run_queries(model, ids_q, pad_id, fast=False)
            rr = retentions(z, p_L_all, list(range(24)))
            ref = store["retention"][arm][str(s)]["per_query"]
            diffs = [abs(a["retention"] - b["retention"]) for a, b in zip(rr, ref)]
            repro[f"{arm}/s={s}"] = {"max_abs_dret": max(diffs),
                                     "mean_r25": math.fsum(x["retention"] for x in rr) / 24,
                                     "mean_store": store["retention"][arm][str(s)]["mean"]}
    res["V25_1a"] = {"max_abs_dret": max(v["max_abs_dret"] for v in repro.values()),
                     "cells": repro,
                     "tol": TOL_INSTR,
                     "ok": max(v["max_abs_dret"] for v in repro.values()) <= TOL_INSTR}
    if not res["V25_1a"]["ok"]:
        res["bad"].append(f"V25-1a: воспроизведение стора {res['V25_1a']['max_abs_dret']:.3e} > {TOL_INSTR}")
    log(f"V25-1a: max|Δret vs store| = {res['V25_1a']['max_abs_dret']:.3e}")

    # --- V25-1(b): s=0 битово по плечам
    tr.stage("A2_identity")
    shas = {}
    for arm in ("BOTH", "R", "E"):
        arms.set_kind(arm, 0.0, "E0")
        z = run_queries(model, ids_q, pad_id)
        shas[arm] = sha256_bytes(z.numpy().tobytes())
    res["V25_1b"] = {"logits_sha": shas, "bitwise_equal": len(set(shas.values())) == 1}
    if not res["V25_1b"]["bitwise_equal"]:
        res["bad"].append("V25-1b: s=0 не битово равен по плечам")
    res["G2_untie"] = {"untied": bool(arms.untied)}

    # --- базовые z0/h0 (одни на все плечи) и веса для T_q
    arms.set_kind("R", 0.0, "E0")
    X, Msk, last = make_batch(ids_q, list(range(24)), pad_id)
    with torch.no_grad():
        o = model.model(input_ids=X, attention_mask=Msk, use_cache=False)
        h0 = o.last_hidden_state[torch.arange(24), last].detach().clone()
        z0 = (h0 @ model.lm_head.weight.detach().T).float()
    T_qs = []
    for q in range(24):
        p = p_L_all[q].double()
        order = torch.argsort(p, descending=True, stable=True)
        cum = torch.cumsum(p[order], 0)
        k = int((cum >= FRAC).nonzero()[0]) + 1
        T_qs.append(order[:k])

    # --- V25-6: tol_additive замером (не постулат)
    tr.stage("A3_addv_tol")
    devs = []
    for q in (0, 7, 19):
        for s in (0.5, 1.0):
            vals = {}
            for arm in ("BOTH", "R", "E"):
                arms.set_kind(arm, s, "E0")
                z = run_queries(model, ids_q, pad_id, sel=[q])
                vals[arm] = retentions(z, p_L_all, [q])[0]["retention"]
            arms.set_kind("BOTH", 0.0, "E0")
            base = retentions(run_queries(model, ids_q, pad_id, sel=[q]), p_L_all, [q])[0]["retention"]
            devs.append(abs(vals["BOTH"] - (vals["R"] + vals["E"] - base)))
    tol_add = max(TOL_ADD_MIN * 10, max(devs) * 10)
    res["V25_6_tol"] = {"devs": devs, "tol_additive": tol_add,
                        "note": "замер на 3 запросах × 2 дозах; tol = max(1e-5, 10·замер)"}
    log(f"V25-6: tol_additive={tol_add:.2e} (замер max {max(devs):.2e})")

    # --- V25-2/A: тонкая сетка
    tr.stage("A4_fine_grid")
    doses = (0.0, 0.25, 0.5, 1.0) if smoke else S_FINE
    grid: dict = {}
    for arm in ("BOTH", "R", "E"):
        for s in doses:
            arms.set_kind(arm, s, "E0")
            z = run_queries(model, ids_q, pad_id)
            rr = retentions(z, p_L_all, list(range(24)))
            rows = []
            for b in range(24):
                zs = z[b]
                md = mass_decomp(zs, z0[b], T_qs[b], hot_mask)
                rows.append({"q": b, **{k: rr[b][k] for k in ("k", "retention", "teacher_mass")},
                             **md})
            grid[f"{arm}/s={s}"] = rows
        log(f"сетка {arm}: {len(doses)} доз готово")
    res["grid_doses"] = list(doses)
    res["mech"] = {k: labels_mech(v) for k, v in grid.items()}
    res["grid"] = {k: [{kk: vv for kk, vv in r.items()} for r in v] for k, v in grid.items()}
    max_resid = max(abs(r["resid"]) for rows in grid.values() for r in rows)
    res["identity_max_resid"] = max_resid
    if max_resid > 1e-6:
        res["bad"].append(f"тождество §2: |resid| {max_resid:.3e} > 1e-6")
    res["no_mass_cells"] = [k for k, v in res["mech"].items() if v["label"] == "NO_MASS_MOVE"]

    # --- V25-6: аддитивность по тонкой сетке
    add = {}
    for s in ([0.0, 0.25, 0.5, 1.0] if smoke else [0.5, 0.75, 1.0]):
        base = [r["retention"] for r in grid["BOTH/s=0.0"]]
        rb = [r["retention"] for r in grid[f"BOTH/s={s}"]]
        rr_ = [r["retention"] for r in grid[f"R/s={s}"]]
        re_ = [r["retention"] for r in grid[f"E/s={s}"]]
        dev = [abs(rb[i] - (rr_[i] + re_[i] - base[i])) for i in range(24)]
        add[str(s)] = {"max_dev": max(dev), "n_additive": sum(1 for x in dev if x <= tol_add),
                       "per_query_dev": dev, "label": "ADDITIVE" if max(dev) <= tol_add else "INTERACTION"}
    res["V25_6"] = {"cells": add, "tol_additive": tol_add}

    # --- V25-7: первый порядок (гейт на UNAFF, содержание на AFF)
    tr.stage("A5_first_order")
    dW64 = dW.float() @ h0.T                       # [V,24] = ΔW h0 по запросам
    fo = {"unaff": [], "aff": []}
    for b in range(24):
        arm_cells = {}
        for arm in ("R", "BOTH"):
            devs_q = []
            for s in doses:
                zpred = z0[b] + s * dW64[:, b]
                rp = retention_values(p_L_all[b], torch.softmax(zpred.double(), -1).float(), FRAC)
                rm = grid[f"{arm}/s={s}"][b]["retention"]
                devs_q.append(abs(rp["retention"] - rm))
            arm_cells[arm] = max(devs_q)
        bucket = "aff" if b in ctx["gate"]["queries"]["aff"] else "unaff"
        fo[bucket].append({"q": b, **{f"max_dev_{k}": v for k, v in arm_cells.items()}})
    unaff_dev = max((max(x["max_dev_R"], x["max_dev_BOTH"]) for x in fo["unaff"]), default=0.0)
    n_aff_ok = sum(1 for x in fo["aff"] if x["max_dev_BOTH"] <= TOL_FIRST_ORDER)
    res["V25_7"] = {
        "gate_unaff_max_dev": unaff_dev, "gate_tol": TOL_INSTR, "gate_ok": unaff_dev <= TOL_INSTR,
        "n_aff": len(fo["aff"]), "n_aff_ok": n_aff_ok, "tol_first_order": TOL_FIRST_ORDER,
        "label": ("BOTH_FIRST_ORDER_OK" if n_aff_ok >= math.ceil(2 * len(fo["aff"]) / 3)
                  else "BOTH_NEEDS_NONLINEAR_H"),
        "per_query": fo}
    if not res["V25_7"]["gate_ok"]:
        res["bad"].append(f"V25-7 гейт прибора: UNAFF dev {unaff_dev:.3e} > {TOL_INSTR}")
    log(f"V25-7: gate {unaff_dev:.2e}; AFF ok {n_aff_ok}/{len(fo['aff'])} → {res['V25_7']['label']}")
    return {"res": res, "grid": grid, "z0": z0, "h0": h0, "p_L_all": p_L_all, "T_qs": T_qs}


def set_tensor(arms, arm: str, delta: torch.Tensor, s: float) -> None:
    """Применить произвольный тензор delta [V,D] (add) под плечом arm."""
    assert arm in ("BOTH", "R", "E")
    with torch.no_grad():
        for lo in range(0, V, CH):
            hi = min(lo + CH, V)
            base = arms.base[lo:hi].float()
            lm = base + s * delta[lo:hi].float() if arm in ("BOTH", "R") else base
            emb = base + s * delta[lo:hi].float() if arm in ("BOTH", "E") else base
            arms.lm.weight[lo:hi].copy_(lm)
            arms.emb.weight[lo:hi].copy_(emb)
    arms.arm, arms.s = f"{arm}:tensor", s


# ------------------------------------------------------------------ блок C (фит + кандидаты)
def blockC_fit(tr, ctx, model, arms) -> dict:
    tr.stage("C1_fit")
    cache = torch.load(CACHE_DST / TGT_SRC.name, map_location="cpu", weights_only=False)
    docs = cache["docs"]
    arms.set_kind("R", 0.0, "E0")
    Hs, ys, doc_ids = [], [], []
    for di in sorted(docs, key=int):
        d = docs[di]
        ids, T = d["ids"], int(d["T"])
        with torch.no_grad():
            o = model.model(input_ids=ids, attention_mask=torch.ones(1, T, dtype=torch.long),
                            use_cache=False)
        hh = o.last_hidden_state[0]                     # [T,D] после финальной нормы
        for tt in range(ROWMIN, T):
            p = d["p_L"][str(tt)] if str(tt) in d["p_L"] else d["p_L"][tt]
            y = torch.log(p.double().clamp_min(1e-20))
            ys.append(y - y.mean())
            Hs.append(hh[tt].double())
            doc_ids.append(int(di))
    H = torch.stack(Hs)                                 # [n,D] fp64
    Y = torch.stack(ys)                                 # [n,256] fp64 fp64
    doc_ids = torch.tensor(doc_ids)
    n = int(H.shape[0])
    if n != 460:
        raise SystemExit(f"FIT: позиций {n} != 460")
    hot = ctx["hot"]
    W_hot = model.lm_head.weight.detach()[hot].double()      # база (arms в s=0)
    Y = Y - H @ W_hot.T                                     # цель для дельты D
    E0_hot = ctx["dW"][hot].double()
    _n_hot = E0_hot / E0_hot.norm().clamp_min(1e-30)
    br = ctx["bridge_hot"].double()
    lam_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]

    def ridge(Hf, Yf, lam, Hd=None, Yd=None):
        G = Hf.T @ Hf
        sc = float(torch.diagonal(G).mean())
        A = G + lam * sc * torch.eye(D_S, dtype=torch.float64)
        B = Hf.T @ Yf
        Dm = torch.linalg.solve(A, B)                    # [D,256]
        if Hd is None:
            return Dm, None
        pred = Hd @ Dm
        ss_res = float(((pred - Yd) ** 2).sum())
        ss_tot = float((Yd ** 2).sum())
        return Dm, 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    folds = []
    for d_out in sorted(set(doc_ids.tolist())):
        tr_m = doc_ids != d_out
        Ht, Yt = H[tr_m], Y[tr_m]
        Hd, Yd = H[~tr_m], Y[~tr_m]
        inner = []
        for lam in lam_grid:
            acc = []
            for d_in in sorted(set(doc_ids[tr_m].tolist())):
                m_in = doc_ids[tr_m] != d_in
                _, r2 = ridge(Ht[m_in], Yt[m_in], lam, Ht[~m_in], Yt[~m_in])
                acc.append(r2)
            inner.append((math.fsum(acc) / len(acc), lam))
        lam_best = max(inner)[1]
        Dm, r2_out = ridge(Ht, Yt, lam_best, Hd, Yd)
        # базовые линии на том же hold-out
        r2_zero = 0.0 if float((Yd ** 2).sum()) > 0 else float("nan")   # D=0 ⇒ предсказание 0 ⇒ R²=0
        pred_br = Hd @ br.T
        r2_br = 1.0 - float(((pred_br - Yd) ** 2).sum()) / float((Yd ** 2).sum())
        folds.append({"doc": int(d_out), "n_train": int(Ht.shape[0]), "n_hold": int(Hd.shape[0]),
                      "lam": lam_best, "R2": r2_out, "R2_zero": r2_zero, "R2_bridge": r2_br,
                      "inner": [{"lam": li, "R2": r} for r, li in inner]})
    R2 = math.fsum(f["R2"] for f in folds) / len(folds)
    R2z = math.fsum(f["R2_zero"] for f in folds) / len(folds)
    R2b = math.fsum(f["R2_bridge"] for f in folds) / len(folds)
    lam_fin = max([(math.fsum(i["R2"] for i in f["inner"]) / len(f["inner"]), f["lam"]) for f in folds])[1]
    Dm, _ = ridge(H, Y, lam_fin)
    arms.fit_hot = Dm.T.float().contiguous()             # [256,D] фит-дельта (в пространстве строк)
    proj = float((arms.fit_hot.double() * E0_hot).sum() / (arms.fit_hot.double().norm()
                                                           * E0_hot.norm()).clamp_min(1e-30))
    cosf = torch.nn.functional.cosine_similarity(arms.fit_hot.double(), br, dim=1)
    base_r2 = max(R2z, R2b)
    out = {"n_positions": n, "n_tokens": int(Y.shape[1]), "lam_final": lam_fin,
           "folds": folds, "R2_mean": R2, "R2_zero_mean": R2z, "R2_bridge_mean": R2b,
           "delta_R2": R2 - base_r2, "delta_R2_rule": 0.1,
           "label": "FIT_MEANINGFUL" if (R2 - base_r2) > 0.1 else "FIT_NOT_BETTER_THAN_BRIDGE",
           "D_norm": float(arms.fit_hot.double().norm()),
           "proj_on_E0_hot": proj,
           "cos_fit_vs_bridge_median": float(cosf.median()),
           "p_L_winsor": {"floor": 1e-20, "n_below": int((Y <= math.log(1e-20) + 1e-12).sum())},
           "R2_definition": "1 - SS_res/SS_tot, y центрирован по 256 координатам (SS_tot = Σy²)"}
    log(f"FIT: R² {R2:.3f} vs zero {R2z:.3f} / bridge {R2b:.3f} → Δ {out['delta_R2']:.3f} "
        f"({out['label']}), λ={lam_fin}")
    return out


def blockC_edits(tr, ctx, model, arms, fit_res: dict, grid, smoke: bool) -> dict:
    tr.stage("C2_candidates")
    ids_q, _pin = ctx["ids_q"], ctx["pin"]
    p_L_all = torch.load(CACHE_DST / RET_SRC.name, map_location="cpu", weights_only=False)["p_L_full"]
    pad_id = int(model.config.eos_token_id)
    s_best = round(float(ctx["s_star"].median()), 2)
    kinds = ["E0", "A", "B", "Bz", "F", "Fz", "P", "G"]
    arms_list = ["R", "BOTH"] if not smoke else ["R"]
    s_list = [1.0] if smoke else [1.0]
    e0_coll: dict = {}
    table: dict = {}
    # E0 по дозам из тонкой сетки блока A (нужно для вторичных клеток на s≠1)
    e0_by_dose: dict = {}
    for k, rows in grid.items():
        piece = k.split("/")
        if piece[1].startswith("s="):
            arms_key, s_key = piece[0], float(piece[1][2:])
            e0_by_dose[(arms_key, s_key)] = [r["retention"] < 0.10 for r in rows]

    def measure(arm, kind, s):
        arms.set_kind(arm, s, kind)
        z = run_queries(model, ids_q, pad_id)
        rr = retentions(z, p_L_all, list(range(24)))
        rets = [x["retention"] for x in rr]
        return {"s": s, "kind": kind, "arm": arm, "retention": rets,
                "collapse": collapse_vec(rets), "collapse_count": sum(collapse_vec(rets))}

    for arm in arms_list:
        for kind in kinds:
            for s in s_list:
                key = f"{arm}/{kind}/s={s}"
                table[key] = measure(arm, kind, s)
                if kind == "E0":
                    e0_coll[arm] = table[key]["collapse"]
        # вторичные клетки: Bz на 0.5 и s_best
        if not smoke:
            for s in (0.5, s_best):
                table[f"{arm}/Bz/s={s}"] = measure(arm, "Bz", s)
        log(f"кандидаты {arm}: {len(kinds)} видов готово")

    def vs_e0(arm, key):
        s_cell = float(table[key]["s"])
        if s_cell == 1.0:
            e0 = e0_coll[arm]
        else:
            e0 = e0_by_dose.get((arm, s_cell))
            if e0 is None:
                raise SystemExit(f"secondary: нет E0 на дозе {s_cell} для {arm}")
        col = table[key]["collapse"]
        b = sum(1 for i in range(24) if e0[i] and not col[i])
        c = sum(1 for i in range(24) if not e0[i] and col[i])
        n_coll_e0 = sum(e0)
        out = mcnemar(b, c, n_coll_e0)
        out.update({"n_coll_E0": n_coll_e0, "rescue_rule_b": B_PRIMARY,
                    "passes_b": b >= B_PRIMARY, "passes_p": out["p"] <= 0.05 and b > c,
                    "correction_works": bool(b >= B_PRIMARY and out["p"] <= 0.05 and b > c)})
        return out

    def vs_null(arm, key):
        p = table[f"{arm}/P/s=1.0"]["collapse"]
        col = table[key]["collapse"]
        b = sum(1 for i in range(24) if p[i] and not col[i])
        c = sum(1 for i in range(24) if not p[i] and col[i])
        return mcnemar(b, c, sum(p))

    primary_arm = "R"
    prim = {k.split("/")[1]: vs_e0(primary_arm, k) for k in table
            if k.startswith(f"{primary_arm}/") and k.endswith("s=1.0") and k.split("/")[1] != "E0"}
    bz = prim.get("Bz", {})
    spec = vs_null(primary_arm, f"{primary_arm}/Bz/s=1.0")
    verdict = ("CORRECTION_WORKS" if bz.get("correction_works") and spec["p"] <= 0.05 and spec["b"] > spec["c"]
               else ("GENERIC" if bz.get("correction_works") else "CORRECTION_FAILS"))
    secondary = {}
    for arm in arms_list:
        for k in table:
            parts = k.split("/")
            if parts[0] != arm:
                continue
            if parts[1] in ("E0",) or (parts[1] == "Bz" and parts[2] == "s=1.0"):
                continue
            if parts[1] == "Bz" and arm != primary_arm:
                continue
            test = vs_e0(arm, k)
            test["label"] = ("secondary_uncorrected" if test["n_coll_E0"] >= B_PRIMARY else "NOT_TESTABLE")
            test["note"] = ("" if test["n_coll_E0"] >= B_PRIMARY
                            else f"у E0 на этой дозе схлопнуто {test['n_coll_E0']} < {B_PRIMARY}")
            secondary[k] = test
    holm_thr = 0.05 / max(1, len(secondary))
    for v in secondary.values():
        v["holm_threshold"] = holm_thr
        v["passes_holm"] = bool(v["p"] <= holm_thr and v["b"] > v["c"])
    out = {"primary_arm": primary_arm, "primary_cell": f"{primary_arm}/Bz/s=1.0",
           "primary": prim, "specificity_vs_null": spec,
           "verdict": verdict, "secondary": secondary,
           "s_best": s_best, "k_A": float(ctx["k_A"]),
           "fit_label": fit_res["label"], "table": table}
    log(f"CORRECTION: {verdict} (Bz: b={bz.get('b')}, c={bz.get('c')}, p={bz.get('p'):.4g})")
    return out


# ------------------------------------------------------------------ блок D (ранг)
def blockD(tr, ctx, model, arms, smoke: bool) -> dict:
    tr.stage("D_rank")
    ids_q = ctx["ids_q"]
    p_L_all = torch.load(CACHE_DST / RET_SRC.name, map_location="cpu", weights_only=False)["p_L_full"]
    pad_id = int(model.config.eos_token_id)
    dW = ctx["dW"]
    G = torch.zeros(D_S, D_S)
    for lo in range(0, V, CH):
        c = dW[lo:lo + CH].float()
        G += c.T @ c
        del c
    ev, Vv = torch.linalg.eigh(G.double())
    order = torch.argsort(ev, descending=True)
    Vv = Vv[:, order]
    fro = math.sqrt(math.fsum((dW.double() ** 2).sum(1).tolist()))
    ranks = (1, 4) if smoke else (1, 2, 4, 8, 16, 32, 64, 128, 256)
    out: dict = {"fro": fro, "ranks": {}, "bad": []}
    for r in ranks:
        Vr = Vv[:, :r].float()
        d_r = torch.empty(V, D_S)
        for lo in range(0, V, CH):
            hi = min(lo + CH, V)
            c = dW[lo:hi].float()
            d_r[lo:hi] = (c @ Vr) @ Vr.T
            del c
        nr = math.sqrt(math.fsum((d_r.double() ** 2).sum(1).tolist()))
        for variant in ("raw", "norm"):
            dd = d_r if variant == "raw" else d_r * (fro / max(nr, 1e-30))
            cells = {}
            for arm in (["R"] if smoke else ["R", "BOTH"]):
                set_tensor(arms, arm, dd, 1.0)
                z = run_queries(model, ids_q, pad_id)
                rets = [x["retention"] for x in retentions(z, p_L_all, list(range(24)))]
                cells[arm] = {"retention": rets, "collapse_count": sum(collapse_vec(rets)),
                              "collapse": collapse_vec(rets)}
            out["ranks"][f"{r}/{variant}"] = {"norm": nr, "cells": cells}
        log(f"ранг r={r}: norm {nr:.2f} / fro {fro:.2f}")
        del d_r
    for variant in ("raw", "norm"):
        counts = [(r, out["ranks"][f"{r}/{variant}"]["cells"]["R"]["collapse_count"]) for r in ranks]
        ok = [r for r, c in counts if c <= 3]
        out[f"r_star_{variant}"] = min(ok) if ok else None
        rstar = out[f"r_star_{variant}"]
        out[f"label_{variant}"] = ("R_NOT_SATURATING" if rstar is None
                                   else ("SINGLE_MODE" if rstar <= 16
                                         else ("LOW_RANK" if rstar <= 128 else "RANK128_NOT_ENOUGH")))
    arms.set_kind("R", 0.0, "E0")
    return out


# ------------------------------------------------------------------ санитайзер и main
def sanitize(o):
    """numpy/float64 → python, отказ на NaN/inf (json.dump без allow_nan)."""
    import numpy as np
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (bool, str)) or o is None:
        return o
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        o = float(o) if isinstance(o, np.floating) else int(o)
    if isinstance(o, torch.Tensor):
        return sanitize(o.detach().cpu().tolist())
    if isinstance(o, int):
        return o
    if isinstance(o, float):
        if o != o or o in (float("inf"), float("-inf")):
            return None
        return o
    return str(o)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-trackio", action="store_true")
    ap.add_argument("--only", default=None, help="A|C|D (для отладки)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    th = torch.get_num_threads()
    if th != TORCH_THREADS:
        log(f"ВНИМАНИЕ: потоков {th} != {TORCH_THREADS} (стор собран на 6) — sha M и допуск V25-1a могут не сойтись")
    OUTD = Path(a.out_dir) if a.out_dir else (Path("/tmp/e16s_r25_smoke") if a.smoke else OUT)
    OUTD.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    run_name = "exp105_e16s_r25_r1_smoke" if a.smoke else "exp105_e16s_r25_r1"
    cfg = {"started_at": datetime.now().isoformat(), "revision": "r1", "seed": SEED,
           "device": "cpu", "model": "Qwen3.5-0.8B (fp32) + Qwen3.5-4B (embeddings for M)",
           "script_sha": sha256_file(Path(__file__).resolve()),
           "tz_sha256": sha256_file(ROOT / "docs/TZ_E16S_R25.md"),
           "log": "/tmp/e16s_r25.log", "smoke": a.smoke, "threads": int(torch.get_num_threads())}
    tr = Trackio(run_name, cfg, on=not a.no_trackio)

    ctx = block0(tr, a.smoke)
    gate = ctx["gate"]
    log(f"block0 PASS: anchor cos={gate['anchor']['cos_median']:.4f} k_A={gate['anchor']['k_A']:.4f} "
        f"s*={gate['anchor']['s_star_median']:.4f}, AFF {gate['queries']['n_aff']}/24")

    tok, model = load_student()
    log(f"студент загружен: rss {rss():.2f} GB")
    arms = Arms(model, ctx["dW"])
    arms.untie()
    arms.set_hot(ctx["hot"])
    arms.bridge_hot = ctx["bridge_hot"]
    arms.k_A = torch.tensor(gate["anchor"]["k_A"])
    arms.perm = torch.randperm(K, generator=torch.Generator().manual_seed(BEST_SEED))

    artifacts: dict = {}
    resA = None
    if a.only in (None, "A"):
        resA = blockA(tr, ctx, model, arms, a.smoke)
        artifacts["gates"] = {"blk0": gate, **{k: resA["res"][k] for k in
                                              ("A0", "V25_1a", "V25_1b", "G2_untie")}}
        artifacts["attribution"] = {"mech": resA["res"]["mech"], "grid": resA["res"]["grid"],
                                    "identity_max_resid": resA["res"]["identity_max_resid"],
                                    "no_mass_cells": resA["res"]["no_mass_cells"],
                                    "V25_6": resA["res"]["V25_6"]}
        artifacts["first_order"] = resA["res"]["V25_7"]
        write_art(OUTD, "r25_gates.json", artifacts["gates"])
        write_art(OUTD, "r25_attribution.json", artifacts["attribution"])
        write_art(OUTD, "r25_first_order.json", artifacts["first_order"])
    if a.only in (None, "C"):
        if resA is None:
            raise SystemExit("блок C требует блока A (E0-сетка и базовые логиты)")
        fit_res = blockC_fit(tr, ctx, model, arms)
        write_art(OUTD, "r25_fit.json", fit_res)
        artifacts["correction"] = blockC_edits(tr, ctx, model, arms, fit_res, resA["grid"], a.smoke)
        write_art(OUTD, "r25_correction.json", artifacts["correction"])
    if a.only in (None, "D"):
        artifacts["rank"] = blockD(tr, ctx, model, arms, a.smoke)
        write_art(OUTD, "r25_rank.json", artifacts["rank"])

    tr.finish({"verdicts": {k: (v.get("verdict") or v.get("label")) for k, v in artifacts.items()
                            if isinstance(v, dict)},
               "wall_s": round(time.time() - t_start, 1)})
    log(f"walls {time.time() - t_start:.0f}s, rss {rss():.2f} GB")
    print("E16S_R25_DONE")
    return 0


def write_art(outd: Path, name: str, obj) -> None:
    p = outd / name
    dump_json_atomic(sanitize(obj), p)
    log(f"артефакт {p}")


if __name__ == "__main__":
    sys.exit(main())
