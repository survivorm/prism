#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16S SB1 — САМ-МОСТ: восстановима ли поверхность readout строковой правкой, если
«чужая» модель — та же модель в квантованном виде (мост квантованная <-> полная).

ТЗ: docs/TZ_E16S_SB1.md — единственный источник правил (пороги, метрики, метки).

Отличие от r25: там пара 0.8B vs 4B — разные размерности (1024/2560), разная глубина (24/32),
разный базис. Здесь размерность и базис ОДНИ, оракул известен по смыслу, деградация
однопараметрическая: биты фейк-квантования всей модели.

Оси:
  A. лестница: b in BITS (симметричный RTN, группа GROUP); поведение против полной fp32-модели F
     на поле из 8 доков (460 позиций).
  B. разложение: total = kl(h_Q,E_Q) | hidden_only = kl(h_Q,E_F) | readout_only = kl(h_F,E_Q) —
     отделяет вклад дрейфа скрытых от порчи строк readout.
  C. кандидаты — правка ТОЛЬКО readout (h_Q общий, лишних проходов нет):
       Q     квантованные строки (база)
       EF    строки полной точности без подгонки («наивный сам-мост»)
       emb   A = argmin ||E_F - E_Q A|| по НЕцентрированным эмбеддингам (рецепт репо),
             строки = A^T e_F
       hid   A = argmin ||H_F - H_Q A|| (гребень, lam по LOO-по-докам), строки = A^T e_F
       fit   поведенческий гребень z_F на h_Q для строк R (топ-20 поля) + bias
       fit0  то же без intercept/bias (только строки)
  D. потолок и шум: R^2 поведенческого фита LOO, cos(fit-строки, e_F) = шумовая полка
     поведенческой привязки ВНУТРИ одной модели (масштаб для кросс-числа cos 0.447).

Маркер: E16S_SB1_DONE (в конце stdout).
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import gc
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

from tools.artifact_io import dump_json_atomic  # noqa: E402

MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
PIN_FIELD = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json"
PIN_FIELD_SHA = "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4"
PIN_FIELD_FP = "b786760ba3d93547"
T_D = [64, 64, 42, 64, 64, 64, 50, 64]
N_POS = 460
OUT = ROOT / "results/E16s"
LOG_REL = "logs/e16s_sb1.log"

BITS = (8, 6, 4, 3, 2)
SMOKE_BITS = (8, 4)
GROUP = 128
ROWMIN = 2
TOPN = 20                  # строк для поведенческого фита: union(top-20) по позициям поля
LAM_GRID_FIT = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
LAM_GRID_HID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
TORCH_THREADS = 6                 # = OMP_NUM_THREADS из run_one.sh (без переподписки)
SEED = 42
CH = 64                    # позиций в чанке при матмуле на словарь / softmax
GATE_FAST = 1e-5           # отн. расхождение быстрого пути с полным вызовом модели
GATE_DET = 1e-6            # повторный проход F
# пороги «поведение ощутимо поехало» — предзарегистрированы в ТЗ (не подбираются по данным)
SLIDE_TOP1 = 0.95
SLIDE_KL = 0.01
RESCUE_FULL = 0.90
RESCUE_PARTIAL = 0.50
HEADROOM_SMALL = 0.50      # если hidden_only даёт > 50% потерь, readout-мост ограничен физически


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rss() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def san(o):
    """json-безопасная запись: NaN/inf -> None (allow_nan=False), numpy-скаляры -> python."""
    if isinstance(o, dict):
        return {str(k): san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [san(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if isinstance(o, (int,)):
        return int(o)
    try:
        f = float(o)
    except (TypeError, ValueError):
        return str(o)
    return f if math.isfinite(f) else None


class Trackio:
    """trackio по AGENTS: step = wall-секунды, stage-точки, crash-финиш в atexit."""

    def __init__(self, name: str, cfg: dict, on: bool = True):
        self.on = on
        self.tr = None
        self.t0 = time.time()
        self.done = False
        if not on:
            return
        try:
            import trackio
            os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
            self.tr = trackio.init(project="prism", name=name, group="E16s", config=cfg)
        except Exception as e:
            log(f"trackio: недоступен ({e}) — прогон без тайм-меток")
            self.on = False
        atexit.register(self._on_exit)

    def t(self) -> float:
        return time.time() - self.t0

    def stage(self, name: str) -> None:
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
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    m = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    return tok, m


def load_field(tok):
    pin = json.loads(PIN_FIELD.read_text(encoding="utf-8"))
    sha = sha256_file(PIN_FIELD)
    assert sha == PIN_FIELD_SHA, f"пин поля: sha256={sha} != {PIN_FIELD_SHA}"
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=64).input_ids for t in pin["texts"]]
    lens = [int(d.shape[1]) for d in docs]
    assert lens == T_D, f"T_d={lens} != {T_D}"
    return docs, lens, {"path": str(PIN_FIELD), "sha256": sha, "fp": PIN_FIELD_FP, "T_d": lens}


# ------------------------------------------------------------------ квантование
def quant_targets(model) -> list[tuple[str, torch.nn.Parameter]]:
    """Все линейные веса + матрица эмбеддингов (tied -> она же readout). Нормы/bias не трогаем.
    Дедуп по data_ptr: tied lm_head и embed_tokens — один и тот же тензор."""
    out, seen = [], set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() > 1:
            ptr = mod.weight.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            out.append((name + ".weight", mod.weight))
    emb = model.model.embed_tokens.weight
    if emb.data_ptr() not in seen:
        out.append(("model.embed_tokens.weight", emb))
    return out


def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Симметричный RTN по группам вдоль входной размерности -> dequantized fp32."""
    assert w.dim() == 2, f"ожидался 2D вес, получено {tuple(w.shape)}"
    out_f, in_f = w.shape
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax   # фолбэк: строка
    return (x / scale).round().clamp_(-qmax, qmax) * scale


def quantize_model_(model, bits: int) -> dict:
    per: dict[str, list[float]] = {}
    with torch.no_grad():
        for name, p in quant_targets(model):
            before = p.data.clone()
            p.data.copy_(fake_quant(p.data, bits))
            rel = float((p.data - before).norm() / before.norm())
            kind = ("embed" if "embed_tokens" in name
                    else ("attn" if any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
                          else "mlp"))
            per.setdefault(kind, []).append(rel)
            del before
    return {k: {"n": len(v), "rel_err_mean": float(statistics.fmean(v)), "rel_err_max": float(max(v))}
            for k, v in per.items()}


# ------------------------------------------------------------------ проходы
def fwd_hidden(model, docs, expect: int | None = N_POS) -> torch.Tensor:
    """h_last по позициям [ROWMIN, T) всех доков -> [460, D] fp32 (нормированный last hidden).
    Логиты не считаются: readout меняется кандидатами, поэтому он отдельной функцией."""
    H = []
    with torch.no_grad():
        for ids in docs:
            o = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            H.append(o.last_hidden_state[0, ROWMIN:].float())
    h = torch.cat(H, 0)
    if expect is not None:
        assert h.shape[0] == expect, f"позиций {h.shape[0]} != {expect}"
    return h


@torch.no_grad()
def readout_logits(H: torch.Tensor, W: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """[N,D] @ [V,D]^T (+bias) -> [N,V] fp32, чанками по позициям. no_grad: W может быть
    Parameter, граф на [460,V] не нужен никогда."""
    outs = []
    for i in range(0, H.shape[0], CH):
        z = H[i:i + CH] @ W.T
        if bias is not None:
            z = z + bias
        outs.append(z)
    return torch.cat(outs, 0)


def field_metrics(z_c: torch.Tensor, z_f: torch.Tensor, keep_pos: bool = False) -> dict:
    """KL(C||F) по позициям (средняя и последняя), top-1 agreement, recall@10, mass@10
    (масса p_F на топ-10 кандидата). Чанками: fp64-softmax на [460,V] целиком ~1.8 GB."""
    N = z_c.shape[0]
    k = min(10, z_c.shape[1])
    kl_sum, top1, rec10, mass10, kl_last = 0.0, 0.0, 0.0, 0.0, float("nan")
    kl_pos: list[float] = []
    for i in range(0, N, CH):
        zc, zf = z_c[i:i + CH], z_f[i:i + CH]
        pe = torch.softmax(zc.double(), dim=-1)
        pf = torch.softmax(zf.double(), dim=-1)
        m = pe > 0
        kl = (pe * (pe.log().masked_fill(~m, 0.0) - pf.clamp_min(1e-30).log())).sum(1)
        kl_sum += float(kl.sum())
        if keep_pos:
            kl_pos.extend(kl.tolist())
        if i + CH >= N:
            kl_last = float(kl[-1])
        top1 += float((zc.argmax(1) == zf.argmax(1)).double().sum())
        t_c = torch.topk(zc, k, dim=1).indices
        t_f = torch.topk(zf, k, dim=1).indices
        for j in range(zc.shape[0]):
            s = set(t_f[j].tolist())
            rec10 += sum(1 for x in t_c[j].tolist() if x in s) / k
            mass10 += float(pf[j, t_c[j]].sum())
        del pe, pf, kl
    out = {"kl_mean": kl_sum / N, "kl_last": kl_last, "top1_agree": top1 / N,
           "recall10": rec10 / N, "mass10": mass10 / N, "n_pos": int(N)}
    if keep_pos:
        out["kl_pos"] = kl_pos
    return out


# ------------------------------------------------------------------ фиты
def lam_abs(G: torch.Tensor, lam_rel: float) -> float:
    """Относительная регуляризация: lam_rel * mean(diag(G)) — масштаб не зависит от единиц h/E."""
    return float(lam_rel * G.diagonal().mean())


def _ridge(Xc: torch.Tensor, Yc: torch.Tensor, lam_rel: float) -> torch.Tensor:
    A = Xc.T @ Xc
    A.diagonal().add_(lam_abs(A, lam_rel))
    return torch.linalg.solve(A, Xc.T @ Yc)


def doc_slices(lens: list[int]) -> list[torch.Tensor]:
    b = [0]
    for T in lens:
        b.append(b[-1] + (T - ROWMIN))
    assert b[-1] == N_POS, f"доки не покрывают поле: {b[-1]} != {N_POS}"
    return [torch.arange(b[i], b[i + 1]) for i in range(len(lens))]


def behaviour_fit(Hq: torch.Tensor, Zf: torch.Tensor, lens: list[int]) -> dict:
    """Гребень z_F ~ h_Q для всех строк Zf [N,R]: lam по LOO-по-докам (max R^2 на отложенном
    доке), финальные строки — фит по всем позициям с выбранным lam. fit0 — без центрирования."""
    idx_docs = doc_slices(lens)
    folds = []
    for j, idx in enumerate(idx_docs):
        tr = torch.cat([x for k, x in enumerate(idx_docs) if k != j])
        Xtr, Ytr = Hq[tr], Zf[tr]
        muX, muY = Xtr.mean(0), Ytr.mean(0)
        Xc, Yc = Xtr - muX, Ytr - muY
        A = Xc.T @ Xc
        B = Xc.T @ Yc
        folds.append({"idx": idx, "muX": muX, "muY": muY, "A": A, "B": B,
                      "sst": float(((Ytr - muY) ** 2).sum())})
    grid = {}
    for lam in LAM_GRID_FIT:
        sse = 0.0
        for f in folds:
            Ah = f["A"].clone()
            Ah.diagonal().add_(lam_abs(f["A"], lam))
            W = torch.linalg.solve(Ah, f["B"])
            pred = (Hq[f["idx"]] - f["muX"]) @ W + f["muY"]
            sse += float(((pred - Zf[f["idx"]]) ** 2).sum())
            del Ah, W, pred
        grid[f"{lam:g}"] = 1.0 - sse / sum(f["sst"] for f in folds)
    best = max(LAM_GRID_FIT, key=lambda li: grid[f"{li:g}"])
    muX, muY = Hq.mean(0), Zf.mean(0)
    W = _ridge(Hq - muX, Zf - muY, best)
    bias = muY - muX @ W
    W0 = _ridge(Hq - Hq.mean(0), Zf - Zf.mean(0), best)
    Wfolds = []
    for f in folds:
        Ah = f["A"].clone()
        Ah.diagonal().add_(lam_abs(f["A"], best))
        Wfolds.append((f["idx"], torch.linalg.solve(Ah, f["B"]), f["muX"], f["muY"]))
        del Ah
    return {"W": W, "bias": bias, "W0": W0, "lam": best, "r2_loo_grid": grid,
            "r2_loo": grid[f"{best:g}"], "n_rows": int(Zf.shape[1]), "n_pos": int(Hq.shape[0]),
            "folds": [(idx, Wc, muX, muY) for idx, Wc, muX, muY in Wfolds]}


def emb_transport(E_q: torch.Tensor, E_f: torch.Tensor, lam: float = 1e-3) -> dict:
    """A = argmin ||E_F - E_Q A|| по нецентрированным строкам словаря (рецепт репо):
    A = (E_Q^T E_Q + lam I)^-1 E_Q^T E_F. Оценка качества — R^2 на отложенных строках (каждая 8-я)."""
    G = E_q.T @ E_q
    B = E_q.T @ E_f
    Gh = G.clone()
    Gh.diagonal().add_(lam_abs(G, lam))
    A = torch.linalg.solve(Gh, B)
    hold = torch.arange(0, E_q.shape[0], 8)
    Eh, Efh = E_q[hold], E_f[hold]                 # 31040 x D (127 MB) — без маски на весь словарь
    G2 = G - Eh.T @ Eh
    B2 = B - Eh.T @ Efh
    G2.diagonal().add_(lam_abs(G, lam))
    A2 = torch.linalg.solve(G2, B2)
    pred = Eh @ A2
    sse = float(((pred - E_f[hold]) ** 2).sum())
    sst = float((E_f[hold] ** 2).sum())
    D = A.shape[0]
    return {"A": A, "r2_holdout": 1.0 - sse / sst, "lam": lam,
            "dist_from_I": float((A - torch.eye(D)).norm() / D ** 0.5),
            "rel_resid_fit": float((E_q @ A - E_f).norm() / E_f.norm())}


def hid_transport(Hq: torch.Tensor, Hf: torch.Tensor, lens: list[int]) -> dict:
    """A = argmin ||H_F - H_Q A||; lam по LOO-по-докам (max R^2 отложенного дока)."""
    idx_docs = doc_slices(lens)
    folds = []
    for j, idx in enumerate(idx_docs):
        tr = torch.cat([x for k, x in enumerate(idx_docs) if k != j])
        A = Hq[tr].T @ Hq[tr]
        B = Hq[tr].T @ Hf[tr]
        folds.append({"idx": idx, "A": A, "B": B, "sst": float((Hf[idx] ** 2).sum())})
    grid = {}
    for lam in LAM_GRID_HID:
        sse = 0.0
        for f in folds:
            Ah = f["A"].clone()
            Ah.diagonal().add_(lam_abs(f["A"], lam))
            W = torch.linalg.solve(Ah, f["B"])
            sse += float(((Hq[f["idx"]] @ W - Hf[f["idx"]]) ** 2).sum())
            del Ah, W
        grid[f"{lam:g}"] = 1.0 - sse / sum(f["sst"] for f in folds)
    best = max(LAM_GRID_HID, key=lambda li: grid[f"{li:g}"])
    G = Hq.T @ Hq
    G.diagonal().add_(lam_abs(G, best))
    A = torch.linalg.solve(G, Hq.T @ Hf)
    D = A.shape[0]
    Afolds = []
    for f in folds:
        Ah = f["A"].clone()
        Ah.diagonal().add_(lam_abs(f["A"], best))
        Afolds.append((f["idx"], torch.linalg.solve(Ah, f["B"])))
        del Ah
    return {"A": A, "lam": best, "r2_loo_grid": grid, "r2_loo": grid[f"{best:g}"],
            "dist_from_I": float((A - torch.eye(D)).norm() / D ** 0.5), "folds": Afolds}


# ------------------------------------------------------------------ прогон
def run(smoke: bool, out_dir: Path) -> dict:
    torch.manual_seed(SEED)
    bits = SMOKE_BITS if smoke else BITS
    run_name = "exp106_e16s_sb1_r1_smoke" if smoke else "exp106_e16s_sb1_r1"
    cfg = {"started_at": datetime.now().isoformat(), "revision": "r1", "seed": SEED,
           "device": "cpu", "model": str(MODEL), "bits": list(bits), "group": GROUP,
           "script_sha": sha256_file(Path(__file__).resolve()),
           "log": LOG_REL, "smoke": smoke, "threads": int(torch.get_num_threads())}
    tr = Trackio(run_name, cfg, on=not smoke)
    art: dict = {"machine": "e16s_sb1", "machine_subrevision": "r1", "revision": "r1",
                 "started_at": cfg["started_at"], "script_sha": cfg["script_sha"],
                 "threads": cfg["threads"], "bits": list(bits), "group": GROUP,
                 "not_an_experiment_run": bool(smoke),
                 "thresholds": {"slide_top1": SLIDE_TOP1, "slide_kl": SLIDE_KL,
                                "rescue_full": RESCUE_FULL, "rescue_partial": RESCUE_PARTIAL,
                                "headroom_small": HEADROOM_SMALL,
                                "kl_direction": "KL(candidate || F)"},
                 "gate": {}, "per_bits": {}}

    tr.stage("load_F")
    tok, model = load_model()
    docs, lens, field_pin = load_field(tok)
    art["field"] = field_pin
    D = int(model.config.hidden_size)
    V = int(model.model.embed_tokens.weight.shape[0])
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    art["dims"] = {"V": V, "D": D, "n_layers": int(model.config.num_hidden_layers),
                   "n_pos": N_POS, "lm_head_tied_to_embed": bool(tied)}
    if not tied:            # тогда readout — отдельный тензор, и его надо квантовать отдельно
        raise SystemExit("SB1: lm_head не tied к эмбеддингам — квантование readout не покрыто")

    tr.stage("fwd_F")
    H_F = fwd_hidden(model, docs)
    E_F = model.model.embed_tokens.weight.detach().clone()          # [V,D] fp32, readout-эталон
    # G1: быстрый путь (model.model + h@W^T) против полного вызова модели
    with torch.no_grad():
        o = model(input_ids=docs[0], attention_mask=torch.ones_like(docs[0]), use_cache=False)
        z_ref = o.logits[0, ROWMIN:].float()
    z_fast = readout_logits(H_F[:z_ref.shape[0]], E_F)
    g_fast = float((z_fast - z_ref).norm() / z_ref.norm())
    art["gate"]["fast_path"] = {"rel_diff": g_fast, "tol": GATE_FAST, "ok": g_fast <= GATE_FAST}
    if g_fast > GATE_FAST:
        raise SystemExit(f"G1 FAIL: быстрый путь расходится с моделью на {g_fast:.3e}")
    del z_ref, z_fast, o
    # G4: воспроизводимость прохода F (тот же батч, тот же поток)
    H_F2 = fwd_hidden(model, docs[:1], expect=None)
    g_det = float((H_F2 - H_F[:H_F2.shape[0]]).norm() / H_F[:H_F2.shape[0]].norm())
    art["gate"]["determinism"] = {"rel_diff": g_det, "tol": GATE_DET, "ok": g_det <= GATE_DET}
    if g_det > GATE_DET:
        raise SystemExit(f"G4 FAIL: проход F не воспроизводится ({g_det:.3e})")
    del H_F2

    z_F = readout_logits(H_F, E_F)                                  # [460,V] fp32
    rows = torch.unique(torch.topk(z_F, TOPN, dim=1).indices.reshape(-1)).sort().values
    art["fit_rows"] = {"n": int(rows.numel()), "rule": f"union(top{TOPN}) over {N_POS} positions",
                       "share_of_V": float(rows.numel() / V)}
    Z_F = z_F[:, rows].contiguous()
    del model
    gc.collect()
    malloc_trim()
    log(f"F готов: D={D} V={V} rows={int(rows.numel())} rss={rss():.2f}G")

    for b in bits:
        tr.stage(f"bits_{b}")
        torch.manual_seed(SEED)
        _, mq = load_model()
        qstat = quantize_model_(mq, b)
        H_Q = fwd_hidden(mq, docs)
        E_Q = mq.model.embed_tokens.weight.detach()                 # квантованный readout (без копии)
        rec: dict = {"bits": b, "quant": qstat, "rss_gb": round(rss(), 2),
                     "drift": {"h_rel": float((H_Q - H_F).norm() / H_F.norm()),
                               "E_rel": float((E_Q - E_F).norm() / E_F.norm())}}
        # B: разложение деградации
        rec["decomp"] = {
            "total": field_metrics(readout_logits(H_Q, E_Q), z_F),
            "hidden_only": field_metrics(readout_logits(H_Q, E_F), z_F),
            "readout_only": field_metrics(readout_logits(H_F, E_Q), z_F),
        }
        # C: кандидаты (одна матрица [V,D] в памяти за раз)
        A_emb = emb_transport(E_Q, E_F)
        A_hid = hid_transport(H_Q, H_F, lens)
        fit = behaviour_fit(H_Q, Z_F, lens)
        rec["transport"] = {
            "emb": {k: A_emb[k] for k in ("r2_holdout", "dist_from_I", "rel_resid_fit", "lam")},
            "hid": {k: A_hid[k] for k in ("r2_loo", "dist_from_I", "lam")},
            "fit": {"lam": fit["lam"], "r2_loo": fit["r2_loo"], "r2_loo_grid": fit["r2_loo_grid"],
                    "n_rows": fit["n_rows"], "n_pos": fit["n_pos"]},
        }
        cand: dict[str, dict] = {"Q": field_metrics(readout_logits(H_Q, E_Q), z_F)}
        diag: dict[str, float] = {}
        with torch.no_grad():
            W_ef = E_F.clone()
            cand["EF"] = field_metrics(readout_logits(H_Q, W_ef), z_F)
            d_ef = (W_ef - E_F)[rows]
            diag["EF_delta_norm"] = float(d_ef.norm())
            del W_ef, d_ef
            for nm, A in (("emb", A_emb["A"]), ("hid", A_hid["A"])):
                W = E_F @ A.T
                cand[nm] = field_metrics(readout_logits(H_Q, W), z_F)
                d = (W - E_F)[rows]
                need = (E_F - E_Q)[rows]
                cand[nm]["delta_cos_vs_quant_err"] = float(
                    torch.nn.functional.cosine_similarity(d, need, dim=1).median())
                cand[nm]["delta_rel_norm_vs_quant_err"] = float(d.norm() / need.norm())
                del W, d
            Wf = E_F.clone()
            bias_f = torch.zeros(V)
            Wf[rows] = fit["W"].T
            bias_f[rows] = fit["bias"]
            cand["fit"] = field_metrics(readout_logits(H_Q, Wf, bias_f), z_F)
            diag["fit_vs_EF_delta_cos"] = float(torch.nn.functional.cosine_similarity(
                (Wf - E_F)[rows], (E_F - E_Q)[rows], dim=1).median())
            diag["fit_rows_cos_EF_median"] = float(torch.nn.functional.cosine_similarity(
                Wf[rows], E_F[rows], dim=1).median())
            diag["fit_rows_rel_err_vs_EF"] = float(((Wf - E_F)[rows]).norm() / E_F[rows].norm())
            del Wf, bias_f
            W0 = E_F.clone()
            W0[rows] = fit["W0"].T
            cand["fit0"] = field_metrics(readout_logits(H_Q, W0), z_F)
            del W0
        # LOO-честные кандидаты: отложенный док получает матрицу, обученную на остальных 7
        z_hlo = torch.empty(N_POS, V)
        z_flo = torch.empty(N_POS, V)
        with torch.no_grad():
            for idx, A_f in A_hid["folds"]:
                Wl = E_F @ A_f.T
                z_hlo[idx] = H_Q[idx] @ Wl.T
                del Wl
            for idx, Wc, muX, muY in fit["folds"]:
                Wl = E_F.clone()
                bl = torch.zeros(V)
                Wl[rows] = Wc.T
                bl[rows] = muY - muX @ Wc
                z_flo[idx] = H_Q[idx] @ Wl.T + bl
                del Wl, bl
        cand["hid_loo"] = field_metrics(z_hlo, z_F)
        cand["fit_loo"] = field_metrics(z_flo, z_F)
        del z_hlo, z_flo

        # диагностика «знакомства»: leverage позиции (LOO по докам) против снятого KL
        Lev = torch.empty(N_POS)
        for idx in doc_slices(lens):
            other = torch.cat([x for x in doc_slices(lens) if not torch.equal(x, idx)])
            G = H_F[other].T @ H_F[other]
            G.diagonal().add_(1e-6 * float(G.diagonal().mean()))
            Gi = torch.linalg.inv(G)
            Lev[idx] = ((H_F[idx] @ Gi) * H_F[idx]).sum(1) / D
            del G, Gi
        q_p = field_metrics(readout_logits(H_Q, E_Q), z_F, keep_pos=True)["kl_pos"]
        e_p = field_metrics(readout_logits(H_Q, E_F), z_F, keep_pos=True)["kl_pos"]
        h_p = field_metrics(readout_logits(H_Q, E_F @ A_hid["A"].T), z_F, keep_pos=True)["kl_pos"]

        def corr(a: list[float], b: list[float]) -> float:
            n = len(a)
            ma, mb = sum(a) / n, sum(b) / n
            ca = [x - ma for x in a]
            cb = [y - mb for y in b]
            den = math.sqrt(sum(x * x for x in ca) * sum(y * y for y in cb))
            return sum(x * y for x, y in zip(ca, cb)) / den if den > 0 else float("nan")

        dq = [q - e for q, e in zip(q_p, e_p)]
        dh = [q - h for q, h in zip(q_p, h_p)]
        lv = Lev.tolist()
        order = sorted(range(N_POS), key=lambda i: lv[i])
        quart = [order[k * N_POS // 4:(k + 1) * N_POS // 4] for k in range(4)]
        rec["harness"] = {
            "leverage_mean": float(Lev.mean()), "leverage_max": float(Lev.max()),
            "lev_quartile_edges": [round(float(Lev[quart[k][0]]), 4) for k in range(4)],
            "dq_kl_by_lev_quartile_EF": [round(statistics.fmean([dq[i] for i in qq]), 6) for qq in quart],
            "dq_kl_by_lev_quartile_hid": [round(statistics.fmean([dh[i] for i in qq]), 6) for qq in quart],
            "corr_lev_vs_dq_EF": corr(lv, dq),
            "corr_lev_vs_dq_hid": corr(lv, dh),
            "share_qkl_at_lev_gt2": float(sum(q_p[i] for i in range(N_POS) if lv[i] > 2.0)
                                         / sum(q_p) if sum(q_p) > 0 else float("nan")),
        }
        del Lev
        rec["candidates"] = cand
        rec["rowdiag"] = diag
        kl0 = cand["Q"]["kl_mean"]
        rec["rescue"] = {nm: (1.0 - cand[nm]["kl_mean"] / kl0) if kl0 > 1e-12 else None for nm in cand}
        head = rec["decomp"]["hidden_only"]["kl_mean"] / kl0 if kl0 > 1e-12 else None
        rec["headroom"] = {"hidden_share_of_total_kl": head,
                           "readout_share_of_total_kl": (rec["decomp"]["readout_only"]["kl_mean"] / kl0
                                                         if kl0 > 1e-12 else None),
                           "label": ("HEADROOM_SMALL" if (head is not None and head > HEADROOM_SMALL)
                                     else "HEADROOM_OK")}
        art["per_bits"][str(b)] = rec
        log(f"b={b}: KL Q={kl0:.4g} hid_only={rec['decomp']['hidden_only']['kl_mean']:.4g} "
            f"ro_only={rec['decomp']['readout_only']['kl_mean']:.4g} | EF={cand['EF']['kl_mean']:.4g} "
            f"emb={cand['emb']['kl_mean']:.4g} hid={cand['hid']['kl_mean']:.4g} "
            f"fit={cand['fit']['kl_mean']:.4g} | top1 Q={cand['Q']['top1_agree']:.3f} "
            f"EF={cand['EF']['top1_agree']:.3f} fit={cand['fit']['top1_agree']:.3f} | rss {rec['rss_gb']}G")
        del mq, H_Q, E_Q, A_emb, A_hid, fit, cand
        gc.collect()
        malloc_trim()

    # метки
    def slides(r: dict) -> bool:
        q = r["candidates"]["Q"]
        return bool(q["top1_agree"] < SLIDE_TOP1 or q["kl_mean"] > SLIDE_KL)

    slid = sorted([int(b) for b, r in art["per_bits"].items() if slides(r)], reverse=True)
    b_star = slid[0] if slid else None
    art["label"] = {"b_star": b_star, "slide_bits": slid, "rule": (
        f"SLIDE iff top1_agree < {SLIDE_TOP1} or kl_mean > {SLIDE_KL}")}
    if b_star is None:
        art["label"]["verdict"] = "NO_SLIDE"
    else:
        r = art["per_bits"][str(b_star)]
        names = ("EF", "emb", "hid", "hid_loo", "fit", "fit_loo", "fit0")
        best_nm = max(names, key=lambda n: r["rescue"][n] if r["rescue"][n] is not None else -9)
        art["label"].update({"best_candidate": best_nm, "best_kl_frac": r["rescue"][best_nm],
                             "EF_kl_frac": r["rescue"]["EF"], "headroom": r["headroom"]})
        fr = r["rescue"][best_nm]
        if r["headroom"]["label"] == "HEADROOM_SMALL":
            art["label"]["verdict"] = "SB_NO_HEADROOM"
        elif fr is not None and fr >= RESCUE_FULL:
            art["label"]["verdict"] = "SB_RESCUE_FULL"
        elif fr is not None and fr >= RESCUE_PARTIAL:
            art["label"]["verdict"] = "SB_RESCUE_PARTIAL"
        else:
            art["label"]["verdict"] = "SB_NO_RESCUE"

    art["finished_at"] = datetime.now().isoformat()
    art["status"] = "ok"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / ("sb1_smoke.json" if smoke else "sb1_r1.json")
    dump_json_atomic(san(art), dst)
    log(f"артефакт: {dst} sha256={sha256_file(dst)}")
    log(f"label: {json.dumps(san(art['label']), ensure_ascii=False)}")
    tr.finish({"label": art["label"].get("verdict"), "b_star": b_star})
    return art


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(TORCH_THREADS)
    out_dir = Path(a.out_dir) if a.out_dir else (Path("/tmp/e16s_sb1_smoke") if a.smoke else OUT)
    run(a.smoke, out_dir)
    print("E16S_SB1_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
