#!/usr/bin/env python
"""E16S SB2, фаза B: машина свипа «мощность» (disk-only, без форвардов).

Читает store фазы A (/data/e16s_sb2/sb2_store_b4.pt) и для сетки N_docs ∈ {8..512}
(вложенные префиксы доков) считает rescue линейного транспорта дрейфа `h_Q → h_F`
при 8 grouped-фолдах, плюс фит-free кандидаты, негативные контроли и диагностику
«знакомства» (ξ = доля энергии h вне span обучающих позиций фолда).

Метки: SB2_POWER_{YES,PARTIAL,NO}, SB2_OBJECTIVE_MISMATCH, SB2_HARNESS_{YES,NO}.
Маркер: E16S_SB2_SWEEP_DONE.
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

STORE = Path("/data/e16s_sb2/sb2_store_b4.pt")
MANIFEST_IN = Path("/data/e16s_sb2/sb2_store_b4_manifest.json")
ANCHOR = ROOT / "results/E16s/sb1_smoke_b4.json"      # артефакт SB1 (b=4) — цель G-anchor
OUT = ROOT / "results/E16s"
OUT_NAME = "sb2_sweep_r1.json"
PARTIAL = Path("/tmp/e16s_sb2_sweep.partial.json")
LOG_REL = "logs/E16s/e16s_sb2_sweep_r1.log"

N_GRID = (8, 16, 32, 64, 128, 256, 512)
K_BLOCKS = 8
GROUP, BITS, ROWMIN = 128, 4, 2
MAX_EVAL_POS = 8192
LAM_GRID_HID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
LAM_GRID_FIT = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
LAM_GRID_EMB = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
XI0_GRID = (0.05, 0.1, 0.2, 0.4, 1.0)
TORCH_THREADS = 6
SEED = 0
GATE_ANCHOR_REL = 0.02
GATE_ANCHOR_HID = -1.0
GATE_NULL_MAX = -1.0          # null (карта без истинной связи) обязан быть сильно хуже Q
GATE_NULL_ENTROPY_FRAC = 0.5  # KL(null) >= 0.5*H(F): неверная карта хуже невежества
                              # (смоук: kl_null 4.97 при H(F) 3.21 — не «равно», а «хуже нуля»)
GATE_P_MAX = -0.5
N_POS_ANCHOR = 460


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
    if isinstance(o, dict):
        return {str(k): san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [san(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if isinstance(o, int):
        return int(o)
    try:
        f = float(o)
    except (TypeError, ValueError):
        return str(o)
    return f if math.isfinite(f) else None


class Trackio:
    def __init__(self, name: str, cfg: dict):
        self.on, self.tr, self.t0, self.done = True, None, time.time(), False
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
            self.tr.log({"finished_at": datetime.now().isoformat(), "status": "crash"})
            self.tr.finish()
        except Exception:
            pass


# ---------------------------------------------------------------- утилиты модели-независимые
def fake_quant(w: torch.Tensor, bits: int = BITS, group: int = GROUP) -> torch.Tensor:
    out_f, in_f = w.shape
    assert in_f % group == 0, f"входная размерность {in_f} не кратна {group}"
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    xr = x.reshape(out_f, in_f // group, group)
    scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
    return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)


def doc_slices(lens: list[int]) -> list[torch.Tensor]:
    b, out = [0], []
    for T in lens:
        b.append(b[-1] + (T - ROWMIN))
        out.append(torch.arange(b[-2], b[-1]))
    assert b[-1] == sum(T - ROWMIN for T in lens)
    return out


def kfold(docs: list[torch.Tensor], k: int) -> list[dict]:
    """grouped-фолды по докам: k непрерывных блоков; в каждом — train/test и номера доков."""
    n = len(docs)
    k = min(k, n)
    bounds = [round(i * n / k) for i in range(k + 1)]
    folds = []
    for i in range(k):
        te_docs = list(range(bounds[i], bounds[i + 1]))
        tr_docs = [j for j in range(n) if j not in set(te_docs)]
        folds.append({"test": torch.cat([docs[j] for j in te_docs]),
                      "train": torch.cat([docs[j] for j in tr_docs]),
                      "test_docs": te_docs, "train_docs": tr_docs})
    return folds


def doc_to_fold(folds: list[dict], n_docs: int) -> list[int]:
    m = [None] * n_docs
    for k, f in enumerate(folds):
        for j in f["test_docs"]:
            m[j] = k
    assert all(x is not None for x in m), "док без фолда"
    return m


def gram(X: torch.Tensor) -> torch.Tensor:
    """X^T X в fp64: вычитание Граммов фолда требует точности, fp32 даёт дрейф на 1e5."""
    Xd = X.double()
    return Xd.T @ Xd


def lam_abs(A: torch.Tensor, lam_rel: float) -> float:
    return float(lam_rel * A.diagonal().mean())


def solve_ridge(XtX: torch.Tensor, XtY: torch.Tensor, lam_rel: float) -> torch.Tensor:
    A = XtX.clone()
    A.diagonal().add_(lam_abs(XtX, lam_rel))
    return torch.linalg.solve(A, XtY)


def out_of_span(Hq_train: torch.Tensor, Hq_eval: torch.Tensor) -> torch.Tensor:
    """ξ = 1 - ||P_span h||²/||h||² (span обучающих позиций). Без inv: eigh по Грамму."""
    G = (Hq_train.T @ Hq_train).double()
    w, Vk = torch.linalg.eigh(G)
    Vk = Vk[:, w > max(float(w.max()), 1e-30) * 1e-8]
    proj2 = ((Hq_eval.double() @ Vk) ** 2).sum(1)
    den = (Hq_eval.double() ** 2).sum(1).clamp_min(1e-30)
    return (1.0 - proj2 / den).clamp(0.0, 1.0).float()


def deff(Hq: torch.Tensor) -> float:
    w = torch.linalg.eigvalsh((Hq.T @ Hq).double()).clamp_min(0)
    s1, s2 = float(w.sum()), float((w * w).sum())
    return s1 * s1 / s2 if s2 > 0 else float("nan")


class Acc:
    """Накопитель: KL(C||F), top-1, recall@10, mass@10, per-position KL. Слияние — merge()."""

    def __init__(self, keep_pos: bool = False):
        self.n = 0
        self.kl = 0.0
        self.kl_last = float("nan")
        self.top1 = self.rec10 = self.mass10 = 0.0
        self.h_f = 0.0
        self.keep = keep_pos
        self.kl_pos: list[float] = []

    @torch.no_grad()
    def add(self, zc: torch.Tensor, zf: torch.Tensor, plf: torch.Tensor) -> None:
        k, n = 10, zc.shape[0]
        pe = torch.softmax(zc.double(), dim=-1)
        kl = (pe * (pe.clamp_min(1e-300).log() - plf)).sum(1)
        self.kl += float(kl.sum())
        if self.keep:
            self.kl_pos.extend(kl.tolist())
        self.n += n
        self.kl_last = float(kl[-1])
        self.top1 += float((zc.argmax(1) == zf.argmax(1)).double().sum())
        t_c = torch.topk(zc, k, dim=1).indices
        t_f = torch.topk(zf, k, dim=1).indices
        for j in range(n):
            s = set(t_f[j].tolist())
            self.rec10 += sum(1 for x in t_c[j].tolist() if x in s) / k
            self.mass10 += float(plf[j, t_c[j]].exp().sum())
        self.h_f += float(-(plf.exp() * plf).sum(1).sum())      # энтропия F по позициям
        del pe, kl

    def merge(self, o: "Acc") -> "Acc":
        m = Acc(self.keep)
        m.n = self.n + o.n
        m.kl = self.kl + o.kl
        m.kl_last = o.kl_last if o.n else self.kl_last
        m.top1, m.rec10, m.mass10 = self.top1 + o.top1, self.rec10 + o.rec10, self.mass10 + o.mass10
        m.h_f = self.h_f + o.h_f
        m.kl_pos = self.kl_pos + o.kl_pos
        return m

    def out(self) -> dict:
        n = max(self.n, 1)
        o = {"kl_mean": self.kl / n, "kl_last": self.kl_last, "top1_agree": self.top1 / n,
             "recall10": self.rec10 / n, "mass10": self.mass10 / n, "n_pos": int(self.n),
             "entropy_F": self.h_f / n}
        if self.keep:
            o["kl_pos"] = self.kl_pos
        return o


def corr(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 2:
        return float("nan")
    a, b = a[:n], b[:n]
    ma, mb = sum(a) / n, sum(b) / n
    ca = [x - ma for x in a]
    cb = [y - mb for y in b]
    den = math.sqrt(sum(x * x for x in ca) * sum(y * y for y in cb))
    return sum(x * y for x, y in zip(ca, cb)) / den if den > 0 else float("nan")


def spearman(xs: list[float], ys: list[float]) -> float:
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2.0
            i = j + 1
        return r
    return corr(rank(xs), rank(ys))


# ---------------------------------------------------------------- параметры фолдов
def hid_params(h_Q, h_F, folds, D: int) -> dict:
    G_all = gram(h_Q)
    B_all = h_Q.double().T @ h_F.double()
    fold_G = [gram(h_Q[f["test"]]) for f in folds]
    fold_B = [h_Q[f["test"]].double().T @ h_F[f["test"]].double() for f in folds]
    grid = {}
    for lam in LAM_GRID_HID:
        sse = sst = 0.0
        for f, Gt, Bt in zip(folds, fold_G, fold_B):
            W = solve_ridge(G_all - Gt, B_all - Bt, lam)
            pred = h_Q[f["test"]].double() @ W
            sse += float(((pred - h_F[f["test"]].double()) ** 2).sum())
            sst += float((h_F[f["test"]].double() ** 2).sum())
            del W, pred
        grid[f"{lam:g}"] = 1.0 - sse / sst if sst > 0 else float("nan")
    best = max(grid, key=lambda k: grid[k] if math.isfinite(grid[k]) else -1e9)
    lam = float(best)
    Wf = [solve_ridge(G_all - Gt, B_all - Bt, lam).float() for Gt, Bt in zip(fold_G, fold_B)]
    W_in = solve_ridge(G_all, B_all, lam).float()
    return {"lam": lam, "r2_loo": grid[best], "r2_loo_grid": grid, "W_folds": Wf, "W_in": W_in,
            "dist_from_I": float((W_in - torch.eye(D)).norm() / D ** 0.5)}


def fit_params(h_Q, z_F_rows, folds) -> dict:
    """Гребень z_F ~ h_Q по центрированию (как в SB1: intercept не штрафуется, а
    вычисляется из сред фолда). lam выбирается по определению R² из SB1 (SST по train-
    среднему), honest-версия R² тоже пишется."""
    X, Y = h_Q, z_F_rows
    fd = []
    for f in folds:
        te, tr = f["test"], f["train"]
        muX, muY = X[tr].mean(0), Y[tr].mean(0)
        Xc = X[tr] - muX
        fd.append({"te": te, "muX": muX, "muY": muY,
                   "A": gram(Xc), "B": Xc.double().T @ (Y[tr].double() - muY.double()),
                   "sst_sb1": float(((Y[tr] - muY) ** 2).sum()),
                   "sst_test": float(((Y[te] - muY) ** 2).sum())})
        del Xc
    grid_sb1, grid = {}, {}
    for lam in LAM_GRID_FIT:
        sse, s1, s2 = 0.0, 0.0, 0.0
        for f in fd:
            W = solve_ridge(f["A"], f["B"], lam)
            pred = (X[f["te"]] - f["muX"]).double() @ W + f["muY"].double()
            sse += float(((pred - Y[f["te"]].double()) ** 2).sum())
            s1 += f["sst_sb1"]
            s2 += f["sst_test"]
            del W, pred
        grid_sb1[f"{lam:g}"] = 1.0 - sse / s1 if s1 > 0 else float("nan")
        grid[f"{lam:g}"] = 1.0 - sse / s2 if s2 > 0 else float("nan")
    best = float(max(LAM_GRID_FIT, key=lambda li: grid_sb1[f"{li:g}"]))
    muX, muY = X.mean(0), Y.mean(0)
    Xc = X - muX
    W_in = solve_ridge(gram(Xc), Xc.double().T @ (Y.double() - muY.double()), best).float()
    del Xc
    folds_out = []
    for f in fd:
        W = solve_ridge(f["A"], f["B"], best)
        bias = (f["muY"].double() - f["muX"].double() @ W).float()
        folds_out.append((W.T.contiguous().float(), bias))
        del W
    return {"lam": best, "r2_loo": grid_sb1[f"{best:g}"], "r2_loo_grid": grid_sb1,
            "r2_loo_honest": grid[f"{best:g}"], "r2_loo_honest_grid": grid,
            "W_in": (W_in.T.contiguous(), (muY - muX @ W_in).float()), "folds": folds_out}


# ---------------------------------------------------------------- точка сетки
def run_point(N_docs: int, store: dict, E_F: torch.Tensor, E_Q: torch.Tensor,
              W_emb: torch.Tensor, rows: torch.Tensor, tr: "Trackio") -> dict:
    V, D = E_F.shape
    lens = store["T_d"][:N_docs]
    docs = doc_slices(lens)
    n_pos = sum(T - ROWMIN for T in lens)
    h_F, h_Q, z_F_rows = store["h_F"][:n_pos], store["h_Q"][:n_pos], store["z_F_rows"][:n_pos]
    stride = max(1, math.ceil(n_pos / MAX_EVAL_POS))
    eval_pos = torch.arange(0, n_pos, stride)
    ev_mask = torch.zeros(n_pos, dtype=torch.bool)
    ev_mask[eval_pos] = True
    log(f"N_docs={N_docs} позиций={n_pos} оцениваем={int(ev_mask.sum())} (stride={stride})")

    folds = kfold(docs, K_BLOCKS)
    fold_of = doc_to_fold(folds, len(docs))
    assert len(set(fold_of)) == len(folds)

    tr.stage(f"N{N_docs}_params")
    hid = hid_params(h_Q, h_F, folds, D)
    # нуль: та же карта, но пары (вход, цель) разорваны глобальной перестановкой позиций
    perm_pos = torch.randperm(n_pos, generator=torch.Generator().manual_seed(SEED))
    hid_null = hid_params(h_Q, h_F[perm_pos], folds, D)
    fit = fit_params(h_Q, z_F_rows, folds)
    log(f"  hid lam={hid['lam']:g} r2_loo={hid['r2_loo']:.4f} (null {hid_null['r2_loo']:.4f}) | "
        f"fit lam={fit['lam']:g} r2_loo={fit['r2_loo']:.4f}")

    xi = torch.full((n_pos,), float("nan"))
    for f in folds:
        xi[f["test"]] = out_of_span(h_Q[f["train"]], h_Q[f["test"]])

    perm = torch.randperm(V, generator=torch.Generator().manual_seed(SEED))
    harness = (N_docs == N_GRID[-1])
    half = len(docs) // 2

    def z_permrows(hq):
        out = torch.empty(hq.shape[0], V)
        for j in range(0, V, 8192):
            out[:, j:j + 8192] = hq @ E_F[perm[j:j + 8192]].T
        return out

    def z_fit(hq, wt, bt):
        z = hq @ E_F.T
        z[:, rows] = hq @ wt.T + bt
        return z

    names = ("Q", "EF", "ro_only", "emb", "hid_in", "hid_loo", "fit_in", "fit_loo", "P", "null")
    acc = {nm: Acc() for nm in names}
    acc_half = {nm: {"A": Acc(), "B": Acc()} for nm in ("hid_loo",)} if harness else {}
    acc_xi = {f"{s:g}": {"A": Acc(), "B": Acc()} for s in XI0_GRID} if harness else {}
    acc_xy = {"Q": {"A": Acc(keep_pos=True), "B": Acc(keep_pos=True)},
              "loo": {"A": Acc(keep_pos=True), "B": Acc(keep_pos=True)}} if harness else None

    with torch.no_grad():
        for i_doc, dpos in enumerate(docs):
            pos = dpos[ev_mask[dpos]]
            if pos.numel() == 0:
                continue
            hq, hf = h_Q[pos], h_F[pos]
            zf = hf @ E_F.T
            plf = torch.log_softmax(zf.double(), dim=-1)
            k = fold_of[i_doc]
            key = "A" if i_doc < half else "B"

            def add(nm, zc):
                acc[nm].add(zc, zf, plf)  # noqa: F821  # del zf,plf(459)/del acc*(501) после вызова — ложное pyflakes
                if harness and nm in acc_half:  # noqa: F821  # del zf,plf(459)/del acc*(501) после вызова — ложное pyflakes
                    acc_half[nm][key].add(zc, zf, plf)  # noqa: F821  # del zf,plf(459)/del acc*(501) после вызова — ложное pyflakes

            A = hid["W_folds"][k]
            zq = hq @ E_Q.T
            t_loo = hq @ A        # A в конвенции H_F≈H_Q A (строка-вектор) => h_F = Aᵀh
            add("Q", zq)
            add("EF", hq @ E_F.T)
            add("ro_only", hf @ E_Q.T)
            add("emb", hq @ W_emb.T)
            add("hid_in", (hq @ hid["W_in"]) @ E_F.T)
            add("hid_loo", t_loo @ E_F.T)
            add("fit_in", z_fit(hq, *fit["W_in"]))
            add("fit_loo", z_fit(hq, *fit["folds"][k]))
            add("P", z_permrows(hq))
            add("null", (hq @ hid_null["W_folds"][k]) @ E_F.T)

            if harness:
                x = xi[pos].unsqueeze(1)
                for s in XI0_GRID:
                    w = 1.0 / (1.0 + x / s)
                    acc_xi[f"{s:g}"][key].add((hq + w * (t_loo - hq)) @ E_F.T, zf, plf)
                acc_xy["Q"][key].add(zq, zf, plf)
                acc_xy["loo"][key].add(t_loo @ E_F.T, zf, plf)
            del zf, plf

    out = {nm: a.out() for nm, a in acc.items()}
    kl_q = out["Q"]["kl_mean"]
    rescue = {nm: (1.0 - out[nm]["kl_mean"] / kl_q) if kl_q > 0 else float("nan")
              for nm in out if nm != "Q"}
    rec = {
        "n_docs": N_docs, "n_pos": n_pos, "n_eval": int(ev_mask.sum()), "stride": stride,
        "d_eff": deff(h_F),
        "candidates": out, "rescue": rescue,
        "fit": {"hid": {"lam": hid["lam"], "r2_loo": hid["r2_loo"], "r2_loo_grid": hid["r2_loo_grid"],
                        "dist_from_I": hid["dist_from_I"]},
                "behav": {"lam": fit["lam"], "r2_loo": fit["r2_loo"], "r2_loo_grid": fit["r2_loo_grid"]},
                "hid_null": {"lam": hid_null["lam"], "r2_loo": hid_null["r2_loo"]}},
        "decomp": {"total": kl_q, "hidden_only": out["EF"]["kl_mean"],
                   "readout_only": out["ro_only"]["kl_mean"],
                   "hidden_share": (out["EF"]["kl_mean"] / kl_q) if kl_q > 0 else float("nan"),
                   "readout_share": (out["ro_only"]["kl_mean"] / kl_q) if kl_q > 0 else float("nan")},
        "xi": {"mean": float(torch.nan_to_num(xi, nan=0.0).mean()),
               "max": float(torch.nan_to_num(xi, nan=0.0).max()),
               "mean_eval": float(torch.nan_to_num(xi[eval_pos], nan=0.0).mean())},
    }
    if harness:
        tot = {s: acc_xi[s]["A"].merge(acc_xi[s]["B"]).out() for s in acc_xi}
        loo_B = acc_half["hid_loo"]["B"].out()["kl_mean"]
        q_B = acc_xy["Q"]["B"].out()["kl_mean"]
        kl_B = {s: acc_xi[s]["B"].out()["kl_mean"] for s in acc_xi}
        chosen = min(XI0_GRID, key=lambda s: acc_xi[f"{s:g}"]["A"].out()["kl_mean"])  # noqa: F821  # min() вызывает lambda сразу; del acc_xi (501) позже — ложное pyflakes
        q_pos = acc_xy["Q"]["A"].out()["kl_pos"] + acc_xy["Q"]["B"].out()["kl_pos"]
        l_pos = acc_xy["loo"]["A"].out()["kl_pos"] + acc_xy["loo"]["B"].out()["kl_pos"]
        rec["harness"] = {
            "candidates_total": tot,
            "rescue_total": {s: 1.0 - tot[s]["kl_mean"] / kl_q for s in tot},
            "xi0_chosen_on_A": f"{chosen:g}",
            "kl_B": {"Q": q_B, "loo_w1": loo_B, **{f"w{s:g}": v for s, v in kl_B.items()}},
            "rescue_B_at_chosen": 1.0 - kl_B[f"{chosen:g}"] / max(loo_B, 1e-30),
            "rescue_B_w1": 1.0 - loo_B / max(q_B, 1e-30),
            "corr_xi_vs_dkl": corr([float(v) for v in xi[eval_pos]],
                                   [q - li for q, li in zip(q_pos, l_pos)]),
            "corr_xi_vs_klQ": corr([float(v) for v in xi[eval_pos]], q_pos),
            "note": "ξ₀ выбран по half_A (доки 0..half-1), rescue_B — на half_B (вложенно)",
        }
    del acc, acc_half, acc_xi, acc_xy
    del hid, hid_null, fit
    malloc_trim()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=",".join(str(x) for x in N_GRID))
    ap.add_argument("--store", default=str(STORE))
    ap.add_argument("--manifest", default=str(MANIFEST_IN))
    ap.add_argument("--out-name", default=OUT_NAME)
    ap.add_argument("--trackio-name", default="exp108_e16s_sb2_sweep_r1")
    a = ap.parse_args()
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(SEED)
    (ROOT / LOG_REL).parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    store_p, mani_p = Path(a.store), Path(a.manifest)
    store_sha = sha256_file(store_p)
    mani = json.loads(mani_p.read_text(encoding="utf-8"))
    assert mani["store_sha256"] == store_sha, f"G-store: {store_sha} != {mani['store_sha256']}"
    store = torch.load(store_p, map_location="cpu", weights_only=False)
    E_F = store["E_F"].contiguous()
    rows = store["rows"].long()
    n_pos_total = sum(T - ROWMIN for T in store["T_d"])
    for k_ in ("h_F", "h_Q", "z_F_rows"):
        assert store[k_].shape[0] == n_pos_total, f"G-store: {k_} {store[k_].shape[0]} != {n_pos_total}"
    assert store["z_F_rows"].shape[1] == rows.numel(), "G-store: z_F_rows x rows"
    assert len(store["T_d"]) == mani["n_docs"], "G-store: число доков"
    log(f"store ok sha={store_sha[:16]}… позиций={n_pos_total} строк={rows.numel()} rss={rss():.2f}G")

    anchor = json.loads(ANCHOR.read_text(encoding="utf-8"))["per_bits"]["4"]
    anc = {"Q": anchor["candidates"]["Q"]["kl_mean"], "EF": anchor["candidates"]["EF"]["kl_mean"],
           "hid_loo": anchor["rescue"]["hid_loo"], "fit_loo": anchor["rescue"]["fit_loo"]}
    log("якорь SB1 b=4: " + json.dumps(san(anc)))

    tr = Trackio(a.trackio_name, {
        "device": "cpu", "model": "Qwen/Qwen3.5-0.8B", "log": LOG_REL, "revision": "r1",
        "script_sha": sha256_file(Path(__file__)), "seed": SEED, "bits": BITS, "group": GROUP,
        "store_sha256": store_sha, "grid": a.grid, "k_blocks": K_BLOCKS,
        "max_eval_pos": MAX_EVAL_POS, "anchor_sha256": sha256_file(ANCHOR),
        "started_at": datetime.now().isoformat(),
    })

    E_Q = fake_quant(E_F, BITS).contiguous()

    tr.stage("emb_fit")
    G = (E_Q.T @ E_Q).double()
    B = (E_Q.T @ E_F).double()
    hold = torch.arange(0, E_F.shape[0], 8)
    mask = torch.ones(E_F.shape[0], dtype=torch.bool)
    mask[hold] = False
    Gh = (E_Q[hold].T @ E_Q[hold]).double()
    Bh = (E_Q[hold].T @ E_F[hold]).double()
    emb_grid = {}
    for lam in LAM_GRID_EMB:
        A = solve_ridge(G - Gh, B - Bh, lam)
        pred = E_Q[hold].double() @ A
        emb_grid[f"{lam:g}"] = 1.0 - float(((pred - E_F[hold].double()) ** 2).sum()) / float(
            (E_F[hold].double() ** 2).sum())
        del A, pred
    emb_lam = float(max(emb_grid, key=lambda k_: emb_grid[k_]))
    A_emb = solve_ridge(G, B, emb_lam).float()
    W_emb = (E_F @ A_emb.T).contiguous()
    rel_resid = float((E_F.double() - E_Q.double() @ A_emb.double()).norm() / E_F.double().norm())
    emb_meta = {"lam": emb_lam, "r2_holdout_grid": emb_grid, "rel_resid": rel_resid,
                "dist_from_I": float((A_emb - torch.eye(A_emb.shape[0])).norm()
                                     / A_emb.shape[0] ** 0.5)}
    log(f"emb: lam={emb_lam:g} r2_holdout={emb_grid[f'{emb_lam:g}']:.6f} "
        f"rel_resid={rel_resid:.4f} dist_I={emb_meta['dist_from_I']:.4f}")
    del G, B, Gh, Bh, A_emb
    malloc_trim()

    grid = [int(x) for x in a.grid.split(",") if x]
    art = {"machine": "e16s_sb2", "machine_subrevision": "r1", "revision": "r1",
           "started_at": datetime.now().isoformat(), "script_sha": sha256_file(Path(__file__)),
           "threads": TORCH_THREADS, "store": {"path": str(store_p), "sha256": store_sha},
           "store_manifest": mani, "anchor": {"path": str(ANCHOR), "sha256": sha256_file(ANCHOR),
                                              "values": anc},
           "rows": int(rows.numel()), "bits": BITS, "group": GROUP, "k_blocks": K_BLOCKS,
           "max_eval_pos": MAX_EVAL_POS, "xi0_grid": list(XI0_GRID),
           "thresholds": {"GATE_ANCHOR_REL": GATE_ANCHOR_REL, "GATE_ANCHOR_HID": GATE_ANCHOR_HID,
                          "GATE_NULL_MAX": GATE_NULL_MAX,
                          "GATE_NULL_ENTROPY_FRAC": GATE_NULL_ENTROPY_FRAC,
                          "GATE_P_MAX": GATE_P_MAX,
                          "pow_yes": 0.9, "pow_partial": 0.5, "spearman_min": 0.7},
           "emb": emb_meta, "points": {}}

    for N in grid:
        if N > len(store["T_d"]):
            continue
        rec = run_point(N, store, E_F, E_Q, W_emb, rows, tr)
        art["points"][str(N)] = rec
        dump_json_atomic(san(art), PARTIAL)
        log(f"N={N}: KL_Q={rec['candidates']['Q']['kl_mean']:.6g} EF={rec['rescue']['EF']:+.3f} "
            f"hid_loo={rec['rescue']['hid_loo']:+.3f} fit_loo={rec['rescue']['fit_loo']:+.3f} "
            f"emb={rec['rescue']['emb']:+.3f} null={rec['rescue']['null']:+.3f} "
            f"P={rec['rescue']['P']:+.3f} top1={rec['candidates']['Q']['top1_agree']:.3f} rss={rss():.2f}G")

    tr.stage("verdict")
    pts = art["points"]
    gates = {}
    if str(grid[0]) in pts and pts[str(grid[0])]["n_pos"] == N_POS_ANCHOR:
        p = pts[str(grid[0])]
        r = {"Q_rel": abs(p["candidates"]["Q"]["kl_mean"] / anc["Q"] - 1.0),
             "EF_rel": abs(p["candidates"]["EF"]["kl_mean"] / anc["EF"] - 1.0),
             "hid_loo_rescue": p["rescue"]["hid_loo"], "fit_loo_rescue": p["rescue"]["fit_loo"]}
        gates["G_anchor"] = {**r, "ok": (r["Q_rel"] <= GATE_ANCHOR_REL
                                         and r["EF_rel"] <= GATE_ANCHOR_REL
                                         and r["hid_loo_rescue"] < GATE_ANCHOR_HID
                                         and r["fit_loo_rescue"] < GATE_ANCHOR_HID)}
    last = str(grid[-1])
    p_last = pts[last]
    kl_null = p_last["candidates"]["null"]["kl_mean"]
    h_f = p_last["candidates"]["Q"]["entropy_F"]
    frac_h = kl_null / h_f if h_f > 0 else float("nan")
    gates["G_null"] = {"rescue": p_last["rescue"]["null"], "max": GATE_NULL_MAX,
                       "kl_null": kl_null, "entropy_F": h_f,
                       "frac_vs_entropy": frac_h, "entropy_frac_min": GATE_NULL_ENTROPY_FRAC,
                       "ok": p_last["rescue"]["null"] < GATE_NULL_MAX
                       and frac_h >= GATE_NULL_ENTROPY_FRAC}
    gates["G_P"] = {"rescue": pts[last]["rescue"]["P"], "max": GATE_P_MAX,
                    "ok": pts[last]["rescue"]["P"] < GATE_P_MAX}
    art["gate"] = gates
    for k_, g in gates.items():
        if not g["ok"]:
            log(f"GATE FAIL {k_}: {json.dumps(san(g), ensure_ascii=False)}")

    ns = [N for N in grid if str(N) in pts]
    res = [pts[str(N)]["rescue"]["hid_loo"] for N in ns]
    r_max = max(res) if res else float("nan")
    sp = spearman([float(x) for x in ns], res)

    def first_ge(th):
        for N, r_ in zip(ns, res):
            if r_ >= th:
                return N
        return None

    emb_vs_ef = [[N, pts[str(N)]["rescue"]["emb"] - pts[str(N)]["rescue"]["EF"]] for N in ns]
    art["label"] = {
        "power_verdict": ("SB2_POWER_YES" if (r_max >= 0.9 and sp >= 0.7)
                          else "SB2_POWER_PARTIAL" if r_max >= 0.5 else "SB2_POWER_NO"),
        "r_max_hid_loo": r_max, "spearman_N_vs_rescue": sp,
        "N_star_50": first_ge(0.5), "N_star_90": first_ge(0.9),
        "rescue_by_N": {str(N): res[i] for i, N in enumerate(ns)},
        "objective_mismatch": {"emb_minus_EF": emb_vs_ef,
                               "label": "SB2_OBJECTIVE_MISMATCH"
                               if all(d <= 0 for _, d in emb_vs_ef) else "NOT_REPRODUCED"},
        "gates_ok": all(g["ok"] for g in gates.values()),
    }
    if last in pts and "harness" in pts[last]:
        h = pts[last]["harness"]
        art["label"]["harness"] = {
            "rescue_B_at_chosen": h["rescue_B_at_chosen"], "xi0_chosen_on_A": h["xi0_chosen_on_A"],
            "corr_xi_vs_dkl": h["corr_xi_vs_dkl"],
            "label": "SB2_HARNESS_YES" if h["rescue_B_at_chosen"] >= 0.1 else "SB2_HARNESS_NO"}
    art["finished_at"] = datetime.now().isoformat()
    art["status"] = "ok"
    dst = OUT / a.out_name
    dump_json_atomic(san(art), dst)
    log(f"артефакт: {dst} sha256={sha256_file(dst)}")
    log("label: " + json.dumps(san(art["label"]), ensure_ascii=False))
    tr.finish({"verdict": art["label"]["power_verdict"], "r_max": r_max})
    log("E16S_SB2_SWEEP_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
