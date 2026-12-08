#!/usr/bin/env python
"""E16S SB2, фаза A: извлечение store (h_F, h_Q, z_F на фиксированных строках, E_F).

Store — единственный источник данных для фазы B (правило 10: вердикт пересчитывается
диск-онли). Форвардов в фазе B нет.

Модель: Qwen3.5-0.8B fp32 (F) и та же модель после симметричного RTN b=4 по группам 128
вдоль входной размерности (все Linear + tied embedding). Доки: префикс пина n512, каждый
обрезан до CAP=64 токенов (как в SB1), позиции 2..T-1.

Выход: /data/e16s_sb2/sb2_store_b4.pt (torch.save) + манифест json; маркер E16S_SB2_EXTRACT_DONE.
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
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
sys.path.insert(0, str(ROOT / "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
PIN = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
PIN_N8 = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json"
PIN_N8_SHA = "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4"
T_D_ANCHOR = [64, 64, 42, 64, 64, 64, 50, 64]      # поле SB1 — якорь (G-field)
N_POS_ANCHOR = 460
N_ROWS_ANCHOR = 2609                                # union(top20) поля SB1 — якорь (G-rows)

CAP = 64
ROWMIN = 2
GROUP = 128
BITS = 4
TOPN = 20
N_DOCS_MAX = 512
TORCH_THREADS = 6
CH = 64
STORE_DIR = Path("/data/e16s_sb2")
STORE = STORE_DIR / "sb2_store_b4.pt"
MANIFEST = STORE_DIR / "sb2_store_b4_manifest.json"
LOG_REL = "logs/E16s/e16s_sb2_extract_r1.log"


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


# ---------------------------------------------------------------- модель и квантование
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    m = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    return tok, m


def quant_targets(model) -> list[tuple[str, torch.nn.Parameter]]:
    out, seen = [], set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() > 1:
            if mod.weight.data_ptr() in seen:
                continue
            seen.add(mod.weight.data_ptr())
            out.append((name + ".weight", mod.weight))
    emb = model.model.embed_tokens.weight
    if emb.data_ptr() not in seen:
        out.append(("model.embed_tokens.weight", emb))
    return out


def fake_quant(w: torch.Tensor, bits: int = BITS, group: int = GROUP) -> torch.Tensor:
    assert w.dim() == 2, f"ожидался 2D вес, получено {tuple(w.shape)}"
    assert bits >= 2, (f"bits={bits} < 2: qmax = 0 ⇒ scale = inf ⇒ 0·inf = NaN "
                       "(гейт 5.2 спеки TB7b; designed-сценарий проверен exec-ом)")
    out_f, in_f = w.shape
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (x / scale).round().clamp_(-qmax, qmax) * scale


def quantize_model_(model, bits: int = BITS) -> dict:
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


def fwd_hidden(model, docs, expect: int | None) -> torch.Tensor:
    H = []
    with torch.no_grad():
        for ids in docs:
            o = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            H.append(o.last_hidden_state[0, ROWMIN:].float())
            del o
    h = torch.cat(H, 0)
    if expect is not None:
        assert h.shape[0] == expect, f"позиций {h.shape[0]} != {expect}"
    return h


@torch.no_grad()
def rows_logits(H: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """[N,D] @ [R,D]^T -> [N,R] fp32 (только фиксированные строки)."""
    outs = []
    for i in range(0, H.shape[0], 512):
        outs.append(H[i:i + 512] @ W.T)
    return torch.cat(outs, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-docs", type=int, default=N_DOCS_MAX)
    a = ap.parse_args()
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(0)
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / LOG_REL).parent.mkdir(parents=True, exist_ok=True)

    pin_sha = sha256_file(PIN)
    pin_n8_sha = sha256_file(PIN_N8)
    assert pin_n8_sha == PIN_N8_SHA, f"пин n8: {pin_n8_sha} != {PIN_N8_SHA}"
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
    n8 = json.loads(PIN_N8.read_text(encoding="utf-8"))["texts"]
    assert texts[:8] == n8, "вложенность нарушена: texts[:8] != пин n8"

    tr = Trackio("exp107_e16s_sb2_extract_r1", {
        "device": "cpu", "model": str(MODEL), "log": LOG_REL, "revision": "r1",
        "script_sha": sha256_file(Path(__file__)), "seed": 0, "bits": BITS, "group": GROUP,
        "cap": CAP, "rowmin": ROWMIN, "n_docs_max": a.limit_docs,
        "pin": str(PIN), "pin_sha256": pin_sha, "started_at": datetime.now().isoformat(),
    })

    tr.stage("load_tok_F")
    tok, mF = load_model()
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=CAP).input_ids
            for t in texts[:a.limit_docs]]
    lens = [int(d.shape[1]) for d in docs]
    n_pos = sum(T - ROWMIN for T in lens)
    log(f"доков {len(docs)} позиций {n_pos} rss={rss():.2f}G")

    tr.stage("gate_field")
    if a.limit_docs >= 8:
        assert lens[:8] == T_D_ANCHOR, f"G-field: T_d={lens[:8]} != {T_D_ANCHOR}"
        assert sum(T - ROWMIN for T in lens[:8]) == N_POS_ANCHOR, "G-field: позиций != 460"
        log("G-field ok: T_d[:8] совпадает с полем SB1")

    # --- E_F и h_F; строки readout — union(top20) по первым 8 докам (как в SB1)
    tr.stage("fwd_F")
    E_F = mF.model.embed_tokens.weight.detach().clone()
    h_F = fwd_hidden(mF, docs, expect=n_pos)
    log(f"h_F {tuple(h_F.shape)} rss={rss():.2f}G")

    tr.stage("rows_and_zF")
    z8 = rows_logits(h_F[:N_POS_ANCHOR], E_F)
    rows = torch.unique(torch.topk(z8, TOPN, dim=1).indices.reshape(-1))
    del z8
    if a.limit_docs >= 8:
        assert rows.numel() == N_ROWS_ANCHOR, f"G-rows: {rows.numel()} != {N_ROWS_ANCHOR}"
        log(f"G-rows ok: {rows.numel()} строк совпадает с полем SB1")
    z_F_rows = rows_logits(h_F, E_F[rows])
    log(f"z_F_rows {tuple(z_F_rows.shape)} rss={rss():.2f}G")

    tr.stage("free_F")
    del mF
    malloc_trim()

    # --- квантованная модель
    tr.stage("load_Q_quant")
    _, mQ = load_model()
    q = quantize_model_(mQ, BITS)
    E_Q = mQ.model.embed_tokens.weight.detach().clone()
    E_Q_re = fake_quant(E_F, BITS)
    diff = float((E_Q - E_Q_re).abs().max())
    assert diff == 0.0, f"G-bits: E_Q из модели != fake_quant(E_F), max|d|={diff}"
    log("G-bits ok (max|d|=0), quant rel_err: " + json.dumps(san(q), ensure_ascii=False))

    tr.stage("fwd_Q")
    h_Q = fwd_hidden(mQ, docs, expect=n_pos)
    log(f"h_Q {tuple(h_Q.shape)} rss={rss():.2f}G")
    del mQ
    malloc_trim()

    tr.stage("save_store")
    tmp = STORE.with_suffix(".tmp.pt")
    torch.save({
        "h_F": h_F, "h_Q": h_Q, "z_F_rows": z_F_rows, "E_F": E_F, "rows": rows.int(),
        "T_d": lens,
        "doc_sha": [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts[:a.limit_docs]],
    }, tmp)
    os.replace(tmp, STORE)
    store_sha = sha256_file(STORE)
    del h_F, h_Q, z_F_rows, E_F
    malloc_trim()

    mani = {
        "machine": "e16s_sb2_extract", "revision": "r1", "started_at": datetime.now().isoformat(),
        "finished_at": datetime.now().isoformat(), "status": "ok",
        "pin": str(PIN), "pin_sha256": pin_sha, "pin_n8_sha256": pin_n8_sha,
        "store": str(STORE), "store_sha256": store_sha, "store_bytes": STORE.stat().st_size,
        "bits": BITS, "group": GROUP, "cap": CAP, "rowmin": ROWMIN,
        "n_docs": len(docs), "n_pos": n_pos, "n_rows": int(rows.numel()),
        "lens": lens, "quant_rel_err": q, "script_sha": sha256_file(Path(__file__)),
        "gates": {"G_field": True, "G_rows": True, "G_bits": True},
        "rss_gb": round(rss(), 2),
    }
    dump_json_atomic(san(mani), MANIFEST)
    log(f"store: {STORE} sha256={store_sha} bytes={STORE.stat().st_size}")
    log(f"манифест: {MANIFEST}")
    tr.finish({"n_pos": n_pos, "store_sha256": store_sha})
    log("E16S_SB2_EXTRACT_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
