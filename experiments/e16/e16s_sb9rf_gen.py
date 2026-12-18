#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB9-RF — RF-readout диагностика SB9-нуля (E_F вместо E_Q), машина r1.

TZ: docs/TZ_E16S_SB9RF_READOUT.md (включая правки TZ-ревью R1, commit e8f89562).

Вопрос (один): под RF-readout (Q4-trunk + lm_head = E_F, диагностика НЕ
deployable) меняет ли dose-subtraction repair траекторию greedy-генерации
Q4 ближе к FP по сравнению с raw Q4+RF (M0-RF)?

Варианты: FP-референс (== SB9 FP по K1), M0-RF (без ремонта — новая база),
M1-RF bias, M2-RF diag, M3-RF rankK256, M4-RF dense_0.1 (главный),
M5-RF dense_10.

Гейты (TZ §4, ответы зафиксированы ДО данных):
  G0 fake_quant known-answer (копия gen1 G4).
  G1 known-answers синтеза (bias const / diag u=2x+3 / rankK rank-2).
  G2 fix-сверка: (i) пере-fit'нутые нормы 19.603/1.947/3.895 (tol 1e-3);
     (ii) double-fit на seeded-векторе (seed=SEED, float64, единичная
     норма) max|Δ| <= 1e-6 (публикуется как факт).
  G3 M0-RF-hooked (u_hat=0) == M0-RF raw — побайтово.
  G4 FP-greedy дважды — побайтово.
  G5 живость: медиана уникальных токенов/документ >= 5 на каждом варианте.
  G6 RF-сборка: lm_head(Q4-RF) == E_F стора побайтово; E_Q (embed_tokens)
     НЕ тронут (checksum до/после замены идентичен); vocab = 248320.
  G6b readout-эффект: на prefill первого документа Q4-RF
     argmax(h@E_Fᵀ) != argmax(h@E_Qᵀ) хотя бы на одной из 32 позиций.
  G7 logits-level readout: фактические logits модели Q4-RF на prefill ==
     h @ E_Fᵀ (max|Δ| <= 1e-6, fp32) — прямой тест, что forward читает
     lm_head=E_F, а не embed_tokens (правки Q1 R1-ревью).
  G7b провенанс E_F стора: E_F(sb2_store_b4.pt) == embed_tokens.weight
     FP-модели (max|Δ| = 0) — иначе RF-readout читает чужую матрицу.
  K3 статический якорь: PPL dense_0.1 == 46.7309 (30703 строки).
  K1 FP-референс == fp_reference_tokens из SB9-артефакта (побайтово,
     1024 токена) — cross-experiment identity gate.
  K2 M0-RF == M0-RQ (SB9-токены) побайтово при прошедшем G6b =
     противоречие (молчаливая подмена readout-объекта) => STOP-флаг
     NOT_INTERPRETABLE (правки Q1 R1-ревью).

Правило решения (TZ §5, ДО данных): ANSWER_YES_SB9RF iff
  (a) share_identical_tokens(M4-RF vs FP) > share_identical_tokens(M0-RF vs FP)
  И  (b) nll_fp_on_M4RF < nll_fp_on_M0RF.
Под-режимы NO (пре-декларированные, TZ §5 Q2 R1-ревью):
  (a)F/(b)F = метод закрыт; (a)F/(b)T = readout-сдвиг, не полный repair;
  (a)T/(b)F = частые FP-последовательности, не качество текста.

Артефакт: results/E16s/sb9rf_gen_r1.json (dump_json_atomic(obj, path)).
Маркер: SB9RF_DONE.
"""
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/survivor/work/prism")
sys.path.insert(0, str(ROOT))

from prism.infra import artifact_io  # G9-gate: import prism (lazy-ядро)

MODEL_PATH = "/data/Qwen/Qwen3.5-0.8B"
STORE = "/data/e16s_sb2/sb2_store_b4.pt"
STORE_MANIFEST = STORE.replace(".pt", "_manifest.json")
SB9_ART = ROOT / "results/E16s/sb9_trajrepair_gen_r1.json"
PIN = str(ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json")
OUT = ROOT / "results/E16s/sb9rf_gen_r1.json"
TRACK_NAME = "exp16s_sb9rf_r1"
REVISION = "r1"
SEED = 20261216

BITS, GROUP = 4, 128
PREFIX_LEN = 32
MAX_NEW = 32          # H = 32 токена на каждый вариант
N_PROMPTS = 32        # disc-окно генератора gen1/bundle-линии
LAMS_DENSE = (0.1, 10.0)   # M4 dense_0.1 (главный), M5 dense_10

PUB_NORMS = {"bias_c": 19.603, "diag_d": 1.947, "rankK_A_F": 3.895}
K3_PPL_DENSE_01 = 46.7309

# TZ §7 (правка Q3 R1-ревью): формула 8.9G не дотягивает до измеренного
# rss SB9-прогона с тем же residency-профилем (11.00G, аллокатор PyTorch
# + транзиенты загрузки) => PEAK_GB = 12.0 по ИЗМЕРЕННОМУ + slack.
PEAK_GB = 12.0
MIN_AVAIL_GB = 4.0

_t0 = time.time()


def _log(s: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|{round(time.time() - _t0, 1)}s] {s}", flush=True)


def rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return -1.0


def avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


# ---------------- trackio (правило 7.2) ----------------
TIO = None


def trackio_init(name: str, config: dict):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio: run {name}")
    except Exception as E:
        _log(f"trackio: недоступен ({E})")
        TIO = None


def tio_stage(name: str):
    if TIO is not None:
        try:
            TIO.log({**{name: 1}, "stage": name}, step=round(time.time() - _t0, 1))
        except Exception:
            pass


def tio_finish(status: str):
    if TIO is not None:
        try:
            TIO.log({"status": status, "wall_s": round(time.time() - _t0, 1)},
                    step=round(time.time() - _t0, 1))
            TIO.finish()
        except Exception:
            pass


# ---------------- fake_quant + quant_targets: ПОБАЙТОВАЯ КОПИЯ gen1/SB9 ----------------
def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    assert w.dim() == 2
    assert bits >= 2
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


def quant_targets(model):
    """Конвенция B линии (gen1/SB9): ВСЕ nn.Linear (numel>1) + embed_tokens
    (tied с lm_head — E_Q = fake_quant(E_F))."""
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


# ---------------- оценщики дозы: ПОБАЙТОВАЯ КОПИЯ классов SB9/universal ----------------
class Bias:
    def fit(self, x, u):
        self.c = u.mean(0)
        return self

    def __call__(self, x):
        return self.c.expand_as(x)


class Diag:
    def fit(self, x, u):
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.d = (xc * (u - mu)).sum(0) / (xc * xc).sum(0).clamp_min(1e-30)
        self.c = mu - self.d * mx
        return self

    def __call__(self, x):
        return x * self.d + self.c


class RankK:
    def __init__(self, kmax=256, ridge=1e-6):
        self.kmax, self.ridge = kmax, ridge

    def fit(self, x, u):
        n = x.shape[0]
        mx, mu = x.mean(0), u.mean(0)
        xc = x - mx
        self.mx = mx
        Cxx = xc.T @ xc / n
        _, V = torch.linalg.eigh(Cxx)
        K = max(16, min(self.kmax, x.shape[1], n // 8))
        P = V[:, -K:]
        Cpp = P.T @ Cxx @ P
        self.P = P
        self.A = torch.linalg.solve(Cpp + self.ridge * torch.eye(K, dtype=torch.float64),
                                    P.T @ (xc.T @ (u - mu) / n))
        self.c = mu
        self.K = K
        return self

    def __call__(self, x):
        return ((x - self.mx) @ self.P) @ self.A + self.c


def solve_spd(G, rhs):
    """Копия cand1/SB9: Cholesky-решение SPD-системы (dense ridge)."""
    L = torch.linalg.cholesky(G)
    return torch.cholesky_solve(rhs, L)


def fit_dense(xf, uf, lam):
    """Дозе-ридж cand1/SB9: u_hat(x) = x@B + b, нормальные уравнения
    (D+1)x(D+1), float64. Возвращает (B (D,D), b (D,))."""
    D = xf.shape[1]
    G = torch.zeros(D + 1, D + 1, dtype=torch.float64)
    G[0, 0] = float(xf.shape[0])
    G[0, 1:] = xf.sum(0)
    G[1:, 0] = xf.sum(0)
    G[1:, 1:] = xf.T @ xf
    rhs = torch.cat([uf.sum(0).unsqueeze(0), xf.T @ uf], 0)
    sc = float(G.diagonal()[1:].mean())
    G = G + lam * sc * torch.eye(D + 1, dtype=torch.float64)
    w = solve_spd(G, rhs)
    return w[1:].contiguous(), w[0]


# ---------------- rich_pass: КОПИЯ cand1/SB9 (NLL gold по чанкам словаря) ----------------
def rich_pass(H, E, gold, block=256, vchunk=16384):
    n = H.shape[0]
    nll = torch.zeros(n, dtype=torch.float64)
    for i in range(0, n, block):
        h = H[i:i + block].float()
        b = h.shape[0]
        m = torch.full((b,), -1e30, dtype=torch.float32)
        s = torch.zeros(b, dtype=torch.float32)
        for j in range(0, E.shape[0], vchunk):
            z = h @ E[j:j + vchunk].T
            mj = z.amax(1)
            nj = torch.maximum(m, mj)
            s = s * torch.exp(m - nj) + torch.exp(z - nj.unsqueeze(1)).sum(1)
            m = nj
        lse_i = m + torch.log(s)
        nll[i:i + b] = (lse_i - (h * E[gold[i:i + block]]).sum(1)).double()
    return {"nll": nll}


# ---------------- промпты (генератор gen1/bundle: load_prefixes) ----------------
def load_prefixes(lo: int, hi: int, tokenizer):
    """Промпты из окна [lo, hi) уникального по id списка (gen1/bundle)."""
    n_prompts = hi - lo
    texts = json.loads(Path(PIN).read_text())["texts"]
    ids, seen = [], set()
    for t in texts:
        enc = tokenizer(t, add_special_tokens=False)["input_ids"][:PREFIX_LEN]
        if len(enc) != PREFIX_LEN or tuple(enc) in seen:
            continue
        seen.add(tuple(enc))
        ids.append(enc)
        if len(ids) >= hi:
            break
    ids = ids[lo:hi]
    assert len(ids) == n_prompts, f"префиксов {len(ids)} < {n_prompts}"
    assert len({tuple(x) for x in ids}) == n_prompts
    return ids


# ---------------- repair-hook (копия SB9) ----------------
class RepairHook:
    """forward_pre_hook на lm_head: h' = h - u_hat(h).

    u_hat = None => тождество (M0-RF-hooked / G3). Параметры — float32.
    """

    def __init__(self):
        self.estimator_name = "identity"
        self._bias_c = None
        self._diag_d = None
        self._diag_c = None
        self._rk_P = None
        self._rk_A = None
        self._rk_mx = None
        self._rk_c = None
        self._dense_B = None
        self._dense_b = None

    def set_identity(self):
        self.estimator_name = "identity"

    def set_bias(self, c):
        self.estimator_name = "bias"
        self._bias_c = c.float()

    def set_diag(self, d, c):
        self.estimator_name = "diag"
        self._diag_d = d.float()
        self._diag_c = c.float()

    def set_rankk(self, P, A, mx, c):
        self.estimator_name = "rankK"
        self._rk_P = P.float()
        self._rk_A = A.float()
        self._rk_mx = mx.float()
        self._rk_c = c.float()

    def set_dense(self, B, b):
        self.estimator_name = "dense"
        self._dense_B = B.float()
        self._dense_b = b.float()

    def apply(self, h):
        if self.estimator_name == "identity":
            return h
        if self.estimator_name == "bias":
            return h - self._bias_c
        if self.estimator_name == "diag":
            return h - (h * self._diag_d + self._diag_c)
        if self.estimator_name == "rankK":
            u = ((h - self._rk_mx) @ self._rk_P) @ self._rk_A + self._rk_c
            return h - u
        if self.estimator_name == "dense":
            return h - (h @ self._dense_B + self._dense_b)
        raise ValueError(f"неизвестный оценщик: {self.estimator_name}")

    def __call__(self, module, inputs):
        h = inputs[0]
        return (self.apply(h),) + tuple(inputs[1:])


def gen_greedy(model, ids_batch, max_new=MAX_NEW):
    """Greedy-генерация батчем (все префиксы одной длины — без пэдинга)."""
    with torch.no_grad():
        out = model.generate(input_ids=ids_batch, max_new_tokens=max_new,
                             do_sample=False)
    return out


def gen_nll_on_text(model, prompt_ids, gen_tokens, chunk_docs=1):
    """NLL сгенерированной части (32 ток.) под моделью model: полный forward
    [prompt + gen], позиции 31..61 предсказывают токены 32..63. Возвращает
    среднее по позициям и документам (nat/токен)."""
    nlls = []
    seqs = [p + g for p, g in zip(prompt_ids, gen_tokens)]
    ids_all = torch.tensor(seqs, dtype=torch.long)
    for i in range(0, ids_all.shape[0], chunk_docs):
        with torch.no_grad():
            o = model(input_ids=ids_all[i:i + chunk_docs], use_cache=False)
        lg = o.logits[:, PREFIX_LEN - 1:PREFIX_LEN - 1 + MAX_NEW, :]
        lg = torch.log_softmax(lg.float(), dim=-1)
        idx = ids_all[i:i + chunk_docs, PREFIX_LEN:PREFIX_LEN + MAX_NEW].unsqueeze(-1)
        nlls.append(-lg.gather(-1, idx).sum(-1).mean().item())
    return sum(nlls) / len(nlls)


def main() -> int:
    torch.manual_seed(SEED)
    script_sha = __import__("hashlib").sha256(
        Path(__file__).read_bytes()).hexdigest()[:16]
    git_commit = os.popen("cd /home/survivor/work/prism && git rev-parse --short HEAD"
                          ).read().strip()

    av = avail_gb()
    _log(f"MEM | avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est={PEAK_GB}G")
    if av < MIN_AVAIL_GB:
        raise SystemExit(f"FATAL: avail {av:.1f}G < {MIN_AVAIL_GB}G (PEAK≈{PEAK_GB}G)")

    trackio_init(TRACK_NAME, {
        "device": "cpu", "revision": REVISION, "seed": SEED,
        "script_sha": script_sha, "git_commit": git_commit,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "n_prompts": N_PROMPTS, "max_new": MAX_NEW,
        "bits": BITS, "group": GROUP, "model": MODEL_PATH,
    })

    from transformers import AutoTokenizer, AutoModelForCausalLM

    # ============================ G0: fake_quant known-answer ============================
    # known-answer gen1 L157-162 (побайтовая копия): w = [7, -7], group=2 =>
    # scale = 7/qmax(4bit=7) = 1, квантизация точна => dev = 0
    w_known = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
    g0_dev = float((fake_quant(w_known, BITS, group=2) - w_known).abs().max())
    g0_zero = float(fake_quant(torch.zeros(4, 8), BITS, group=4).abs().max())
    assert g0_dev == 0.0, f"G0: fake_quant known-answer max|d|={g0_dev}"
    assert g0_zero == 0.0, f"G0: fake_quant zeros max={g0_zero}"
    _log(f"G0 fake_quant known-answer ok (dev={g0_dev}, zeros={g0_zero})")

    # ================== ФАЗА 1 (TZ §7 порядок): стор -> fit -> освободить ==================
    _log("ФАЗА 1: загрузка стора sb2_store_b4.pt (h_F/h_Q/E_F)...")
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    hf, hq, EF = st["h_F"].float(), st["h_Q"].float(), st["E_F"].float()
    Td = [int(v) for v in st["T_d"]]
    del st
    st_man = json.load(open(STORE_MANIFEST))
    ROWMIN = int(st_man["rowmin"])
    n_pos = hf.shape[0]
    assert n_pos == sum(max(0, T - ROWMIN) for T in Td), "конвенция ROWMIN не сходится"
    assert EF.shape == (248320, 1024), f"E_F shape {tuple(EF.shape)} != (248320, 1024)"
    _log(f"стор: n_pos={n_pos}, ROWMIN={ROWMIN}, E_F={tuple(EF.shape)}")

    tk = AutoTokenizer.from_pretrained(MODEL_PATH)
    pin = json.load(open(PIN))
    texts = pin["texts"]
    nd_req = min(len(Td), len(texts))
    off, o = [], 0
    for t in Td[:nd_req]:
        if o >= n_pos:
            break
        off.append((o, o + max(0, t - ROWMIN)))
        o += max(0, t - ROWMIN)
    nd = len(off)
    full_ids = [tk(texts[i], add_special_tokens=False)["input_ids"] for i in range(nd)]
    rows, gold, doc_id = [], [], []
    for i, (a, b) in enumerate(off):
        for p in range(a, b):
            tok = (p - a) + ROWMIN
            if tok + 1 >= len(full_ids[i]):
                continue
            rows.append(p)
            gold.append(full_ids[i][tok + 1])
            doc_id.append(i)
    rows_t = torch.tensor(rows, dtype=torch.long)
    gold_t = torch.tensor(gold, dtype=torch.long)
    doc_id_t = torch.tensor(doc_id, dtype=torch.long)
    n = len(rows)
    assert n == 30703, f"конвенция строк: n={n} != 30703 (как в SB9/universal)"
    _log(f"строки: n={n}, документов: {nd}")
    del full_ids

    # фит (JUDGE-1 split, float64) — детерминированный пере-fit как в SB9
    fit_d = [i for i in range(nd) if i % 4 < 2]
    sel_fit = torch.isin(doc_id_t, torch.tensor(fit_d))
    xf = hq[rows_t][sel_fit].double()
    uf = (hq[rows_t] - hf[rows_t])[sel_fit].double()
    _log(f"fit строк: {int(sel_fit.sum())} (доков {len(fit_d)})")

    m_bias = Bias().fit(xf, uf)
    m_diag = Diag().fit(xf, uf)
    m_rankk = RankK(kmax=256, ridge=1e-6).fit(xf, uf)
    rk_used = int(m_rankk.K)
    D = xf.shape[1]
    B4, b4 = fit_dense(xf, uf, LAMS_DENSE[0])
    B5, b5 = fit_dense(xf, uf, LAMS_DENSE[1])
    _log(f"оценщики готовы: bias ‖c‖={float(m_bias.c.norm()):.3f}, "
         f"diag ‖d‖={float(m_diag.d.norm()):.3f}, rankK(K={rk_used}) ‖A‖_F="
         f"{float(m_rankk.A.norm()):.3f}, dense_0.1 ‖B‖_F={float(B4.norm()):.3f}, "
         f"dense_10 ‖B‖_F={float(B5.norm()):.3f}")
    del xf, uf
    tio_stage("fits_done")

    # ============================ G1: known-answers синтеза ============================
    g3 = Bias().fit(torch.randn(100, 8, dtype=torch.float64),
                    torch.full((100, 8), 2.5, dtype=torch.float64))
    g3_cap = 1.0 - float(((torch.full((100, 8), 2.5) - g3(torch.randn(100, 8, dtype=torch.float64))) ** 2).sum()) / \
        float((torch.full((100, 8), 2.5) ** 2).sum())
    assert abs(g3_cap - 1.0) < 1e-12, f"G1 bias known-answer: capture={g3_cap}"

    x_syn = torch.randn(500, D, dtype=torch.float64)
    u_syn = 2.0 * x_syn + 3.0
    g4m = Diag().fit(x_syn, u_syn)
    g4_ok = (float((g4m.d - 2.0).abs().max()) < 1e-9
             and float((g4m.c - 3.0).abs().max()) < 1e-9)
    assert g4_ok, f"G1 diag known-answer: d-max|Δ|={float((g4m.d - 2.0).abs().max())}, " \
                  f"c-max|Δ|={float((g4m.c - 3.0).abs().max())}"

    g5_rng = torch.Generator()
    g5_rng.manual_seed(123)
    nsyn, Dsyn = 400, 16
    xh = torch.randn(nsyn, Dsyn, generator=g5_rng).double()
    u_in = xh[:, 0:3] @ torch.randn(3, Dsyn, generator=g5_rng).double()
    rk5 = RankK(kmax=6, ridge=1e-10)
    rk5.P = torch.eye(Dsyn, dtype=torch.float64)[:, :6]
    rk5.K, rk5.mx = 6, xh.mean(0)
    xcm = xh - xh.mean(0)
    rk5.A = torch.linalg.solve(
        (rk5.P.T @ (xcm.T @ xcm / nsyn) @ rk5.P) + 1e-12 * torch.eye(6),
        rk5.P.T @ (xcm.T @ u_in / nsyn))
    rk5.c = torch.zeros(Dsyn, dtype=torch.float64)
    sse0 = float((u_in * u_in).sum())
    c_in = 1.0 - float(((u_in - rk5(xh)) ** 2).sum()) / sse0
    u_tail = xh[:, -3:] @ torch.randn(3, Dsyn, generator=g5_rng).double()
    sse_t = float((u_tail * u_tail).sum())
    c_tail = 1.0 - float(((u_tail - rk5(xh)) ** 2).sum()) / sse_t
    assert c_in > 0.9 and c_tail < 0.5, \
        f"G1 rankK known-answer: в top-K capture={c_in:.4f}, в хвосте={c_tail:.4f}"
    _log(f"G1 known-answers синтеза ok (bias cap={g3_cap:.6f}, diag maxΔ ok, "
         f"rankK in={c_in:.4f} tail={c_tail:.4f})")

    # ============================ G2: fix-сверка ============================
    n_b = float(m_bias.c.norm())
    n_d = float(m_diag.d.norm())
    n_A = float(m_rankk.A.norm())
    g2_norms = {
        "bias_c": {"refitted": round(n_b, 4), "published": PUB_NORMS["bias_c"], "tol": 1e-3},
        "diag_d": {"refitted": round(n_d, 4), "published": PUB_NORMS["diag_d"], "tol": 1e-3},
        "rankK_A_F": {"refitted": round(n_A, 4), "published": PUB_NORMS["rankK_A_F"], "tol": 1e-3},
    }
    assert abs(n_b - PUB_NORMS["bias_c"]) < 1e-3, f"G2: ‖c‖={n_b:.3f} vs {PUB_NORMS['bias_c']}"
    assert abs(n_d - PUB_NORMS["diag_d"]) < 1e-3, f"G2: ‖d‖={n_d:.3f} vs {PUB_NORMS['diag_d']}"
    assert abs(n_A - PUB_NORMS["rankK_A_F"]) < 1e-3, \
        f"G2: ‖A‖_F={n_A:.3f} vs {PUB_NORMS['rankK_A_F']}"
    _log(f"G2 нормы совпадают: bias ‖c‖={n_b:.3f} (pub {PUB_NORMS['bias_c']}), "
         f"diag ‖d‖={n_d:.3f} (pub {PUB_NORMS['diag_d']}), "
         f"rankK ‖A‖_F={n_A:.3f} (pub {PUB_NORMS['rankK_A_F']})")

    # G2 (ii): double-fit детерминизм на фиксированном seeded-векторе
    g2_rng = torch.Generator()
    g2_rng.manual_seed(SEED)
    v_seed = torch.randn(D, generator=g2_rng).double()
    v_seed = v_seed / v_seed.norm()

    m_bias2 = Bias().fit(hq[rows_t][sel_fit].double(),
                         (hq[rows_t] - hf[rows_t])[sel_fit].double())
    m_diag2 = Diag().fit(hq[rows_t][sel_fit].double(),
                         (hq[rows_t] - hf[rows_t])[sel_fit].double())
    m_rankk2 = RankK(kmax=256, ridge=1e-6).fit(hq[rows_t][sel_fit].double(),
                                               (hq[rows_t] - hf[rows_t])[sel_fit].double())
    B4_2, b4_2 = fit_dense(hq[rows_t][sel_fit].double(),
                           (hq[rows_t] - hf[rows_t])[sel_fit].double(), LAMS_DENSE[0])
    B5_2, b5_2 = fit_dense(hq[rows_t][sel_fit].double(),
                           (hq[rows_t] - hf[rows_t])[sel_fit].double(), LAMS_DENSE[1])
    v_out = {
        "bias": float((m_bias(v_seed) - m_bias2(v_seed)).abs().max()),
        "diag": float((m_diag(v_seed) - m_diag2(v_seed)).abs().max()),
        "rankK": float((m_rankk(v_seed) - m_rankk2(v_seed)).abs().max()),
        "dense_0.1": float(((v_seed @ B4 + b4) - (v_seed @ B4_2 + b4_2)).abs().max()),
        "dense_10": float(((v_seed @ B5 + b5) - (v_seed @ B5_2 + b5_2)).abs().max()),
    }
    g2_max_diff = max(v_out.values())
    assert g2_max_diff <= 1e-6, f"G2 double-fit: max|Δ|={g2_max_diff:.3e} > 1e-6 (недетерминизм)"
    _log(f"G2 double-fit детерминизм: max|Δ| на seeded-векторе = {g2_max_diff:.3e} <= 1e-6")
    del m_bias2, m_diag2, m_rankk2, B4_2, b4_2, B5_2, b5_2, v_seed

    # ============================ K3: статический якорь dense_0.1 ============================
    _log("K3 pass: dense_0.1 PPL по всем строкам (chunked)...")
    hc_k3 = (hq[rows_t].double() - (hq[rows_t].double() @ B4 + b4)).float()
    R_k3 = rich_pass(hc_k3, EF, gold_t)
    ppl_k3 = math.exp(float(R_k3["nll"].mean()))
    assert abs(ppl_k3 - K3_PPL_DENSE_01) < 0.001, \
        f"K3: PPL dense_0.1 = {ppl_k3:.4f} vs опубликованный {K3_PPL_DENSE_01}"
    _log(f"K3 якорь: PPL dense_0.1 = {ppl_k3:.4f} (pub {K3_PPL_DENSE_01}) — совпадает")
    tio_stage("k3_anchor_done")
    del hc_k3

    # ФАЗА 1 завершена: освободить h_F/h_Q (E_F держать — станет весами lm_head)
    del hf, hq
    _log(f"ФАЗА 1 завершена: h_F/h_Q освобождены, rss={rss_gb():.2f}G")
    tio_stage("phase1_store_freed")

    # ================== ФАЗА 2: промпты + FP-модель (K1/G4) ==================
    prompts = load_prefixes(0, N_PROMPTS, tk)
    ids_batch = torch.tensor(prompts, dtype=torch.long)  # (32, 32)
    assert ids_batch.shape == (N_PROMPTS, PREFIX_LEN)
    _log(f"промпты: {ids_batch.shape}")

    _log("загрузка FP-модели (fp32)...")
    fp_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32)
    fp_model.eval()
    _log(f"FP модель готова: rss={rss_gb():.2f}G")

    # G7b: E_F стора == embed_tokens.weight FP-модели (провенанс, правка Q1 R1)
    fp_emb = fp_model.model.embed_tokens.weight.data.float()
    g7b_max = float((EF - fp_emb).abs().max())
    assert g7b_max == 0.0, f"G7b: E_F стора != embed_tokens FP-модели: max|Δ|={g7b_max}"
    _log(f"G7b провенанс E_F стора ok: max|Δ| vs FP embed_tokens = {g7b_max}")

    # G4: FP-greedy дважды → побайтово
    _log("FP-greedy pass 1...")
    fp_tok1 = gen_greedy(fp_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    _log("FP-greedy pass 2 (G4 детерминизм)...")
    fp_tok2 = gen_greedy(fp_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    g4_fp_diff = int((fp_tok1 != fp_tok2).sum())
    assert g4_fp_diff == 0, f"G4: FP-генерация недетерминирована: {g4_fp_diff} токенов"
    _log(f"G4 FP-детерминизм ok: 0 различий на {int(fp_tok1.numel())} токенов")

    # K1: FP-референс == SB9 fp_reference_tokens (cross-experiment identity)
    sb9 = json.load(open(SB9_ART))
    sb9_fp_tokens = sb9["fp_reference_tokens"]
    sb9_m0rq_tokens = sb9["variants"]["M0"]["tokens"]
    assert len(sb9_fp_tokens) == N_PROMPTS and len(sb9_fp_tokens[0]) == MAX_NEW, \
        f"SB9 fp_reference_tokens форма {len(sb9_fp_tokens)}x{len(sb9_fp_tokens[0])}"
    k1_diff = int((fp_tok1 != torch.tensor(sb9_fp_tokens, dtype=torch.long)).sum())
    assert k1_diff == 0, \
        f"K1: FP-референс != SB9 fp_reference_tokens: {k1_diff}/{int(fp_tok1.numel())} " \
        f"различий — промпты/модель/токенизатор изменились: STOP"
    _log(f"K1 FP-референс == SB9 fp_reference_tokens: 0 различий на {int(fp_tok1.numel())}")
    fp_tokens = fp_tok1.tolist()
    del fp_tok1, fp_tok2
    tio_stage("fp_reference_done")

    # ================== Q4-RF сборка (G6/G6b/G7) ==================
    _log("загрузка второй инстанции модели (для Q4-RF)...")
    q_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32)
    q_model.eval()
    targets = quant_targets(q_model)
    with torch.no_grad():
        for name, p in targets:
            p.data.copy_(fake_quant(p.data, BITS))
    n_quant = len(targets)
    _log(f"Q4 квантована (конвенция B): {n_quant} тензоров, rss={rss_gb():.2f}G")

    # E_Q checksum до замены lm_head (G6: embed_tokens не тронут)
    eq_sum_before = float(q_model.model.embed_tokens.weight.data.float().sum())

    # RF-сборка: lm_head = E_F (untied: embed_tokens остаётся E_Q)
    import torch.nn as nn
    new_head = nn.Linear(1024, 248320, bias=False)
    with torch.no_grad():
        new_head.weight.data.copy_(EF)
    q_model.lm_head = new_head

    # G6: lm_head(Q4-RF) == E_F стора побайтово; E_Q не тронут; vocab
    g6_head_max = float((q_model.lm_head.weight.data.float() - EF).abs().max())
    assert g6_head_max == 0.0, f"G6: lm_head != E_F стора: max|Δ|={g6_head_max}"
    eq_sum_after = float(q_model.model.embed_tokens.weight.data.float().sum())
    assert eq_sum_after == eq_sum_before, \
        f"G6: embed_tokens (E_Q) изменён при сборке RF: sum {eq_sum_before} -> {eq_sum_after}"
    eq_untouched = True
    eq_shape = tuple(q_model.model.embed_tokens.weight.shape)
    assert eq_shape == (248320, 1024), f"G6: E_Q shape {eq_shape}"
    _log(f"G6 RF-сборка ok: lm_head==E_F max|Δ|={g6_head_max}, E_Q не тронут "
         f"(sum before/after = {eq_sum_before:.6f})")

    # G6b + G7: prefill первого документа Q4-RF
    _log("G6b/G7: forward prefill первого документа Q4-RF...")
    ids0 = ids_batch[0:1]
    captured = {}
    def _capture_input(module, inputs):
        captured["h"] = inputs[0].detach()
    cap_handle = q_model.lm_head.register_forward_pre_hook(_capture_input)
    with torch.no_grad():
        o0 = q_model(input_ids=ids0, use_cache=False)
    cap_handle.remove()   # снять capture-hook ПЕРЕД генерацией (правильный API)
    logits_model = o0.logits[0].float()              # (32, 248320)
    h_prefill = captured["h"][0].float()             # (32, 1024)
    logits_manual = h_prefill @ EF.T                 # (32, 248320)
    eq_w = q_model.model.embed_tokens.weight.data    # E_Q (248320, 1024) fp32
    logits_manual_q = h_prefill @ eq_w.T             # (32, 248320)
    g7_max = float((logits_model - logits_manual).abs().max())
    assert g7_max <= 1e-6, \
        f"G7: logits модели != h @ E_Fᵀ: max|Δ|={g7_max:.3e} > 1e-6 — forward читает " \
        f"НЕ lm_head=E_F (молчаливая подмена readout-объекта): STOP"
    _log(f"G7 logits-level readout ok: max|Δ|(logits, h@E_Fᵀ) = {g7_max:.3e} <= 1e-6")
    arg_f = logits_manual.argmax(dim=1)
    arg_q = logits_manual_q.argmax(dim=1)
    g6b_diff_positions = int((arg_f != arg_q).sum())
    assert g6b_diff_positions >= 1, \
        "G6b: argmax(h@E_Fᵀ) == argmax(h@E_Qᵀ) на всех 32 позициях — замена readout " \
        "не сработала (молчаливая подмена): STOP"
    _log(f"G6b readout-эффект ok: различий argmax E_F vs E_Q = {g6b_diff_positions}/32 позиций")
    del logits_model, logits_manual, logits_manual_q, h_prefill, o0, captured, EF
    # EF освобождён: его значения живут в lm_head.weight (копия при сборке)
    _log(f"EF освобождён (значения в lm_head.weight), rss={rss_gb():.2f}G")

    # ================== M0-RF raw (без hook) ==================
    _log("M0-RF raw (Q4 + E_F-readout, без ремонта)...")
    m0r_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    m0rq_tokens = m0r_tok.tolist()

    # K2: M0-RF == M0-RQ побайтово при прошедшем G6b = противоречие (правки Q1 R1)
    k2_diff = int((m0r_tok != torch.tensor(sb9_m0rq_tokens, dtype=torch.long)).sum())
    k2_contradiction = (k2_diff == 0)
    if k2_contradiction:
        _log("FATAL K2: M0-RF == M0-RQ побайтово при прошедшем G6b/G7 — "
             "противоречие (молчаливая подмена readout-объекта): STOP-флаг")
    else:
        _log(f"K2: M0-RF != M0-RQ: различий токенов = {k2_diff}/{int(m0r_tok.numel())} "
             f"(readout влияет на генерацию, как ожидается)")
    tio_stage("m0_rf_done")

    # hook на lm_head Q4-RF
    hook = RepairHook()
    hook.set_identity()
    q_model.lm_head.register_forward_pre_hook(hook)

    # G3: M0-RF-hooked (u_hat=0) == M0-RF raw побайтово
    _log("M0-RF-hooked (u_hat=0) — G3 тождество...")
    m0rh_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    g3_diff = int((m0rh_tok != m0r_tok).sum())
    assert g3_diff == 0, f"G3: hook-pipeline изменил токены: {g3_diff}/{int(m0r_tok.numel())}"
    _log(f"G3 M0-тождество ok: 0 различий на {int(m0r_tok.numel())} токенов")
    del m0r_tok, m0rh_tok

    # ================== M1-RF..M5-RF ==================
    variants = {}
    variants["M0-RF"] = {"estimator": "none", "tokens": m0rq_tokens}
    spec = {
        "M1-RF": ("bias", lambda: hook.set_bias(m_bias.c)),
        "M2-RF": ("diag", lambda: hook.set_diag(m_diag.d, m_diag.c)),
        "M3-RF": (f"rankK{rk_used}",
                  lambda: hook.set_rankk(m_rankk.P, m_rankk.A, m_rankk.mx, m_rankk.c)),
        "M4-RF": ("dense_0.1", lambda: hook.set_dense(B4, b4)),
        "M5-RF": ("dense_10", lambda: hook.set_dense(B5, b5)),
    }
    for mname, (est_name, setter) in spec.items():
        _log(f"{mname} ({est_name}) greedy...")
        setter()
        tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
        variants[mname] = {"estimator": est_name, "tokens": tok.tolist()}
        if mname == "M1-RF":
            # designed-scenario guard (п.2): hook обязан сработать
            hook_diff = int((tok != torch.tensor(m0rq_tokens, dtype=torch.long)).sum())
            assert hook_diff > 0, "FATAL: M1-RF == M0-RF — hook на lm_head не сработал"
            _log(f"hook-firing guard: M1-RF vs M0-RF различий токенов = {hook_diff} > 0")
        del tok
        tio_stage(f"{mname}_generated")
    hook.set_identity()
    _log(f"ФАЗА 2 завершена: rss={rss_gb():.2f}G")
    tio_stage("phase2_generation_done")

    # ================== ФАЗА 3: cross-NLL (FP+Q4-RF резидентны) ==================
    _log("ФАЗА 3: cross-NLL: nll_fp_on_V (FP forward) + nll_V_on_V (Q4-RF forward)...")
    nll_tab = {}
    for mname in ("M0-RF", "M1-RF", "M2-RF", "M3-RF", "M4-RF", "M5-RF"):
        est_name = variants[mname]["estimator"]
        if est_name == "none":
            hook.set_identity()
        elif est_name == "bias":
            hook.set_bias(m_bias.c)
        elif est_name == "diag":
            hook.set_diag(m_diag.d, m_diag.c)
        elif est_name.startswith("rankK"):
            hook.set_rankk(m_rankk.P, m_rankk.A, m_rankk.mx, m_rankk.c)
        elif est_name == "dense_0.1":
            hook.set_dense(B4, b4)
        elif est_name == "dense_10":
            hook.set_dense(B5, b5)
        # nll_self на собственном тексте: для M0-RF hook=identity (без ремонта)
        nll_self = gen_nll_on_text(q_model, prompts, variants[mname]["tokens"])
        hook.set_identity()
        nll_fp_on = gen_nll_on_text(fp_model, prompts, variants[mname]["tokens"])
        nll_tab[mname] = {"nll_self": round(nll_self, 6), "nll_fp_on": round(nll_fp_on, 6)}
        _log(f"  {mname}: nll_self={nll_self:.4f}, nll_fp_on={nll_fp_on:.4f}")
    nll_fp_self = gen_nll_on_text(fp_model, prompts, fp_tokens)
    nll_tab["FP"] = {"nll_self": round(nll_fp_self, 6), "nll_fp_on": None,
                     "note": "nll_self = nll_fp_on_FP"}
    _log(f"  FP: nll_self={nll_fp_self:.4f}")
    tio_stage("nll_done")

    # ================== G5 живость ==================
    def uniq_median(toks):
        return float(np.median([len(set(t)) for t in toks]))

    g5 = {v: uniq_median(variants[v]["tokens"]) for v in variants}
    g5_ref_fp = uniq_median(fp_tokens)
    g5_ok = all(v >= 5 for v in g5.values()) and g5_ref_fp >= 5
    _log(f"G5 живость (медиана уникальных токенов/документ): "
         f"FP={g5_ref_fp:.0f}, " + ", ".join(f"{k}={v:.0f}" for k, v in g5.items()))
    if not g5_ok:
        _log("G5 ПРОВАЛЕН: генерация схлопнулась — артефакт публикуется, вывод не делается")

    # ================== метрики vs FP ==================
    fp_t = torch.tensor(fp_tokens, dtype=torch.long)

    def vs_fp(toks):
        t = torch.tensor(toks, dtype=torch.long)
        eq = (t == fp_t)                      # (32, 32)
        share = float(eq.float().mean())
        first_div = []
        for i in range(N_PROMPTS):
            neq = (~eq[i]).cpu().numpy()
            d = int(np.argmax(neq)) if neq.any() else MAX_NEW
            first_div.append(d)
        # TZ SB9-RF §2: публикуется ТОЛЬКО first_div_step_mean (истинный LCP);
        # lcp_mean-колонна (эратта SB9) НЕ включается.
        return {"share_identical_tokens": round(share, 6),
                "first_div_step_mean": round(float(np.mean(first_div)), 4),
                "per_doc_share": [float(eq[i].float().mean()) for i in range(N_PROMPTS)]}

    metrics = {}
    for mname in ("M0-RF", "M1-RF", "M2-RF", "M3-RF", "M4-RF", "M5-RF"):
        metrics[mname] = vs_fp(variants[mname]["tokens"])
    _log("метрики vs FP: " + ", ".join(
        f"{k}={metrics[k]['share_identical_tokens']:.4f}" for k in metrics))

    # ================== ось C: split-half even/odd ==================
    axis_c = {}
    for mname in ("M0-RF", "M4-RF"):
        t = torch.tensor(variants[mname]["tokens"], dtype=torch.long)
        eq = (t == fp_t)
        axis_c[mname] = {
            "even_share": round(float(eq[0::2].float().mean()), 6),
            "odd_share": round(float(eq[1::2].float().mean()), 6),
        }
    _log(f"ось C (even/odd share vs FP): " +
         ", ".join(f"{k}={v['even_share']:.4f}/{v['odd_share']:.4f}"
                   for k, v in axis_c.items()))

    # ================== правило решения (TZ §5) ==================
    share_M4 = metrics["M4-RF"]["share_identical_tokens"]
    share_M0 = metrics["M0-RF"]["share_identical_tokens"]
    nll_fp_M4 = nll_tab["M4-RF"]["nll_fp_on"]
    nll_fp_M0 = nll_tab["M0-RF"]["nll_fp_on"]
    crit_a = share_M4 > share_M0
    crit_b = nll_fp_M4 < nll_fp_M0
    if crit_a and crit_b:
        answer = "ANSWER_YES_SB9RF"
    else:
        answer = "ANSWER_NO_SB9RF"
    subregime = f"(a){'T' if crit_a else 'F'}/(b){'T' if crit_b else 'F'}"
    # пре-декларированные интерпретации под-режимов (TZ §5, Q2 R1-ревью)
    SUBREGIME_NOTES = {
        "ANSWER_YES_SB9RF": "SB9-RQ NO + SB9-RF YES => «ремонт работает в "
                            "state-пространстве, E_Q-readout доминирует "
                            "повреждение» (альтернатива «E_F читает состояния "
                            "Q4 иначе» — проверяется K3/M0-RF-базой)",
        "ANSWER_NO_SB9RF:(a)F/(b)F": "«ремонт не делает ничего ни по токенам ни "
                                     "по NLL на RF-readout» (метод закрыт как "
                                     "кандидат на этом носителе)",
        "ANSWER_NO_SB9RF:(a)F/(b)T": "«ремонт смещает текст в сторону FP по NLL, "
                                     "но не по token-идентичности — readout-"
                                     "сдвиг, не полный repair» (та же картина, "
                                     "что SB9-RQ)",
        "ANSWER_NO_SB9RF:(a)T/(b)F": "«токены ближе к FP, но текст «нелепее» по "
                                     "FP-NLL — repair подбирает частые FP-"
                                     "последовательности, не качество текста»",
    }
    mech_note = SUBREGIME_NOTES[
        "ANSWER_YES_SB9RF" if answer == "ANSWER_YES_SB9RF"
        else f"ANSWER_NO_SB9RF:{subregime}"]
    ranking = {k: metrics[k]["share_identical_tokens"] for k in
               ("M0-RF", "M1-RF", "M2-RF", "M3-RF", "M4-RF", "M5-RF")}
    ranking_sorted = dict(sorted(ranking.items(), key=lambda kv: -kv[1]))
    _log(f"ПРАВИЛО: (a) {share_M4:.4f} > {share_M0:.4f} = {crit_a}; "
         f"(b) {nll_fp_M4:.4f} < {nll_fp_M0:.4f} = {crit_b} => {answer} {subregime}")

    # ================== артефакт ==================
    decision = {
        "rule": "ANSWER_YES_SB9RF iff (a) share_identical(M4-RF vs FP) > "
                "share_identical(M0-RF vs FP) И (b) nll_fp_on_M4RF < "
                "nll_fp_on_M0RF (TZ §5, зафиксировано ДО данных)",
        "a_share_identical": {"M4-RF": share_M4, "M0-RF": share_M0,
                              "M4_gt_M0": bool(crit_a)},
        "b_nll_fp_on": {"M4-RF": nll_fp_M4, "M0-RF": nll_fp_M0,
                        "M4_lt_M0": bool(crit_b)},
        "answer": answer,
        "subregime": subregime,
        "mechanism_note": mech_note,
        "sb9_rq_outcome": "ANSWER_NO_SB9 (a)F/(b)T — зафиксирован в "
                          "results/E16s/sb9_trajrepair_gen_r1.json",
        "secondary_ranking_share_vs_fp": ranking_sorted,
        "selection_note": "M4 dense_0.1 = a posteriori-селекция на статической "
                          "линии (max из 7 кандидатов, связанные данные), "
                          "пре-регистрирована ДО данных SB9/SB9-RF (TZ §5)",
        "K2_contradiction": bool(k2_contradiction),
        "K2_note": "M0-RF == M0-RQ побайтово при прошедшем G6b = противоречие "
                   "(молчаливая подмена readout-объекта) => NOT_INTERPRETABLE",
    }
    if k2_contradiction:
        decision["answer"] = "NOT_INTERPRETABLE_K2_CONTRADICTION"

    artifact = {
        "meta": {
            "revision": REVISION,
            "script": Path(__file__).as_posix(),
            "script_sha": script_sha,
            "git_commit": git_commit,
            "seed": SEED,
            "wall_s": round(time.time() - _t0, 1),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "peak_est_gb": PEAK_GB,
            "peak_rss_gb": round(rss_gb(), 3),
            "tz": "docs/TZ_E16S_SB9RF_READOUT.md",
            "machine_note": "Q4 = конвенция B линии (все Linear numel>1 + "
                            "embed_tokens tied, b=4 group=128, E_Q = "
                            "fake_quant(E_F)); RF-readout: lm_head = E_F "
                            "(untied, embed_tokens остаётся E_Q); greedy",
            "readout_note": "RF-readout (E_F) = ДИАГНОСТИЧЕСКИЙ объект, НЕ "
                            "deployable (TZ §8); RQ (E_Q) = deployable (SB9)",
            "estimators_fit": "JUDGE-1 split (fit doc i%4<2), sb2_store_b4.pt, "
                              "float64, детерминированный пере-fit (как SB9)",
            "sb9_artifact_reference": str(SB9_ART),
            "debts": [
                "данные = discovery-набор (32 промпта) — не holdout-подтверждение "
                "(AGENTS п.15)",
                "ось A x C ортогональность не замерена — статус <= CONCORDANT_PARTIAL",
                "RF-readout = диагностика, не deployable объект (TZ §8)",
            ],
        },
        "gates": {
            "G0_fake_quant_known": {"max_dev": g0_dev, "zeros_max": g0_zero},
            "G1_synthetic_known": {
                "bias_capture": g3_cap, "diag_ok": True,
                "rankK_capture_in": round(c_in, 4),
                "rankK_capture_tail": round(c_tail, 4),
            },
            "G2_fix_verification": {
                "norms": g2_norms,
                "double_fit_seeded_max_diff": g2_max_diff,
                "seeded_vector_seed": SEED,
            },
            "G3_M0_RF_identity": {"n_token_diff": g3_diff,
                                  "note": "M0-RF-hooked (u_hat=0) == M0-RF raw, побайтово"},
            "G4_fp_determinism": {"n_token_diff": g4_fp_diff},
            "G5_liveness_median_unique_tokens_per_doc": {**{"FP": g5_ref_fp}, **g5,
                                                         "threshold": 5,
                                                         "pass": bool(g5_ok)},
            "G6_rf_assembly": {
                "lm_head_vs_EF_store_max_abs_diff": g6_head_max,
                "E_Q_untouched": eq_untouched,
                "vocab": 248320,
            },
            "G6b_readout_effect": {
                "argmax_diff_positions_EF_vs_EQ": g6b_diff_positions,
                "n_positions": 32,
                "pass": bool(g6b_diff_positions >= 1),
            },
            "G7_logits_level_readout": {
                "max_abs_diff_logits_vs_h_at_EF": g7_max, "tol": 1e-6,
                "note": "forward реально читает lm_head=E_F (правки Q1 R1-ревью)",
            },
            "G7b_EF_store_provenance": {
                "max_abs_diff_EF_store_vs_FP_embed": g7b_max,
                "note": "E_F стора == embed_tokens.weight FP-модели",
            },
            "K3_static_anchor_dense_01": {
                "ppl": round(ppl_k3, 4), "published": K3_PPL_DENSE_01,
                "n_rows": n,
            },
            "K1_fp_reference_vs_SB9": {
                "n_token_diff": k1_diff,
                "note": "FP-greedy == fp_reference_tokens из SB9-артефакта, побайтово",
            },
            "K2_M0_RF_vs_M0_RQ": {
                "n_token_diff": k2_diff,
                "contradiction": bool(k2_contradiction),
                "note": "M0-RF vs M0-RQ (SB9-токены); == побайтово при прошедшем "
                        "G6b = противоречие => STOP-флаг (правки Q1 R1-ревью)",
            },
        },
        "fit_summary": {
            "n_fit_rows": int(sel_fit.sum()),
            "norms": {
                "bias_c": round(n_b, 4), "diag_d": round(n_d, 4),
                "rankK_A_F": round(n_A, 4), "rankK_K": rk_used,
                "dense_01_B_F": round(float(B4.norm()), 4),
                "dense_10_B_F": round(float(B5.norm()), 4),
            },
        },
        "fp_reference_tokens": fp_tokens,
        "variants": {k: {"estimator": v["estimator"], "tokens": v["tokens"]}
                     for k, v in variants.items()},
        "metrics_vs_fp": metrics,
        "nll_table": nll_tab,
        "axis_c_split_half": axis_c,
        "decision": decision,
        "axes_note": "Ось A = token-идентичность vs cross-NLL (2 readout); "
                     "ось B = 5 оценщиков дозы = REPLICATED_BY_ESTIMATOR, не "
                     "репликация; ось C = even/odd split-half; ось D = readout-"
                     "режим RQ vs RF (смена объекта readout, НЕ репликация). "
                     "Статус <= CONCORDANT_PARTIAL.",
    }
    artifact_io.dump_json_atomic(artifact, OUT)
    _log(f"артефакт: {OUT}")
    _log(f"SB9RF wall={round(time.time() - _t0, 1)}s rss={rss_gb():.2f}G "
         f"answer={decision['answer']} {subregime}")
    tio_finish("ok")
    print("SB9RF_DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BaseException as e:
        _log(f"CRASH: {type(e).__name__}: {e}")
        tio_finish(f"crash:{type(e).__name__}")
        raise
