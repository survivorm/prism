#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB10 — on-policy (policy-matched) mean-dose repair в живой
greedy-генерации Q4, машина r1.

TZ: docs/TZ_E16S_SB10_ONPOLICY.md (включая правки TZ-ревью R1, commit 2bf98fd4).

Вопрос (один): SB9-нуль вызван off-policy fit (оценщик дозы подогнан на
статических document-text строках и неверен для генерационных состояний)
ИЛИ mean-dose repair не работает в генерации? Тест: вычесть ГЕНЕРАЦИОННОЕ
среднее дозы c_onpolicy = mean(h_Q_gen - h_F_on_Q4_tokens) (policy-matched,
вместо document-text дозы SB9) в живой greedy-генерации Q4 vs raw Q4 (M0-RQ).

Варианты: FP-greedy (референс), M0-RQ (raw Q4, без ремонта), M_OP-RQ
(on-policy mean-dose, RQ-readout — главный), M0-RF / M_OP-RF (RF-readout
E_F — вторичные, в правило не входят).

Гейты (TZ §4, ответы зафиксированы ДО данных):
  G0 fake_quant known-answer (копия gen1 G4).
  G1 bias known-answer (универсальная линия, capture=1.0 точно).
  G3 M0-hooked (c_onpolicy=0 / identity) == M0 raw — побайтово по токенам.
  G4 FP-greedy x2 == побайтово (детерминизм).
  G5 живость: медиана уникальных токенов/документ >= 5 (M_OP и M0).
  G6 (RF-вариант) lm_head == E_F (FP embed_tokens) побайтово.
  K1 Q4 teacher-forced == free generation: argmax(logits Q4 teacher-forced
     на [prompt + m0_tokens]) в позиции k == m0_tokens[k] для всех позиций —
     сертифицирует, что teacher-forced состояния = генерационные состояния
     (TZ §2 item 2, правка Q1 R1-ревью: «с точностью, верифицируемой K1»).
  K2 контраст доз: c_onpolicy vs c_static (нормы + cos; CI не публикуются —
     эффективный N < 1024, TZ §8 правка Q3 R1-ревью).
  K3 FP-референс == fp_reference_tokens из SB9-артефакта (побайтово).

Правило решения (TZ §5, ДО данных): главный вариант M_OP-RQ.
  (a) share_identical_tokens(M_OP vs FP) > share_identical_tokens(M0-RQ vs FP)
  (b) nll_fp_on_M_OP < nll_fp_on_M0RQ
  ANSWER_YES_SB10 = (a) И (b). Иначе ANSWER_NO_SB10.
  Пре-объявленная дискриминация: SB9-RQ NO + SB10-RQ YES => off-policy
  подтверждён; SB9-RQ NO + SB10-RQ NO => ветвь mean-dose dose-ремонта
  закрыта в генерации (on-policy diag/rankK/dense не тестировались).

Артефакт: results/E16s/sb10_onpolicy_gen_r1.json (dump_json_atomic(obj, path)).
Маркер: SB10_DONE.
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
OUT = ROOT / "results/E16s/sb10_onpolicy_gen_r1.json"
TRACK_NAME = "exp16s_sb10_onpolicy_r1b"  # r1b: G1-test paren-fix (p.9), семантика r1
REVISION = "r1"
SEED = 20261216

BITS, GROUP = 4, 128
PREFIX_LEN = 32
MAX_NEW = 32          # H = 32 токена на каждый вариант
N_PROMPTS = 32        # disc-окно генератора gen1/bundle-линии

# PEAK_GB = 11.0 по ИЗМЕРЕННОМУ peak_rss = 11.003G SB9-прогона с тем же
# residency-профилем (двойная загрузка FP+Q4; правка Q3 R1-ревью: формула
# 3.2+3.2+1.0+0.004+0.7 = 8.104G + slack не дотягивает до 11G).
PEAK_GB = 11.0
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


class DoseHook:
    """forward_pre_hook на lm_head: h' = h - c (on-policy mean-dose).

    c = None => тождество (M0-hooked / G3). c — вектор (D,) float32.
    """

    def __init__(self):
        self.c = None

    def set_none(self):
        self.c = None

    def set_c(self, c):
        self.c = c.float()

    def apply(self, h):
        if self.c is None:
            return h
        return h - self.c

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

    # ============================ G1: bias known-answer ============================
    # bias estimator: u = const c => c_hat = c точно (универсальная линия).
    # capture = 1 - ||u - u_hat||^2 / ||u||^2; у bias u_hat = c_hat = mean(u),
    # для константного u => u_hat == u => capture = 1.0 точно.
    c_const = torch.full((8,), 2.5, dtype=torch.float64)
    u_syn = c_const.expand(100, 8)                 # (100,8) все = 2.5
    c_hat = u_syn.mean(0)                          # (8,) = [2.5]*8 (bias fit)
    u_hat = c_hat.expand(100, 8)                   # (100,8) предсказание
    resid_sq = float(((u_syn - u_hat) ** 2).sum())  # сумма квадратов ошибок = 0
    total_sq = float((u_syn ** 2).sum())            # полная энергия
    g1_cap = 1.0 - resid_sq / total_sq
    assert abs(g1_cap - 1.0) < 1e-12, f"G1 bias known-answer: capture={g1_cap}"
    _log(f"G1 bias known-answer ok (capture={g1_cap:.6f})")

    # ============================ промпты ============================
    tk = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts = load_prefixes(0, N_PROMPTS, tk)
    ids_batch = torch.tensor(prompts, dtype=torch.long)  # (32, 32)
    assert ids_batch.shape == (N_PROMPTS, PREFIX_LEN)
    _log(f"промпты: {ids_batch.shape}")

    # ============================ Q4-модель (конвенция B) ============================
    _log("загрузка Q4-модели (fp32) + квантование (конвенция B)...")
    q_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32)
    q_model.eval()
    targets = quant_targets(q_model)
    with torch.no_grad():
        for name, p in targets:
            p.data.copy_(fake_quant(p.data, BITS))
    _log(f"Q4 квантована: {len(targets)} тензоров, rss={rss_gb():.2f}G")

    # ============================ M0-RQ raw (без hook) ============================
    _log("M0-RQ raw (Q4 greedy, без ремонта)...")
    m0_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    m0_tokens = m0_tok.tolist()
    del m0_tok
    tio_stage("m0_rq_done")

    # ============================ K1: Q4 teacher-forced == free generation ============================
    # Полный forward Q4 на [prompt + m0_tokens]; logits в позициях
    # PREFIX_LEN-1 .. PREFIX_LEN-1+31 предсказывают m0_tokens[0..31].
    #Greedy => argmax обязан совпасть с m0_tokens (сертификат состояний).
    seqs = [p + g for p, g in zip(prompts, m0_tokens)]  # (32, 64)
    ids_full = torch.tensor(seqs, dtype=torch.long)
    captured = {}
    cap_handles = []

    def _cap_q(module, inputs):
        captured["q_h"] = inputs[0].detach()
    cap_handles.append(q_model.lm_head.register_forward_pre_hook(_cap_q))
    with torch.no_grad():
        o_q = q_model(input_ids=ids_full, use_cache=False)
    for h in cap_handles:
        h.remove()
    q_logits = o_q.logits[:, PREFIX_LEN - 1:PREFIX_LEN - 1 + MAX_NEW, :]  # (32,32,V)
    q_h = captured["q_h"]  # (32, 64, D) — вход lm_head
    k1_argmax = q_logits.argmax(dim=-1)  # (32,32)
    k1_expected = torch.tensor(m0_tokens, dtype=torch.long)
    k1_mismatch = int((k1_argmax != k1_expected).sum())
    _log(f"K1 Q4 teacher-forced == free-gen: mismatch = {k1_mismatch}/{int(k1_expected.numel())}")
    if k1_mismatch > 0:
        _log("K1 ПРОВАЛЕН: состояния teacher-forced НЕ = генерационные — "
             "on-policy dose определён неверно: STOP")
        raise SystemExit(f"STOP K1: {k1_mismatch} mismatch")
    else:
        _log("K1 ok: 0 mismatch — teacher-forced состояния = генерационные (сертификат)")
    # Состояния, ПОРОЖДАЮЩИЕ m0_tokens[j] = h[31+j] (logits позиции t предсказывает
    # токен t+1; сгенерированные токены = индексы 32..63 => позиции 31..62).
    q_states = q_h[:, PREFIX_LEN - 1:PREFIX_LEN - 1 + MAX_NEW, :]  # (32,32,D)
    del q_logits, o_q, q_h, captured
    tio_stage("k1_certified")

    # ============================ FP-модель + FP teacher-forced ============================
    _log("загрузка FP-модели (fp32)...")
    fp_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32)
    fp_model.eval()
    _log(f"FP модель готова: rss={rss_gb():.2f}G")

    cap_handles = []

    def _cap_f(module, inputs):
        captured_f["f_h"] = inputs[0].detach()
    captured_f = {}
    cap_handles.append(fp_model.lm_head.register_forward_pre_hook(_cap_f))
    with torch.no_grad():
        o_f = fp_model(input_ids=ids_full, use_cache=False)
    for h in cap_handles:
        h.remove()
    f_h = captured_f["f_h"]
    # Те же позиции, что и Q4-состояния (правка off-by-one): h[31..62].
    f_states = f_h[:, PREFIX_LEN - 1:PREFIX_LEN - 1 + MAX_NEW, :]  # (32,32,D)
    del f_h, captured_f, o_f
    _log(f"FP teacher-forced состояния готовы: {tuple(f_states.shape)}")

    # ============================ c_onpolicy (policy-matched dose) ============================
    # c_onpolicy = mean over 1024 позиций (h_Q_state - h_F_state) — вектор (D,)
    dose = (q_states.double() - f_states.double())  # (32,32,D)
    c_onpolicy = dose.mean(dim=(0, 1)).float()  # (D,)
    _log(f"c_onpolicy готов: ‖c_onpolicy‖={float(c_onpolicy.norm()):.4f}")
    del dose
    tio_stage("c_onpolicy_done")

    # ============================ K2: контраст c_onpolicy vs c_static ============================
    # c_static = document-text dose (SB9 bias fit): mean(h_Q - h_F) по fit-строкам
    # (JUDGE-1 split, fit doc i%4<2). Пересчитываем disk-only из стора.
    _log("K2: пересчёт c_static из стора sb2_store_b4.pt (disk-only)...")
    st = torch.load(STORE, map_location="cpu", weights_only=False)
    hf_s, hq_s = st["h_F"].float(), st["h_Q"].float()
    Td = [int(v) for v in st["T_d"]]
    del st
    st_man = json.load(open(STORE_MANIFEST))
    ROWMIN = int(st_man["rowmin"])
    texts = json.loads(Path(PIN).read_text())["texts"]
    nd = min(len(Td), len(texts))
    full_ids = [tk(texts[i], add_special_tokens=False)["input_ids"] for i in range(nd)]
    rows, doc_id = [], []
    o = 0
    for i, t in enumerate(Td[:nd]):
        a, b = o, o + max(0, t - ROWMIN)
        for p in range(a, b):
            tok = (p - a) + ROWMIN
            if tok + 1 < len(full_ids[i]):
                rows.append(p)
                doc_id.append(i)
        o = b
    rows_t = torch.tensor(rows, dtype=torch.long)
    doc_id_t = torch.tensor(doc_id, dtype=torch.long)
    fit_d = [i for i in range(nd) if i % 4 < 2]
    sel_fit = torch.isin(doc_id_t, torch.tensor(fit_d))
    c_static = (hq_s[rows_t][sel_fit].double() - hf_s[rows_t][sel_fit].double()).mean(0).float()
    del hf_s, hq_s, full_ids
    _log(f"c_static готов: ‖c_static‖={float(c_static.norm()):.4f} (pub 19.603)")

    norm_op = float(c_onpolicy.norm())
    norm_st = float(c_static.norm())
    cos_op_st = float(torch.dot(c_onpolicy.double(), c_static.double()) /
                      (norm_op * norm_st + 1e-30))
    _log(f"K2 контраст доз: ‖c_onpolicy‖={norm_op:.4f}, ‖c_static‖={norm_st:.4f}, "
         f"cos(c_onpolicy, c_static)={cos_op_st:.6f}")
    _log("K2: CI на cos НЕ публикуются (эффективный N < 1024, TZ §8 правка Q3 R1-ревью)")
    tio_stage("k2_contrast_done")

    # ============================ M_OP-RQ: on-policy mean-dose repair ============================
    hook = DoseHook()
    hook.set_none()
    hook_handle = q_model.lm_head.register_forward_pre_hook(hook)

    # G3: M0-hooked (c=None / identity) == M0 raw побайтово
    _log("M0-hooked (identity) — G3 тождество...")
    hook.set_none()
    m0h_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    g3_diff = int((m0h_tok != torch.tensor(m0_tokens, dtype=torch.long)).sum())
    assert g3_diff == 0, f"G3: hook-pipeline изменил токены: {g3_diff}/{int(m0h_tok.numel())}"
    _log(f"G3 M0-тождество ok: 0 различий на {int(m0h_tok.numel())} токенов")
    del m0h_tok

    # M_OP: вычитаем c_onpolicy на каждом шагу
    _log("M_OP-RQ (on-policy mean-dose, RQ-readout) greedy...")
    hook.set_c(c_onpolicy)
    mop_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    mop_tokens = mop_tok.tolist()
    # designed-scenario guard (п.2): hook обязан сработать
    hook_diff = int((mop_tok != torch.tensor(m0_tokens, dtype=torch.long)).sum())
    assert hook_diff > 0, "FATAL: M_OP == M0 побайтово — DoseHook не сработал"
    _log(f"hook-firing guard: M_OP vs M0 различий токенов = {hook_diff} > 0")
    del mop_tok
    hook.set_none()
    tio_stage("mop_rq_done")

    # ============================ G4 + K3: FP-референс ============================
    _log("FP-greedy pass 1...")
    fp_tok1 = gen_greedy(fp_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    _log("FP-greedy pass 2 (G4 детерминизм)...")
    fp_tok2 = gen_greedy(fp_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    g4_diff = int((fp_tok1 != fp_tok2).sum())
    assert g4_diff == 0, f"G4: FP-генерация недетерминирована: {g4_diff} токенов"
    _log(f"G4 FP-детерминизм ok: 0 различий на {int(fp_tok1.numel())} токенов")

    # K3: FP == SB9 fp_reference_tokens (cross-experiment identity)
    sb9 = json.load(open(SB9_ART))
    sb9_fp_tokens = sb9["fp_reference_tokens"]
    k3_diff = int((fp_tok1 != torch.tensor(sb9_fp_tokens, dtype=torch.long)).sum())
    assert k3_diff == 0, \
        f"K3: FP-референс != SB9 fp_reference_tokens: {k3_diff}/{int(fp_tok1.numel())} " \
        f"различий — промпты/модель/токенизатор изменились: STOP"
    _log(f"K3 FP-референс == SB9 fp_reference_tokens: 0 различий на {int(fp_tok1.numel())}")
    fp_tokens = fp_tok1.tolist()
    del fp_tok1, fp_tok2
    tio_stage("fp_reference_done")

    # ============================ G5 живость ============================
    def uniq_median(toks):
        return float(np.median([len(set(t)) for t in toks]))

    g5 = {
        "FP": uniq_median(fp_tokens),
        "M0-RQ": uniq_median(m0_tokens),
        "M_OP-RQ": uniq_median(mop_tokens),
    }
    g5_ok = all(v >= 5 for v in g5.values())
    _log(f"G5 живость (медиана уникальных токенов/документ): "
         + ", ".join(f"{k}={v:.0f}" for k, v in g5.items()))
    if not g5_ok:
        _log("G5 ПРОВАЛЕН: генерация схлопнулась — артефакт публикуется, вывод не делается")

    # ============================ метрики vs FP (основной readout RQ) ============================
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
        return {"share_identical_tokens": round(share, 6),
                "first_div_step_mean": round(float(np.mean(first_div)), 4),
                "per_doc_share": [float(eq[i].float().mean()) for i in range(N_PROMPTS)]}

    metrics_rq = {
        "M0-RQ": vs_fp(m0_tokens),
        "M_OP-RQ": vs_fp(mop_tokens),
    }
    _log("метрики RQ vs FP: " + ", ".join(
        f"{k}={metrics_rq[k]['share_identical_tokens']:.4f}" for k in metrics_rq))

    # ============================ cross-NLL (RQ-фаза) ============================
    _log("cross-NLL: nll_fp_on_V (FP forward) + nll_V_on_V (Q4 forward)...")
    # nll_fp_on: FP forward на тексте V (без ремонта на FP-стороне)
    nll_fp_on_m0 = gen_nll_on_text(fp_model, prompts, m0_tokens)
    nll_fp_on_mop = gen_nll_on_text(fp_model, prompts, mop_tokens)
    # nll_V_on_V: Q4 forward на собственном тексте V (реактивировать hook для M_OP)
    nll_m0_on_m0 = gen_nll_on_text(q_model, prompts, m0_tokens)  # hook=None (identity)
    hook.set_c(c_onpolicy)
    nll_mop_on_mop = gen_nll_on_text(q_model, prompts, mop_tokens)  # hook активен
    hook.set_none()
    nll_fp_self = gen_nll_on_text(fp_model, prompts, fp_tokens)
    _log(f"  M0-RQ: nll_self={nll_m0_on_m0:.4f}, nll_fp_on={nll_fp_on_m0:.4f}")
    _log(f"  M_OP-RQ: nll_self={nll_mop_on_mop:.4f}, nll_fp_on={nll_fp_on_mop:.4f}")
    _log(f"  FP: nll_self={nll_fp_self:.4f}")
    tio_stage("nll_rq_done")

    # ============================ ось C: split-half even/odd ============================
    axis_c = {}
    for vname, toks in (("M0-RQ", m0_tokens), ("M_OP-RQ", mop_tokens)):
        t = torch.tensor(toks, dtype=torch.long)
        eq = (t == fp_t)
        axis_c[vname] = {
            "even_share": round(float(eq[0::2].float().mean()), 6),
            "odd_share": round(float(eq[1::2].float().mean()), 6),
        }
    _log(f"ось C (even/odd share vs FP): " +
         ", ".join(f"{k}={v['even_share']:.4f}/{v['odd_share']:.4f}"
                   for k, v in axis_c.items()))

    # ============================ RF-readout (вторичный, в правило не входит) ============================
    # Сборка Q4-RF: lm_head = E_F (= FP embed_tokens, G7b-провенанс проверен в SB9-RF).
    # G6: lm_head(Q4-RF) == E_F побайтово.
    _log("RF-фаза: сборка Q4-RF (lm_head = E_F = FP embed_tokens)...")
    E_F = fp_model.model.embed_tokens.weight.data  # (248320, 1024) fp32
    import torch.nn as nn
    new_head = nn.Linear(1024, 248320, bias=False)
    with torch.no_grad():
        new_head.weight.data.copy_(E_F)
    # снимаем DoseHook перед заменой (он привязан к старому lm_head)
    hook_handle.remove()
    q_model.lm_head = new_head
    g6_max = float((q_model.lm_head.weight.data.float() - E_F.float()).abs().max())
    assert g6_max == 0.0, f"G6: lm_head(Q4-RF) != E_F: max|Δ|={g6_max}"
    _log(f"G6 RF-сборка ok: lm_head==E_F max|Δ|={g6_max}")

    # M0-RF raw
    _log("M0-RF raw (Q4 + E_F-readout, без ремонта)...")
    m0r_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    m0r_tokens = m0r_tok.tolist()
    del m0r_tok

    # M_OP-RF
    hook_rf = DoseHook()
    rf_hook_handle = q_model.lm_head.register_forward_pre_hook(hook_rf)
    hook_rf.set_c(c_onpolicy)
    _log("M_OP-RF (on-policy mean-dose, RF-readout) greedy...")
    mopr_tok = gen_greedy(q_model, ids_batch)[:, PREFIX_LEN:PREFIX_LEN + MAX_NEW]
    mopr_tokens = mopr_tok.tolist()
    del mopr_tok
    hook_rf.set_none()
    rf_hook_handle.remove()
    tio_stage("rf_done")

    metrics_rf = {
        "M0-RF": vs_fp(m0r_tokens),
        "M_OP-RF": vs_fp(mopr_tokens),
    }
    _log("метрики RF vs FP (вторичные): " + ", ".join(
        f"{k}={metrics_rf[k]['share_identical_tokens']:.4f}" for k in metrics_rf))

    # cross-NLL RF (nll_fp_on: FP forward на тексте; nll_V_on_V: Q4-RF forward)
    nll_fp_on_m0r = gen_nll_on_text(fp_model, prompts, m0r_tokens)
    nll_fp_on_mopr = gen_nll_on_text(fp_model, prompts, mopr_tokens)
    nll_m0r_on_m0r = gen_nll_on_text(q_model, prompts, m0r_tokens)  # Q4-RF, hook=None
    hook_rf2 = DoseHook()
    rf_hook2 = q_model.lm_head.register_forward_pre_hook(hook_rf2)
    hook_rf2.set_c(c_onpolicy)
    nll_mopr_on_mopr = gen_nll_on_text(q_model, prompts, mopr_tokens)
    hook_rf2.set_none()
    rf_hook2.remove()
    _log(f"  M0-RF: nll_self={nll_m0r_on_m0r:.4f}, nll_fp_on={nll_fp_on_m0r:.4f}")
    _log(f"  M_OP-RF: nll_self={nll_mopr_on_mopr:.4f}, nll_fp_on={nll_fp_on_mopr:.4f}")
    tio_stage("nll_rf_done")

    # ============================ правило решения (TZ §5) ============================
    share_MOP = metrics_rq["M_OP-RQ"]["share_identical_tokens"]
    share_M0 = metrics_rq["M0-RQ"]["share_identical_tokens"]
    nll_fp_MOP = nll_fp_on_mop
    nll_fp_M0 = nll_fp_on_m0
    crit_a = share_MOP > share_M0
    crit_b = nll_fp_MOP < nll_fp_M0
    if crit_a and crit_b:
        answer = "ANSWER_YES_SB10"
    else:
        answer = "ANSWER_NO_SB10"
    _log(f"ПРАВИЛО: (a) {share_MOP:.4f} > {share_M0:.4f} = {crit_a}; "
         f"(b) {nll_fp_MOP:.4f} < {nll_fp_M0:.4f} = {crit_b} => {answer}")

    # механическая интерпретация (пре-объявленная, TZ §5)
    sb9_rq_no = True  # SB9-RQ = ANSWER_NO_SB9 (a)F/(b)T — зафиксирован в артефакте
    if answer == "ANSWER_YES_SB10" and sb9_rq_no:
        mech = "SB9-RQ NO + SB10-RQ YES => off-policy подтверждён: генерационное " \
               "среднее дозы работает там, где document-text доза не переносится"
    elif answer == "ANSWER_NO_SB10" and sb9_rq_no:
        mech = "SB9-RQ NO + SB10-RQ NO => ветвь mean-dose (bias) dose-ремонта " \
               "закрыта в генерации (static + on-policy фит); on-policy " \
               "diag/rankK/dense не тестировались (TZ §5 правка Q2 R1-ревью)"
    else:
        mech = "исход не покрывается пре-объявленной таблицей (SB9-RQ != NO?)"

    # ============================ артефакт ============================
    decision = {
        "rule": "ANSWER_YES_SB10 iff (a) share_identical(M_OP vs FP) > "
                "share_identical(M0-RQ vs FP) И (b) nll_fp_on_M_OP < "
                "nll_fp_on_M0RQ (TZ §5, зафиксировано ДО данных)",
        "a_share_identical": {"M_OP-RQ": share_MOP, "M0-RQ": share_M0,
                              "MOP_gt_M0": bool(crit_a)},
        "b_nll_fp_on": {"M_OP-RQ": round(nll_fp_MOP, 6), "M0-RQ": round(nll_fp_M0, 6),
                        "MOP_lt_M0": bool(crit_b)},
        "answer": answer,
        "mechanism_note": mech,
        "sb9_rq_outcome": "ANSWER_NO_SB9 (a)F/(b)T — зафиксирован в "
                          "results/E16s/sb9_trajrepair_gen_r1.json",
        "secondary_rf_table": {
            "M0-RF": metrics_rf["M0-RF"],
            "M_OP-RF": metrics_rf["M_OP-RF"],
            "nll_fp_on_M0-RF": round(nll_fp_on_m0r, 6),
            "nll_fp_on_M_OP-RF": round(nll_fp_on_mopr, 6),
            "note": "RF-readout вторичный, в правило не входит",
        },
        "selection_note": "M_OP = on-policy mean-dose (bias, 1024 params), "
                          "минимальный дискриминирующий оценщик (TZ §8: dense/"
                          "rankK on-policy недоопределены при 1024 состояниях)",
    }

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
            "tz": "docs/TZ_E16S_SB10_ONPOLICY.md",
            "machine_note": "Q4 = конвенция B линии (все Linear numel>1 + "
                            "embed_tokens tied, b=4 group=128, E_Q = "
                            "fake_quant(E_F)); RQ-readout основной (deployable), "
                            "RF-readout (E_F) вторичный (диагностика)",
            "dose_fit_note": "c_onpolicy = mean(h_Q_gen - h_F_on_Q4_tokens) по "
                             "1024 позициям (32 док x 32 ток.) — policy-matched, "
                             "in-sample на discovery-32 промптах (AGENTS п.15: "
                             "мощность/механизм на носителе, НЕ holdout)",
            "sb9_artifact_reference": str(SB9_ART),
            "debts": [
                "on-policy фит in-sample на discovery-32 промптах — НЕ holdout "
                "(AGENTS п.15)",
                "эффективный N дозы < 1024 (внутри-траекторная автокорреляция, "
                "~32-64 документных единиц); CI на cos(c_onpolicy, c_static) "
                "НЕ публикуются (TZ §8 правка Q3 R1-ревью)",
                "ось A x C ортогональность не замерена — статус <= CONCORDANT_PARTIAL",
                "mean-dose только — on-policy diag/rankK/dense не тестировались "
                "(недоопределённость, отдельный вопрос)",
            ],
        },
        "gates": {
            "G0_fake_quant_known": {"max_dev": g0_dev, "zeros_max": g0_zero},
            "G1_bias_known_answer": {"bias_capture": g1_cap},
            "G3_M0_identity": {"n_token_diff": g3_diff,
                               "note": "M0-hooked (c=None/identity) == M0 raw, побайтово"},
            "G4_fp_determinism": {"n_token_diff": g4_diff},
            "G5_liveness_median_unique_tokens_per_doc": {**g5, "threshold": 5,
                                                         "pass": bool(g5_ok)},
            "G6_rf_assembly": {"lm_head_vs_EF_max_abs_diff": g6_max},
            "K1_teacher_forced_equals_free_gen": {
                "n_argmax_mismatch": k1_mismatch,
                "note": "argmax(logits Q4 teacher-forced) == m0_tokens на всех "
                        "позициях — сертификат что teacher-forced состояния = "
                        "генерационные (TZ §2 item 2, правка Q1 R1-ревью)"},
            "K3_fp_reference_vs_SB9": {
                "n_token_diff": k3_diff,
                "note": "FP-greedy == fp_reference_tokens из SB9-артефакта, побайтово"},
        },
        "dose_contrast_K2": {
            "norm_c_onpolicy": round(norm_op, 4),
            "norm_c_static": round(norm_st, 4),
            "norm_c_static_published": 19.603,
            "cos_c_onpolicy_c_static": round(cos_op_st, 6),
            "note": "CI на cos НЕ публикуются (эффективный N < 1024); K2 = факт",
            "c_onpolicy_policy": "mean(h_Q_gen - h_F_on_Q4_tokens), 1024 позиций",
            "c_static_policy": "mean(h_Q - h_F) по fit-строкам sb2-стора "
                               "(JUDGE-1 fit doc i%4<2) — document-text доза SB9",
        },
        "variants": {
            "M0-RQ": {"estimator": "none", "readout": "RQ", "tokens": m0_tokens},
            "M_OP-RQ": {"estimator": "on-policy mean-dose (bias)", "readout": "RQ",
                       "tokens": mop_tokens},
            "M0-RF": {"estimator": "none", "readout": "RF (E_F)", "tokens": m0r_tokens},
            "M_OP-RF": {"estimator": "on-policy mean-dose (bias)", "readout": "RF (E_F)",
                       "tokens": mopr_tokens},
        },
        "fp_reference_tokens": fp_tokens,
        "metrics_vs_fp": {
            "RQ_primary": metrics_rq,
            "RF_secondary": metrics_rf,
        },
        "nll_table": {
            "M0-RQ": {"nll_self": round(nll_m0_on_m0, 6), "nll_fp_on": round(nll_fp_on_m0, 6)},
            "M_OP-RQ": {"nll_self": round(nll_mop_on_mop, 6), "nll_fp_on": round(nll_fp_on_mop, 6)},
            "M0-RF": {"nll_self": round(nll_m0r_on_m0r, 6), "nll_fp_on": round(nll_fp_on_m0r, 6)},
            "M_OP-RF": {"nll_self": round(nll_mopr_on_mopr, 6), "nll_fp_on": round(nll_fp_on_mopr, 6)},
            "FP": {"nll_self": round(nll_fp_self, 6), "nll_fp_on": None,
                   "note": "nll_self = nll_fp_on_FP"},
        },
        "axis_c_split_half": axis_c,
        "decision": decision,
        "axes_note": "Ось A = token-идентичность vs cross-NLL (2 readout); "
                     "ось B = фит-режим (static vs on-policy) — смена объекта "
                     "фита, НЕ репликация; ось C = even/odd split-half; ось D = "
                     "readout-режим RQ vs RF (смена объекта readout). Статус <= "
                     "CONCORDANT_PARTIAL.",
    }
    artifact_io.dump_json_atomic(artifact, OUT)
    _log(f"артефакт: {OUT}")
    _log(f"SB10 wall={round(time.time() - _t0, 1)}s rss={rss_gb():.2f}G answer={answer}")
    tio_finish("ok")
    print("SB10_DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BaseException as e:
        _log(f"CRASH: {type(e).__name__}: {e}")
        tio_finish(f"crash:{type(e).__name__}")
        raise
