#!/usr/bin/env python3
"""GEN-1 (E16s SB8, metric-candidates trial, план п.5): РЕАЛЬНАЯ генерация FP vs Q.

Teacher-forced сторы не отвечают на вопрос «расходятся ли модели в свободной
генерации» (warping/desync в реальности, не в teacher forcing). GEN-1:
одинаковые промпты → автографическая генерация (greedy) двух моделей:
  FP = Qwen3.5-0.8B fp32; Q = та же модель с 4-bit group-wise fake_quant
  (group=128, те же quant_targets что sb2/ladder — trunk И head, конвенция B).

Метрики (docs/E16_metric_candidates.md: T_div-style, divergence, forks):
  * per-doc: first_div_step (первая позиция генерации, где токены разошлись),
    n_diff_steps (сколько из 64 позиций токены различны)
  * cross-NLL 2x2: NLL[модель][текст] для {FP,Q} x {текст FP, текст Q}
    (teacher-forced forward по полной сгенерированной последовательности)
  * PPL_own = диагональ cross-NLL (модель на собственном тексте)
  * forks: доля позиций генерации с margin P1-P2 < eps (развилки в живом тексте)
  * samples: 5 пар разшедшихся текстов (для чтения глазами)

ГЕЙТЫ:
  G1 детерминизм: generate(2 дока, 16 токенов) дважды => побайтово одинаково.
  G2 prefix-согласованность: argmax логитов plain-forward на последнем префикс-
     токене == первый сгенерированный токен (greedy).
  G3 описательный: PPL(Q | prefix) > PPL(FP | prefix) (teacher-forced, первые 32 токена).
  G4 known-answer fake_quant (копия ladder G4).

Артефакт: results/E16s/gen1_r1.json. Маркер GEN1_DONE.
Смета (rule 19): модель fp32 ~3.2G + batch-активации ~0.5G => PEAK_GB=6,
гейт avail >= PEAK_GB + 4. Веса переключаются in-place (FP-прогон ПЕРВЫМ,
затем квантуем) — копии не нужны.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, "/home/survivor/work/prism")

MODEL_PATH = "/data/Qwen/Qwen3.5-0.8B"
PIN = "/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
OUT_FULL = Path("/home/survivor/work/prism/results/E16s/gen1_r1.json")
OUT_SMOKE = Path("/tmp/gen1_SMOKE.json")

GROUP = 128
BITS = 4
N_DOCS_DEFAULT = 128
PREFIX_LEN = 32
MAX_NEW = 64
EPS_FORK = [0.1, 0.25, 0.5]
PEAK_GB = 12.0
MIN_AVAIL_GB = PEAK_GB + 4
LOGIT_CHUNK_DOCS = 16   # (16, 96, 248320) fp32 = 1.5G транзиент вместо 12.2G на всех 128 доках

_t0 = time.time()


def _log(s: str):
    print(f"[{time.time() - _t0:7.1f}s] {s}", flush=True)


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1e6
    return -1.0


def avail_gb() -> float:
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- fake_quant (копия e16s_sb2_extract.py / ladder.py) ----------------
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
            t = round(time.time() - _t0, 1)
            TIO.log({"stage": name, "stage_s": t}, step=t)
        except Exception as E:
            _log(f"trackio.log: {E}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=N_DOCS_DEFAULT)
    A = ap.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(0)

    av = avail_gb()
    _log(f"MEM avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est={PEAK_GB}G")
    assert av >= MIN_AVAIL_GB, f"avail {av:.1f}G < {MIN_AVAIL_GB}G — FATAL"
    trackio_init("gen1_smoke" if A.docs < 50 else "gen1_r1", {
        "device": "cpu", "model": MODEL_PATH, "revision": "r1", "seed": 0,
        "n_docs": A.docs, "prefix_len": PREFIX_LEN, "max_new_tokens": MAX_NEW,
        "bits": BITS, "group": GROUP,
        "started_at": datetime.now(timezone.utc).isoformat()})

    # G4 known-answer (до модели)
    w_known = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
    g4_dev = float((fake_quant(w_known, BITS, group=2) - w_known).abs().max())
    assert g4_dev == 0.0, f"G4: fake_quant known-answer max|d|={g4_dev}"
    g4_zero = float(fake_quant(torch.zeros(4, 8), BITS, group=4).abs().max())
    assert g4_zero == 0.0, f"G4 zeros: {g4_zero}"
    _log(f"G4 fake_quant known-answer ok")

    from transformers import AutoTokenizer, AutoModelForCausalLM
    _log(f"loading {MODEL_PATH}...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    _log(f"model loaded rss={rss_gb():.2f}G")
    tio_stage("model_loaded")

    texts = json.load(open(PIN))["texts"]
    n_docs = min(A.docs, len(texts))
    # префиксы: первые PREFIX_LEN токенов (без special)
    pre_ids = []
    for t in texts[:n_docs]:
        ids = tok(t, add_special_tokens=False)["input_ids"][:PREFIX_LEN]
        pre_ids.append(ids)
    L_max = max(len(x) for x in pre_ids)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    batch = torch.full((n_docs, L_max), pad_id, dtype=torch.long)
    attn = torch.zeros(n_docs, L_max, dtype=torch.long)
    for i, ids in enumerate(pre_ids):
        batch[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, :len(ids)] = 1
    _log(f"префиксов {n_docs}, L_max={L_max}, pad_id={pad_id}")

    gen_kwargs = dict(max_new_tokens=MAX_NEW, do_sample=False,
                      attention_mask=attn, pad_token_id=pad_id)

    # ---------------- FP generate (модель в FP-состоянии) ----------------
    _log("FP generate...")
    with torch.no_grad():
        out_fp = model.generate(input_ids=batch, **gen_kwargs)
    # out_fp: (n_docs, L_max + MAX_NEW); последние MAX_NEW = сгенерировано
    fp_new = out_fp[:, L_max:L_max + MAX_NEW]
    _log(f"FP generate done rss={rss_gb():.2f}G")
    tio_stage("fp_generated")

    # G2 prefix-согласованность: plain forward по префиксу, argmax последнего
    # реального токена каждого документа == первый сгенерированный токен
    with torch.no_grad():
        o = model(input_ids=batch, attention_mask=attn, use_cache=False)
        lg = o.logits  # (n_docs, L_max, V)
    mismatch = 0
    for i in range(n_docs):
        L = len(pre_ids[i])
        first_gen = int(fp_new[i, 0])
        argmax_plain = int(lg[i, L - 1].argmax().item())
        if first_gen != argmax_plain:
            mismatch += 1
    g2 = {"n_mismatch": mismatch, "n_docs": n_docs,
          "note": "argmax logits(последний префикс-токен) == первый сгенерированный (greedy)"}
    assert mismatch == 0, f"G2: {mismatch}/{n_docs} префиксов не согласованы с generate"
    _log(f"G2 prefix-согласованность: {mismatch}/{n_docs} mismatch (ожидаем 0)")
    del lg, o

    # ---------------- Q generate (in-place квантование) ----------------
    _log("квантуем модель in-place (bits=4, group=128)...")
    targets = quant_targets(model)
    with torch.no_grad():
        for name, p in targets:
            p.data.copy_(fake_quant(p.data, BITS))
    _log(f"Q модель готова: {len(targets)} тензоров, rss={rss_gb():.2f}G")
    with torch.no_grad():
        out_q = model.generate(input_ids=batch, **gen_kwargs)
    q_new = out_q[:, L_max:L_max + MAX_NEW]
    _log("Q generate done")
    tio_stage("q_generated")

    # G1 детерминизм (на первых 2 доках, 16 токенов; модель сейчас Q —
    # проверяем детерминизм greedy-генерации Q)
    with torch.no_grad():
        d1 = model.generate(input_ids=batch[:2], attention_mask=attn[:2],
                            max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
        d2 = model.generate(input_ids=batch[:2], attention_mask=attn[:2],
                            max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
    g1_max_diff = int((d1 != d2).sum())
    g1 = {"n_token_diff": g1_max_diff, "expected": 0}
    assert g1_max_diff == 0, f"G1: генерация недетерминирована: {g1_max_diff} токенов различаются"
    _log(f"G1 детерминизм: {g1_max_diff} различий (ожидаем 0)")

    # ---------------- cross-NLL 2x2 (teacher-forced по полному тексту) ----------------
    def seq_nll(out_seq: torch.Tensor) -> torch.Tensor:
        """NLL по позициям (без последней) на текущей модели. (n_docs, maxlen-1).
        Чанками по LOGIT_CHUNK_DOCS документов: полный logits (128,96,248320) fp32
        = 12.2G транзиент — не влезаем при чужих спайках (инцидент 15.12, RC=137 x2)."""
        n = out_seq.shape[0]
        nll = torch.empty(n, out_seq.shape[1] - 1)
        for i in range(0, n, LOGIT_CHUNK_DOCS):
            x = out_seq[i:i + LOGIT_CHUNK_DOCS]
            with torch.no_grad():
                o = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
                lg = o.logits[:, :-1, :]                    # (c, T-1, V)
                tgt = x[:, 1:]                              # (c, T-1)
            logp = torch.log_softmax(lg.float(), dim=-1)
            nll[i:i + LOGIT_CHUNK_DOCS] = -logp.gather(2, tgt.unsqueeze(2)).squeeze(2)
            del o, lg, logp
        return nll

    # NLL модели Q на своих и на FP-текстах (модель сейчас Q)
    nll_q_on_q = seq_nll(out_q)
    nll_q_on_fp = seq_nll(out_fp)
    # возвращаем модель в FP: пере-загрузка из чекпоинта (копии не держали)
    _log("пере-загружаем FP-веса для cross-NLL FP...")
    del model
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    _log(f"FP модель восстановлена rss={rss_gb():.2f}G")
    nll_fp_on_fp = seq_nll(out_fp)
    nll_fp_on_q = seq_nll(out_q)

    def real_mask(out_seq, pre_lens):
        m = torch.ones_like(out_seq, dtype=torch.bool)
        for i, L in enumerate(pre_lens):
            real = L + MAX_NEW  # все сгенерированные позиции считаем (они реальные)
            m[i, :real] = True
            m[i, real:] = False
        return m

    pre_lens = [len(x) for x in pre_ids]
    mask_fp = real_mask(out_fp, pre_lens)
    mask_q = real_mask(out_q, pre_lens)

    cross = {
        "nll_fp_on_fp": round(float((nll_fp_on_fp * mask_fp[:, :-1]).sum() / mask_fp[:, :-1].sum()), 6),
        "nll_q_on_q": round(float((nll_q_on_q * mask_q[:, :-1]).sum() / mask_q[:, :-1].sum()), 6),
        "nll_fp_on_q": round(float((nll_fp_on_q * mask_q[:, :-1]).sum() / mask_q[:, :-1].sum()), 6),
        "nll_q_on_fp": round(float((nll_q_on_fp * mask_fp[:, :-1]).sum() / mask_fp[:, :-1].sum()), 6),
    }
    cross_ppl = {k: round(math.exp(v), 4) for k, v in cross.items()}
    _log(f"cross-NLL: {cross}")
    _log(f"cross-PPL: {cross_ppl}")
    tio_stage("cross_nll_done")

    # ---------------- desync метрики ----------------
    # ГORIZONT: после первого EOS модели «продолжают» garbage (неопределённое
    # продолжение) — дивергенции там тривиальны и отравляют метрику. Считаем
    # и по всем MAX_NEW шагам (сыро), и по горизонту до первого EOS любой модели.
    eos_id = tok.eos_token_id
    per_doc = []
    for i in range(n_docs):
        a = [int(x) for x in fp_new[i].tolist()]
        b = [int(x) for x in q_new[i].tolist()]
        fp_eos = a.index(eos_id) if eos_id in a else None
        q_eos = b.index(eos_id) if eos_id in b else None
        horizon = min(MAX_NEW,
                      (fp_eos + 1) if fp_eos is not None else MAX_NEW,
                      (q_eos + 1) if q_eos is not None else MAX_NEW)
        first_div = None
        n_diff = 0
        for t in range(MAX_NEW):
            if a[t] != b[t]:
                n_diff += 1
                if first_div is None:
                    first_div = t
        first_div_h = None
        n_diff_h = 0
        for t in range(horizon):
            if a[t] != b[t]:
                n_diff_h += 1
                if first_div_h is None:
                    first_div_h = t
        per_doc.append({"doc": i, "first_div_step": first_div, "n_diff_steps": n_diff,
                        "horizon": horizon, "first_div_step_horizon": first_div_h,
                        "n_diff_steps_horizon": n_diff_h,
                        "fp_eos_step": fp_eos, "q_eos_step": q_eos})
    n_ever_div = sum(1 for d in per_doc if d["first_div_step"] is not None)
    n_ever_div_h = sum(1 for d in per_doc if d["first_div_step_horizon"] is not None)
    first_divs = [d["first_div_step"] for d in per_doc if d["first_div_step"] is not None]
    first_divs_h = [d["first_div_step_horizon"] for d in per_doc
                    if d["first_div_step_horizon"] is not None]
    summary = {
        "n_docs": n_docs,
        "share_docs_ever_diverge": round(n_ever_div / n_docs, 4),
        "mean_first_div_step": round(sum(first_divs) / len(first_divs), 2) if first_divs else None,
        "min_first_div_step": min(first_divs) if first_divs else None,
        "mean_n_diff_steps": round(sum(d["n_diff_steps"] for d in per_doc) / n_docs, 2),
        "share_docs_diverge_within_horizon": round(n_ever_div_h / n_docs, 4),
        "mean_first_div_step_horizon": round(sum(first_divs_h) / len(first_divs_h), 2) if first_divs_h else None,
        "mean_n_diff_steps_horizon": round(
            sum(d["n_diff_steps_horizon"] for d in per_doc) / n_docs, 2),
        "mean_horizon": round(sum(d["horizon"] for d in per_doc) / n_docs, 2),
        "note": "horizon = до первого EOS любой из двух моделей (после EOS — garbage, не считаем)",
    }
    _log(f"desync: {json.dumps(summary, ensure_ascii=False)}")

    # ---------------- G3 описательный: PPL(Q|prefix) vs PPL(FP|prefix) ----------------
    # позиции префикса в out_*: первые L_max; NLL(t) = -log p(token_{t+1}|<=t)
    def prefix_mean_nll(nll_tensor, pre_lens):
        tot, cnt = 0.0, 0
        for i, L in enumerate(pre_lens):
            for t in range(L - 1):
                tot += float(nll_tensor[i, t])
                cnt += 1
        return tot / cnt if cnt else None
    g3 = {
        "mean_nll_prefix_fp": round(prefix_mean_nll(nll_fp_on_fp, pre_lens), 6),
        "mean_nll_prefix_q": round(prefix_mean_nll(nll_q_on_fp, pre_lens), 6),
        "note": "описательный: PPL(Q|prefix) > PPL(FP|prefix) ожидается; если нет — находка"
    }
    _log(f"G3 prefix-NLL: FP={g3['mean_nll_prefix_fp']} Q={g3['mean_nll_prefix_q']}")

    # ---------------- forks по margin в живом тексте ----------------
    # модель сейчас FP (после reload); margin по out_fp (FP-траектория), чанками
    n_f = out_fp.shape[0]
    margin_f = torch.empty(n_f, out_fp.shape[1])
    for i in range(0, n_f, LOGIT_CHUNK_DOCS):
        x = out_fp[i:i + LOGIT_CHUNK_DOCS]
        with torch.no_grad():
            o = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
            lgf = o.logits.float()
        probs_f = torch.softmax(lgf, dim=-1)
        top2f = torch.topk(probs_f, k=2, dim=-1)
        margin_f[i:i + LOGIT_CHUNK_DOCS] = top2f.values[:, :, 0] - top2f.values[:, :, 1]
        del o, lgf, probs_f, top2f
    mask_fp = mask_fp.float()
    forks_fp = {}
    for eps in EPS_FORK:
        frac = float(((margin_f < eps) & mask_fp.bool()).sum() / mask_fp.sum())
        forks_fp[f"eps_{eps}"] = round(frac, 4)
    _log(f"forks FP-live: {forks_fp}")
    del margin_f

    # ---------------- samples (5 пар разшедшихся в горизонте) ----------------
    samples = []
    div_docs = [d for d in per_doc if d["first_div_step_horizon"] is not None][:5]
    for d in div_docs:
        i = d["doc"]
        samples.append({
            "doc": i,
            "first_div_step_horizon": d["first_div_step_horizon"],
            "prefix_text": tok.decode(pre_ids[i]),
            "fp_text": tok.decode([int(x) for x in fp_new[i].tolist()]),
            "q_text": tok.decode([int(x) for x in q_new[i].tolist()]),
        })

    res = {
        "run": "gen1_r1", "started_at": datetime.now(timezone.utc).isoformat(),
        "machine": "gen1", "revision": "r1",
        "question": "расходятся ли FP и 4-bit Q в СВОБОДНОЙ генерации (desync/T_div-класс метрик)",
        "model": MODEL_PATH, "pin": PIN, "pin_sha256": sha256_file(PIN),
        "n_docs": n_docs, "prefix_len": PREFIX_LEN, "max_new_tokens": MAX_NEW,
        "bits": BITS, "group": GROUP,
        "gates": {"G1_determinism": g1, "G2_prefix_consistency": g2,
                  "G3_prefix_nll": g3,
                  "G4_fake_quant_known": {"max_dev": g4_dev, "zeros_max": g4_zero}},
        "gates_failed": [],
        "cross_nll": cross, "cross_ppl": cross_ppl,
        "desync_summary": summary,
        "per_doc": per_doc,
        "forks_fp_live_margin": forks_fp,
        "samples": samples,
        "convention_note": ("Q здесь = end-to-end квантованная модель (trunk + head, конвенция B); "
                            "PPL_own(Q) сравнивать с ladder_q3q4 rung a000 конвенции B"),
        "script": __file__, "script_sha": sha256_file(__file__),
    }
    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["duration_s"] = round(time.time() - _t0, 1)
    res["status"] = "ok"
    res["peak_rss_gb"] = round(rss_gb(), 2)
    res["device"] = "cpu"

    out_path = OUT_SMOKE if n_docs < 50 else OUT_FULL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from tools.artifact_io import dump_json_atomic
    dump_json_atomic(res, str(out_path), indent=1)
    _log(f"артефакт {out_path}")
    if TIO is not None:
        try:
            TIO.log({"share_ever_diverge": summary["share_docs_ever_diverge"], "status": "ok"},
                    step=int(time.time() - _t0))
            TIO.finish()
        except Exception as E:
            _log(f"trackio finish: {E}")
    _log("GEN1_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
