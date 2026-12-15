#!/usr/bin/env python3
"""LADDER-Q3Q4 (E16s SB8, metric-candidates trial, план п.3).

S-кривая на перегибе Q3<->Q4 (оператор 14.12). Модель Qwen3.5-0.8B fp32,
«степень квантованности» = линейный blend декевантованных весов:
    w(alpha) = (1-alpha)*wQ4 + alpha*wQ3,  alpha in {0, .25, .5, .75, 1}
alpha=0 => Q4 group-wise 4-bit; alpha=1 => Q3 group-wise 3-bit (group=128,
fake_quant — побайтовая копия из e16s_sb2_extract.py). Плюс FP-якорь (без
квантования). 6 ступенек, ОДИН batched-forward на ступеньку.

Вопрос (docs/E16_metric_candidates.md): где «перегиб» — фазовый переход
между «модель бредит» и «модель пишет нормальный текст». Метрики на
ступеньке: PPL/gold-NLL, top-1, top-1 на развилках (FP P1-P2 < eps),
доля flipped rows к FP.

КОНВЕНЦИЯ СТРОК = копия JUDGE-1 (judge1.py L115-147), проверено
воспроизводит ровно 30703 строк:
  T_d[i] = min(64, len(tokenize(text_i))) (кап стора);
  row k документа i = входная позиция q = k + ROWMIN (ROWMIN=2);
  gold = full_ids[i][q+1]; строка исключена если q+1 >= len(full_ids[i]).
  (full_ids = ПОЛНАЯ токенизация, без капа — gold берётся за окном 64.)

ГЕЙТЫ (ответы известны заранее):
  G1 FP-якорь:  PPL(FP) == 38.2844 (tol 0.005), top-1 first-4000 == 0.3525 (tol 0.001)
     (JUDGE-1, тот же объект строк — 11e).
  G2 Q4-якорь:  PPL(alpha=0) == 50.0836 (tol 0.01), top-1 == 0.3191 (tol 0.005).
  G3 описательный: PPL(Q3) vs PPL(Q4); PPL(Q3)>PPL(Q4) ожидается, иначе — находка.
  G4 known-answer fake_quant: fake_quant([[7,-7]], bits=4, group=2) == [[7,-7]]
     точно (scale=7/7=1); fake_quant(zeros) == zeros.
  G5 конвенция: при 512 доках n_rows == 30703; T_d[:8] из стора.

Смета памяти (rule 19): модель fp32 ~3.2G + 3 копии весов (W_F, W_Q4, W_Q3,
~3.2G каждая) + h (512x64x1024x4 = 0.13G) + чанк logits (512x248320x4 = 0.5G)
=> PEAK_GB = 15. Гейт avail >= PEAK_GB + 4 ДО загрузки.

Артефакт: results/E16s/ladder_q3q4_r1.json (smoke --docs<100 -> /tmp/ladder_SMOKE.json).
Маркер LADDER_DONE.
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
STORE_B4 = "/data/e16s_sb2/sb2_store_b4.pt"
GROUP = 128
ROWMIN = 2
CAP = 64
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
EPS_FORK = [0.1, 0.25, 0.5]
OUT_FULL = Path("/home/survivor/work/prism/results/E16s/ladder_q3q4_r1.json")
OUT_SMOKE = Path("/tmp/ladder_SMOKE.json")
PEAK_GB = 15.0

_t0 = time.time()


def _log(s: str):
    print(f"[{time.time() - _t0:7.1f}s] {s}", flush=True)


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1e6
    return -1.0


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- trackio (отказ не убивает прогон; паттерн sb7/cand1) ----------------
TIO = None


def trackio_init(name: str, config: dict):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio: run {name}")
    except Exception as E:
        _log(f"trackio: недоступен ({E}) — прогон без тайм-меток")


def tr_stage(stage: str, wall: float = None):
    if TIO is None:
        return
    try:
        TIO.log({"stage": stage, "stage_s": wall if wall is not None else round(time.time() - _t0, 1)},
                step=int(time.time() - _t0))
    except Exception as E:
        _log(f"trackio.log: {E}")


# ---------------- fake_quant (побайтовая копия e16s_sb2_extract.py L165-189) ----------------
def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    assert w.dim() == 2, f"ожидался 2D вес, получено {tuple(w.shape)}"
    assert bits >= 2, "bits < 2: qmax = 0 => scale = inf => NaN"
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=512)
    A = ap.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(0)

    # --- memory gate (rule 19) ДО загрузки; MemAvailable в kB, /1e6 = GB ---
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    _log(f"MEM avail={avail:.1f}G peak_est={PEAK_GB}G")
    assert avail >= PEAK_GB + 4, f"avail {avail:.1f}G < {PEAK_GB + 4}G — FATAL, не грузим"

    trackio_init("ladder_q3q4_smoke" if A.docs < 100 else "ladder_q3q4_r1", {
        "device": "cpu", "model": MODEL_PATH, "revision": "r1", "seed": 0,
        "n_docs": A.docs, "alphas": ALPHAS, "group": GROUP,
        "script_sha": sha256_file(__file__),
        "started_at": datetime.now(timezone.utc).isoformat()})
    tr_stage("start")

    # --- G4 known-answer fake_quant (до модели, дешёвый) ---
    w_known = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
    q_known = fake_quant(w_known, bits=4, group=2)
    g4_known = float((q_known - w_known).abs().max())
    assert g4_known == 0.0, f"G4: fake_quant([[7,-7]],b4,g2) max|d|={g_known} != 0"
    w_zero = torch.zeros(4, 8, dtype=torch.float32)
    g4_zero = float(fake_quant(w_zero, bits=3, group=4).abs().max())
    assert g4_zero == 0.0, f"G4: fake_quant(zeros) max={g4_zero} != 0"
    _log(f"G4 known-answer ok (max|d|={g4_known}, zeros={g4_zero})")

    from transformers import AutoTokenizer, AutoModelForCausalLM
    _log(f"loading model {MODEL_PATH} (fp32)...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    _log(f"model loaded rss={rss_gb():.2f}G")
    tr_stage("model_loaded")

    pin_sha = sha256_file(PIN)
    texts = json.load(open(PIN))["texts"]
    st = torch.load(STORE_B4, map_location="cpu", weights_only=False)
    Td = [int(v) for v in st["T_d"]]
    del st
    nd = min(A.docs, len(Td), len(texts))

    # --- строки (копия конвенции JUDGE-1) ---
    full_ids = [tok(texts[i], add_special_tokens=False)["input_ids"] for i in range(nd)]
    inp_ids = [full_ids[i][:CAP] for i in range(nd)]     # модель видит <= 64 токенов
    L_max = max(len(x) for x in inp_ids)
    batch = torch.zeros(nd, L_max, dtype=torch.long)
    mask = torch.zeros(nd, L_max, dtype=torch.long)
    for i, ids in enumerate(inp_ids):
        batch[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[i, :len(ids)] = 1

    rows_doc, rows_q, gold, doc_of_row = [], [], [], []
    for i in range(nd):
        span = max(0, Td[i] - ROWMIN)
        for k in range(span):
            q = k + ROWMIN
            if q + 1 >= len(full_ids[i]):
                continue
            rows_doc.append(i)
            rows_q.append(q)
            gold.append(full_ids[i][q + 1])
            doc_of_row.append(i)
    rows_doc = torch.tensor(rows_doc, dtype=torch.long)
    rows_q = torch.tensor(rows_q, dtype=torch.long)
    gold = torch.tensor(gold, dtype=torch.long)
    doc_of_row = torch.tensor(doc_of_row, dtype=torch.long)
    n = len(gold)
    _log(f"доков {nd} строк с целью {n} (ожидаем 30703 при 512 доках)")
    g5 = {"n_docs": nd, "n_rows": n, "expected_rows_full": 30703, "Td_first8": Td[:8],
          "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert n == 30703, f"G5: строк {n} != 30703 (конвенция строк нарушена)"
    _log(f"G5 конвенция: n_rows={n}")

    # --- веса ---
    targets = quant_targets(model)
    n_params_q = sum(p.numel() for _, p in targets)
    W_F = {name: p.data.clone() for name, p in targets}
    W_Q4 = {name: fake_quant(p.data, 4) for name, p in targets}
    W_Q3 = {name: fake_quant(p.data, 3) for name, p in targets}
    _log(f"квантуемых тензоров {len(targets)} ({n_params_q / 1e6:.1f}M params); "
         f"3 копии = {3 * n_params_q * 4 / 1e9:.2f}G; rss={rss_gb():.2f}G")
    tr_stage("weights_prepared")

    def set_weights(alpha):
        with torch.no_grad():
            for name, p in targets:
                if alpha == 0.0:
                    p.data.copy_(W_Q4[name])
                elif alpha == 1.0:
                    p.data.copy_(W_Q3[name])
                else:
                    p.data.copy_((1.0 - alpha) * W_Q4[name] + alpha * W_Q3[name])

    def fwd_hidden() -> torch.Tensor:
        """(nd, L_max, D) fp32, batched, правый паддинг + attention mask.
        model.model(...) — базовая модель (паттерн extract.py), без её logits-транзиента."""
        with torch.no_grad():
            o = model.model(input_ids=batch, attention_mask=mask, use_cache=False)
            h = o.last_hidden_state.float()
        del o
        return h

    def row_metrics(h: torch.Tensor, E_mat: torch.Tensor) -> dict:
        """По строкам (rows_doc, rows_q): NLL, top-1, P1-P2 (prob) с readout-матрицей E_mat."""
        CH = 512
        nll = torch.empty(n)
        top1 = torch.empty(n, dtype=torch.long)
        pp_margin = torch.empty(n)
        for i in range(0, n, CH):
            d_c = rows_doc[i:i + CH]
            q_c = rows_q[i:i + CH]
            Lc = h[d_c, q_c] @ E_mat.T                       # (CH, V)
            logp = torch.log_softmax(Lc, dim=-1)
            nll[i:i + CH] = -logp[torch.arange(Lc.shape[0]), gold[i:i + CH]]
            p = torch.softmax(Lc, dim=-1)
            tp = torch.topk(p, k=2, dim=-1)
            top1[i:i + CH] = tp.indices[:, 0]
            pp_margin[i:i + CH] = tp.values[:, 0] - tp.values[:, 1]
        return {"nll": nll, "top1": top1, "pp_margin": pp_margin}

    res = {"run": "ladder_q3q4_r1", "started_at": datetime.now(timezone.utc).isoformat(),
           "model": MODEL_PATH, "pin": PIN, "pin_sha256": pin_sha,
           "script": "ladder.py (LADDER-Q3Q4)", "script_sha": sha256_file(__file__),
           "n_docs": nd, "n_rows_with_target": n, "group": GROUP, "alphas": ALPHAS,
           "row_convention": ("копия JUDGE-1: T_d[i]=min(64,full_len); row k документа i = "
                              "входная позиция k+2; gold=full_ids[q+1]; 30703 строк при 512 доках"),
           "g4_fake_quant_known_answer": {"max_dev_representable": g4_known, "zeros_max": g4_zero},
           "g5_rows_convention": g5}

    # ДВЕ конвенции readout (найдено прогоном run-1: они дают разные PPL(Q4)):
    #   A = readout через E_F (FP embedding) — конвенция всей линии SB8 (JUDGE-1 читал
    #       h_Q через E_F; PPL(Q4)=50.0836).
    #   B = readout через текущий head (квантованный если tied embed) — «настоящая»
    #       квантованная модель (run-1: PPL(Q4)=52.1984).
    E_fp_embed = W_F.get("model.embed_tokens.weight", W_F.get("lm_head.weight"))
    res["conventions"] = {
        "A": "readout E_F (FP embedding) — конвенция SB8-линии (JUDGE-1/CAND-1/ECON-2)",
        "B": "readout через текущий head (tied embed = квантованный) — end-to-end квантованная модель",
        "note": ("run-1 (единая конвенция B) дал PPL(FP)=38.2805, PPL(Q4)=52.1984 — "
                 "квантование head добавляет ~2 PPL урона сверх trunk-квантования")}

    rungs = {}
    B_sums = {}
    for tag, alpha in [("fp", None)] + [(f"a{int(a * 100):03d}", a) for a in ALPHAS]:
        tr_stage(f"rung_{tag}_start")
        if alpha is None:
            with torch.no_grad():
                for name, p in targets:
                    p.data.copy_(W_F[name])
        else:
            set_weights(alpha)
        h = fwd_hidden()
        _log(f"rung {tag}: forward done rss={rss_gb():.2f}G")
        M = row_metrics(h, E_fp_embed)                      # конвенция A (основная)
        M_B = row_metrics(h, model.lm_head.weight.detach()) # конвенция B (скаляры)
        B_sums[tag] = {"ppl": round(math.exp(float(M_B["nll"].mean())), 4),
                       "top1_gold": round(float((M_B["top1"] == gold).float().mean()), 4),
                       "top1_gold_first4000": round(
                           float((M_B["top1"][:min(4000, n)] == gold[:min(4000, n)]).float().mean()), 4)}
        del M_B, h
        ppl = math.exp(float(M["nll"].mean()))
        R = {"ppl": round(ppl, 4), "nll_mean": round(float(M["nll"].mean()), 6),
             "top1_gold": round(float((M["top1"] == gold).float().mean()), 4),
             "top1_gold_first4000": round(float((M["top1"][:min(4000, n)] == gold[:min(4000, n)]).float().mean()), 4),
             "nll_rows": M["nll"], "top1_ids": M["top1"], "pp_margin": M["pp_margin"]}
        rungs[tag] = R
        _log(f"rung {tag}: [A] PPL={R['ppl']} top1={R['top1_gold']} top1_4000={R['top1_gold_first4000']} | "
             f"[B] PPL={B_sums[tag]['ppl']} top1={B_sums[tag]['top1_gold']}")
        tr_stage(f"rung_{tag}_done")

    # --- G1 FP-якорь ---
    M_FP = rungs["fp"]
    g1 = {"ppl_fp": M_FP["ppl"], "ppl_fp_judge1": 38.2844,
          "top1_4000_fp": M_FP["top1_gold_first4000"], "top1_4000_judge1": 0.3525,
          "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert abs(M_FP["ppl"] - 38.2844) < 0.005, f"G1 PPL(FP) {M_FP['ppl']} != 38.2844"
        assert abs(M_FP["top1_gold_first4000"] - 0.3525) < 0.001, \
            f"G1 top-1 first-4000 {M_FP['top1_gold_first4000']} != 0.3525"
    _log(f"G1 FP-якорь: PPL={M_FP['ppl']} (judge1 38.2844) top1_4000={M_FP['top1_gold_first4000']} (judge1 0.3525)")
    res["g1_fp_anchor"] = g1

    # --- G2 Q4-якорь (alpha=0), конвенция A ---
    M_Q4 = rungs["a000"]
    g2 = {"ppl_q4_A": M_Q4["ppl"], "ppl_q4_A_judge1": 50.0836,
          "ppl_q4_B": B_sums["a000"]["ppl"],
          "top1_q4_A": M_Q4["top1_gold"], "top1_q4_judge1": 0.3191,
          "enforced": A.docs >= 100}
    if A.docs >= 100:
        assert abs(M_Q4["ppl"] - 50.0836) < 0.01, f"G2 PPL(Q4,A) {M_Q4['ppl']} != 50.0836"
        assert abs(M_Q4["top1_gold"] - 0.3191) < 0.005, f"G2 top-1(Q4,A) {M_Q4['top1_gold']} != 0.3191"
    _log(f"G2 Q4-якорь [A]: PPL={M_Q4['ppl']} (judge1 50.0836) top1={M_Q4['top1_gold']} (judge1 0.3191) | [B] PPL={B_sums['a000']['ppl']}")
    res["g2_q4_anchor"] = g2

    # --- flipped rows к FP ---
    for tag, R in rungs.items():
        if tag == "fp":
            R["flipped_share_vs_fp"] = 0.0
            continue
        R["flipped_share_vs_fp"] = round(float((R["top1_ids"] != M_FP["top1_ids"]).float().mean()), 4)

    # --- развилки (FP P1-P2 < eps) ---
    forks = {}
    for eps in EPS_FORK:
        m = M_FP["pp_margin"] < eps
        n_fork = int(m.sum())
        f = {"n_rows": n_fork, "share": round(n_fork / n, 4)}
        for tag, R in rungs.items():
            if tag == "fp":
                continue
            f[f"dNLL_{tag}_on_forks"] = round(float((R["nll_rows"][m] - M_FP["nll_rows"][m]).mean()), 6)
            f[f"dNLL_{tag}_all"] = round(float((R["nll_rows"] - M_FP["nll_rows"]).mean()), 6)
            f[f"top1_{tag}_on_forks"] = round(float((R["top1_ids"][m] == gold[m]).float().mean()), 4)
        forks[f"eps_{eps}"] = f
        _log(f"forks eps={eps}: n={n_fork} ({100 * n_fork / n:.2f}%)")
    res["forks_fp_defined"] = forks

    # --- таблица S-кривой (обе конвенции) ---
    res["b_sums"] = B_sums
    res["ladder_table"] = []
    for tag in ["fp"] + [f"a{int(a * 100):03d}" for a in ALPHAS]:
        R = rungs[tag]
        res["ladder_table"].append({
            "rung": tag, "alpha": None if tag == "fp" else float(tag[1:]) / 100,
            "ppl_A": R["ppl"], "ppl_B": B_sums[tag]["ppl"],
            "top1_A": R["top1_gold"], "top1_B": B_sums[tag]["top1_gold"],
            "flipped_share_vs_fp": R["flipped_share_vs_fp"]})
    # G3 описательный
    res["g3_q3_vs_q4"] = {"ppl_q3_A": rungs["a100"]["ppl"], "ppl_q4_A": M_Q4["ppl"],
                          "ppl_q3_B": B_sums["a100"]["ppl"], "ppl_q4_B": B_sums["a000"]["ppl"],
                          "note": "PPL(Q3)>PPL(Q4) ожидается; если нет — находка, не баг"}

    # --- пер-документ NLL для будущих корреляций (округлённый список) ---
    per_doc = {}
    for tag, R in rungs.items():
        doc_nll = {}
        for d in range(nd):
            sel = doc_of_row == d
            if int(sel.sum()) > 0:
                doc_nll[str(int(d))] = round(float(R["nll_rows"][sel].mean()), 6)
        per_doc[tag] = doc_nll
    res["per_doc_nll"] = per_doc

    # --- чистим тензоры перед дампом ---
    for tag, R in rungs.items():
        R["nll_rows"] = [round(float(v), 6) for v in R["nll_rows"].tolist()]
        R["top1_ids"] = [int(v) for v in R["top1_ids"].tolist()]
        R["pp_margin"] = [round(float(v), 6) for v in R["pp_margin"].tolist()]

    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["duration_s"] = round(time.time() - _t0, 1)
    res["status"] = "ok"
    res["peak_rss_gb"] = round(rss_gb(), 2)

    out_path = OUT_SMOKE if A.docs < 100 else OUT_FULL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from tools.artifact_io import dump_json_atomic
    dump_json_atomic(res, str(out_path), indent=1)
    _log(f"артефакт {out_path}")
    if TIO is not None:
        try:
            TIO.log({"ppl_fp_A": M_FP["ppl"], "ppl_q4_A": M_Q4["ppl"],
                     "ppl_q3_A": rungs["a100"]["ppl"],
                     "ppl_q4_B": B_sums["a000"]["ppl"], "ppl_q3_B": B_sums["a100"]["ppl"],
                     "status": "ok"}, step=int(time.time() - _t0))
            TIO.finish()
        except Exception as E:
            _log(f"trackio finish: {E}")
    _log("LADDER_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
