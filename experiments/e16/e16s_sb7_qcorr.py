#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e16s_sb7_qcorr.py — машина e16s_sb7-qcorr (docs/TZ_E16S_SB7.md r3; TZ-ревью PASS 14.12).

Вопрос оператора (14.12): при q∈{2,3,4} (embeds≡lm_head НЕ квантуются) работает ли
послойная линейная коррекция по схеме S+E(i) (LOO-ridge карта h^Q_ℓ → ≈h^F_ℓ):
(a) уменьшает ли она послойное расхождение E(i)_ℓ, (b) улучшает ли РЕАЛЬНУЮ
генерацию на bank_v7.

Стадии (TZ §3):
  A — экстракция h^Q_q по слоям для q∈{2,3,4} (embeds-fp: 186 по-слойных Linears,
      tied-тензор embed≡lm_head исключён по data_ptr — конвенция TB7c);
      сторы /data/e16s_sb7/sb7_layers_q{q}.pt + манифесты.
  B — послойный анализ (disk-only; S3A.analyze_layer дословно через импорт) +
      G4-валидация (legacy-срез воспроизводит sb3a_layers.json ≤1e-9) + D1/D2/D3.
  C — ОБЯЗАТЕЛЬНАЯ проверка реальной генерацией на bank_v7 (7 карт, правила
      VF r8/r8.5 дословно: greedy, MAX_NEW=64, P1-извлечение, r6 score, correct:=ok).

Гейты G1..G8 (TZ §4), правило решения §6 (W/L/T + односторонний binomial sign-test,
α=0.05). Провенанс §10: script_sha+script+git_commit+machine+machine_subrevision.
Trackio §9: exp130_e16s_sb7_qcorr-r1.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

import e16s_sb2_sweep as M        # kfold/doc_slices/solve_ridge/lam_abs/san (машина r3)
import e16s_sb2_extract as E2     # fake_quant/quant_targets/CAP/ROWMIN (TZ §1 машина кванта)
import e16s_sb3a_layers as S3A    # analyze_layer/fold_grams/sse_gramm/loo_select (дословно)
from artifact_io import dump_json_atomic   # noqa: E402

# ---------------- фиксированные константы (TZ §1, §4, §8) ----------------
MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
PIN = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
PIN_SHA256 = "b10d053d07315f94011fbfda9b595d6b65ef1d574bdd0c621cccc4c4c3a16ed2"
BANK = ROOT / "data/vfacet/bank_v7_simple.json"
BANK_SHA256 = "14777d887e5b64cc082082a87a19bd37bb2ff5dbe81b18223b155bb18b568191"
VF8_ART = ROOT / "results/E16s/vf_gen_r8_bank7.json"
SB3A_STORE = Path("/data/e16s_sb3a/sb3a_layers.pt")
SB3A_STORE_SHA256 = "e0bc8a39aec40cf13d1dee2aac3cefe78ffb638070f163e7c15044683bfca01f"
SB3A_ART = ROOT / "results/E16s/sb3a_layers.json"
STORE_DIR = Path("/data/e16s_sb7")
TZ_REL = "docs/TZ_E16S_SB7.md"
OUT = ROOT / "results/E16s/sb7_qcorr.json"
LOG_REL = "logs/E16s/e16s_sb7_qcorr_r2.log"

D = 1024
K_BLOCKS = 8
N_POS_EXPECT = 30748
N_DOCS_EXPECT = 512
T_D_ANCHOR = [64, 64, 42, 64, 64, 64, 50, 64]   # e16s_sb2_extract.py:38 (поле SB1)
N_POS_ANCHOR = 460                              # e16s_sb2_extract.py:39
ROWMIN = 2
CAP = 64
GROUP = 128
MAX_NEW = 64
BITS_LIST = (2, 3, 4)
CARDS = ("fp", "q2", "q3", "q4", "q2c", "q3c", "q4c")
INTERVENE_L = tuple(range(1, 24))               # TZ §3 Stage C: блоки 1..23 (0 и 24 — нет)
N_TARGETS_EXPECT = 186                          # sb6_tb7c_fwd_ladder.py:123 (sp. f7)
MACHINE = "e16s_sb7-qcorr"
MACHINE_SUBREV = ("r2: TZ r3 (PASS 14.12); embeds-fp: 186 по-слойных Linears (tied-тензор "
                  "embed≡lm_head исключён по data_ptr, конвенция TB7c); A_ℓ(q) = id_dense из "
                  "Stage B (A_pooled = I + solve_ridge(G_pooled, B_pooled−G_pooled, λ_best(q,ℓ)), "
                  "fit на полных граммах без LOO — bank_v7 holdout по п.15); pre-hooks на "
                  "блоках ℓ=1..23 (z' = z·A, без транспонирования — конвенция h@A машины SB3a); "
                  "генерация = правила VF r8/r8.5 дословно (greedy, MAX_NEW=64, P1, r6 score, "
                  "correct:=ok); r2: фикс status-bug в main() — phase_C 'interrupted' (budget) "
                  "ранее перезаписывался 'ok'; re-run только stage C (A-stores + B-maps на "
                  "диске, sha-verified), карты детерминированы (F8)")
RUN_NAME = "exp130_e16s_sb7_qcorr-r2"
MIN_AVAIL_GB = 10.5
TORCH_THREADS = 6
BUDGET_TOTAL_S = 14400.0    # TZ §8: жёсткий потолок 4 ч
SEED = 0
MARKER = "E16S_SB7_DONE"

_t0 = time.time()
_PEAK_RSS = 0.0
_LOGF = None


def log(msg: str) -> None:
    global _PEAK_RSS
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOGF is not None:
        _LOGF.write(line + "\n")
        _LOGF.flush()


def rss() -> float:
    for ln in open("/proc/self/status"):
        if ln.startswith("VmRSS"):
            return int(ln.split()[1]) / 1048576.0
    return 0.0


def mark_rss() -> None:
    global _PEAK_RSS
    _PEAK_RSS = max(_PEAK_RSS, rss())


def malloc_trim() -> None:
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def avail_gb() -> float:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable"):
            return int(ln.split()[1]) / 1048576.0
    return 0.0


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def peak_estimate(stage: str) -> float:
    """Формулы TZ §8 (P3-2/P3-3 р1-ревью) — явные члены, не «на глаз»."""
    if stage == "A":
        # fp32-модель 3.3G + накопление 25×n_pos×D fp16 + overhead
        return 3.3 + 25 * N_POS_EXPECT * D * 2 / 1e9 + 0.5
    if stage == "B":
        # 2×n_pos×D×8B (fp64-срезы) + 4×D²×8B (граммы) + overhead
        return (2 * N_POS_EXPECT * D * 8 + 4 * D * D * 8) / 1e9 + 0.5
    if stage == "C":
        # fp32-модель 3.3G (tied-тензор не дублируется) + orig-копии 186 весов 2.3G
        # + overhead/батчи 1.5G
        return 3.3 + 2.3 + 1.5
    raise ValueError(stage)


# ---------------- аргументы ----------------
P = argparse.ArgumentParser()
P.add_argument("--stage", choices=("all", "A", "B", "C"), default="all")
P.add_argument("--limit", type=int, default=0, help="Stage C: только первые N предметов")
P.add_argument("--limit-docs", type=int, default=0, help="Stage A: только первые N доков")
P.add_argument("--smoke", action="store_true",
               help="смок-режим: сторы в /tmp, C = 2 предмета × {fp,q2,q2c(identity-карты)}, G5")
A = P.parse_args()
if A.smoke:
    RUN_NAME += "-smoke"
    A.limit = max(A.limit, 2)
    A.limit_docs = max(A.limit_docs, 8)
# смок не загрязняет канон-пути (паттерн VF r8: смок → /tmp)
if A.smoke:
    OUT = Path("/tmp/sb7_qcorr_smoke.json")
    LOG_REL = "logs/E16s/e16s_sb7_qcorr_r1_smoke.log"

SCRIPT_SHA = sha256_file(Path(__file__))
try:
    import subprocess as _sp
    GIT_COMMIT = _sp.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=str(ROOT)).stdout.strip() or "no-git"
except Exception:
    GIT_COMMIT = "no-git"
TZ_SHA_AT_LAUNCH = sha256_file(ROOT / TZ_REL) if (ROOT / TZ_REL).exists() else "no-tz"

ART = {
    "kind": "sb7_qcorr", "machine": MACHINE, "run": RUN_NAME,
    "meta": {
        "script": str(Path(__file__).resolve()), "script_sha": SCRIPT_SHA,
        "git_commit": GIT_COMMIT, "tz": TZ_REL, "tz_sha256_at_launch": TZ_SHA_AT_LAUNCH,
        "machine_subrevision": MACHINE_SUBREV, "model": str(MODEL), "device": "cpu",
        "seed": SEED, "threads": TORCH_THREADS, "started_at": datetime.now().isoformat(),
        "pin": str(PIN), "pin_sha256": PIN_SHA256, "bank": str(BANK),
        "bank_sha256": BANK_SHA256, "sb3a_store": str(SB3A_STORE),
        "sb3a_store_sha256": SB3A_STORE_SHA256, "vf8_artifact": str(VF8_ART),
        "max_new": MAX_NEW, "group": GROUP, "bits": list(BITS_LIST),
        "cards": list(CARDS), "intervene_l": list(INTERVENE_L),
        "n_targets": N_TARGETS_EXPECT, "smoke": bool(A.smoke),
        "limit": A.limit, "limit_docs": A.limit_docs,
        "scope": {"n_docs": N_DOCS_EXPECT, "n_pos": N_POS_EXPECT, "bank_n": 51,
                  "machine": MACHINE, "machine_subrevision": MACHINE_SUBREV[:40]},
        "peak_est_gb": {"A": round(peak_estimate("A"), 2),
                        "B": round(peak_estimate("B"), 2),
                        "C": round(peak_estimate("C"), 2)},
        "min_avail_gb": MIN_AVAIL_GB,
        "extraction_spec": "P1 + r6 score + looped: exec из experiments/e16/vf_bank4_profile.py "
                           "и experiments/e16/vf_gen_r6_t4.py (дословно, как в VF r8)",
        "note": "embeds≡lm_head (tie_word_embeddings=true) НЕ квантуются — deployment-режим "
                "(конвенция sb6_tb7c_fwd_ladder.path_targets); qN ≠ VF r8 bNblk128 "
                "(embeds-q) — cross-machine несопоставимо (TZ §12.4)",
    },
    "gates": {}, "analysis": {}, "derived": {}, "generation": {}, "verdicts": {},
    "deviations": [],
}

TIO = None


def dump() -> None:
    ART["meta"]["finished_at"] = datetime.now().isoformat()
    ART["meta"]["duration_s"] = round(time.time() - _t0, 1)
    ART["meta"]["peak_rss_gb"] = round(_PEAK_RSS, 2)
    try:
        dump_json_atomic(ART, str(OUT))
    except Exception as E:
        print("@@LINE DUMP_FAIL | %r" % E, flush=True)
        ART["meta"]["dump_fail"] = repr(E)


def fatal(msg: str, code: int = 2) -> None:
    log(f"FATAL | {msg}")
    ART["meta"]["status"] = "invalid"
    ART["meta"]["fatal"] = msg
    ART["deviations"].append("FATAL: " + msg)
    dump()
    if TIO is not None:
        try:
            TIO.log({"t": round(time.time() - _t0, 1), "stage": "fatal", "status": "crash"})
        except Exception:
            pass
    sys.exit(code)


# ---------------- trackio (ТЗ §9; отказ trackio не убивает прогон) ----------------
def trackio_init() -> None:
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
        TIO = trackio.init(project="prism", name=RUN_NAME, group="E16s", config={
            "started_at": ART["meta"]["started_at"], "device": "cpu", "model": str(MODEL),
            "bank_sha256": BANK_SHA256[:16], "machine": MACHINE,
            "script_sha": SCRIPT_SHA[:16], "revision": "r1", "seed": SEED,
            "bits": list(BITS_LIST), "group": GROUP, "smoke": bool(A.smoke)})
        TIO.log({"t": 0.0, "stage": "init"}, step=0)
    except Exception as E:
        log(f"trackio: недоступен ({E}) — прогон без тайм-меток")
        TIO = None


def tr_stage(name: str) -> None:
    t = round(time.time() - _t0, 1)
    log(f"stage {name} @ {t}s")
    mark_rss()
    if TIO is not None:
        try:
            TIO.log({"stage": name, "stage_s": t}, step=t)
        except Exception as E:
            log(f"trackio.log: {E}")


def mem_gate(stage: str) -> None:
    av = avail_gb()
    est = peak_estimate(stage)
    log(f"MEM | avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est({stage})={est:.2f}G")
    mark_rss()
    if av < MIN_AVAIL_GB:
        fatal(f"avail {av:.1f}G < гейт {MIN_AVAIL_GB:.1f}G (PEAK_{stage}≈{est:.1f}G + резерв)")


# ---------------- exec ТОЧНЫХ функций (паттерн VF r8: exec, не копия) ----------------
def exec_fns(src_path: str, funcs: set, consts: set) -> dict:
    src = open(src_path, encoding="utf-8").read()
    tree = ast.parse(src)
    picked, picked_c = [], []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in funcs:
            picked.append(ast.get_source_segment(src, n))
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in consts:
                    picked_c.append(ast.get_source_segment(src, n))
    NS = {"re": re, "math": math, "torch": torch}
    exec("\n".join(picked_c + picked), NS)   # noqa: S102 (фиксированные источники, TZ §3)
    return NS


def known_answer_gates() -> None:
    """G8 (fake_quant known-answer, до первого кванта) + G7 (degenerate guard, до основного
    пути) — TZ §4; оба падают до чисел."""
    # G8: known-answer на arange-матрице (TZ §4 G8; конвенция r8-гейтов)
    base = torch.arange(256, dtype=torch.float32).reshape(2, 128) - 128
    wq2 = E2.fake_quant(base, 2, GROUP)
    wq4 = E2.fake_quant(base, 4, GROUP)
    assert wq2.shape == (2, 128), "G8: форма fake_quant"
    assert float(wq2.abs().max()) <= 128.0 + 1e-4, "G8: |wq| <= max|x|"
    assert wq2[0].unique().numel() <= 3, f"G8: b=2 уровни <=3 (qmax=1), получено {wq2[0].unique().numel()}"
    assert wq4[0].unique().numel() <= 15, f"G8: b=4 уровни <=15 (qmax=7), получено {wq4[0].unique().numel()}"
    assert not torch.equal(wq2, wq4), "G8: b=2 != b=4"
    raised = False
    try:
        E2.fake_quant(torch.zeros(4, 4), 1, GROUP)
    except AssertionError:
        raised = True
    assert raised, "G8: bits=1 обязан упасть (guard bits>=2) — fake_quant не упал"
    ART["gates"]["G8_g_bits"] = {"ok": True,
        "detail": "b=2: |wq|max<=128, <=3 уровней; b=4: <=15 уровней; b2!=b4; bits=1 guard (exec)"}
    log("G8 ok: fake_quant known-answer")
    # G7: нулевое расхождение (H_Q := H_F) ⇒ guard=True, rescue=null (не NaN)
    torch.manual_seed(SEED)
    Td8 = [64] * 8                      # 8 доков × (64−2) = 496 позиций
    npos_s = 8 * (64 - ROWMIN)
    hf_s = torch.randn(npos_s, D).half()
    r = S3A.analyze_layer(hf_s, hf_s.clone(),
                          M.kfold(M.doc_slices(Td8), K_BLOCKS), npos_s)
    vals = [v for v in r.values() if isinstance(v, float)]
    nan_count = sum(1 for v in vals if math.isnan(v))
    ok7 = bool(r.get("guard")) and nan_count == 0
    ART["gates"]["G7_g_degenerate"] = {"ok": ok7, "guard": bool(r.get("guard")),
        "sst": r.get("sst"), "sse_id_full": r.get("sse_id_full"), "nan_count": nan_count,
        "detail": "H_Q=H_F ⇒ SSE(I)=0 ⇒ guard=True, rescue=null (не NaN)"}
    if not ok7:
        fatal("G7 FAIL: degenerate-слой не дал guard/null (см. gates.G7)")
    log(f"G7 ok: guard={r.get('guard')} sst={r.get('sst'):.2e} sse_id={r.get('sse_id_full'):.2e} nan={nan_count}")


# ================================================================ Stage A (ТЗ §3)
def path_targets(model):
    """186 по-слойных Linears; ОБЩИЙ tied-тензор (lm_head ≡ embed_tokens) исключён по
    data_ptr (конвенция sb6_tb7c_fwd_ladder.path_targets, sp. f7)."""
    emb = model.model.embed_tokens.weight
    out = [(n, p) for (n, p) in E2.quant_targets(model) if p.data_ptr() != emb.data_ptr()]
    assert len(out) == N_TARGETS_EXPECT, \
        f"ожидается {N_TARGETS_EXPECT} targets (sp. f7), получено {len(out)}"
    return out


def extract_q(q: int) -> None:
    tr_stage(f"extract_q{q}")
    mark_rss()
    store_p = (Path("/tmp") if A.smoke else STORE_DIR) / f"sb7_layers_q{q}.pt"
    mani_p = store_p.with_suffix(".manifest.json")
    if store_p.exists() and mani_p.exists():
        m = json.loads(mani_p.read_text(encoding="utf-8"))
        if m.get("sha256") == sha256_file(store_p):
            log(f"stage A q={q}: store существует (sha match) — экстракция пропускается")
            ART.setdefault("stores", {})[f"q{q}"] = str(store_p)
            return
    mem_gate("A")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log(f"load model fp32 (q={q})")
    tk = AutoTokenizer.from_pretrained(str(MODEL))
    m = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    mark_rss()
    # G1 (pre): tie-инвариант до кванта
    tie_pre = m.model.embed_tokens.weight.data_ptr() == m.lm_head.weight.data_ptr()
    assert tie_pre, "G1: до кванта data_ptr(lm_head) != data_ptr(embed) — модель не та"
    emb_ptr = m.model.embed_tokens.weight.data_ptr()
    targets = path_targets(m)
    emb_before = m.model.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        for n, p in targets:
            assert p.data_ptr() != emb_ptr, f"G1: target {n} = tied-тензор — квант embeds запрещён"
            p.data.copy_(E2.fake_quant(p.data, q, GROUP))
    # G1 (post): embeds-fp + tie-инвариант после кванта
    d_emb = float((m.model.embed_tokens.weight.detach() - emb_before).abs().max())
    tie_post = m.model.embed_tokens.weight.data_ptr() == m.lm_head.weight.data_ptr()
    g1 = {"tie_pre": bool(tie_pre), "tie_post": bool(tie_post), "embed_maxdiff": d_emb,
          "n_targets": len(targets), "ok": bool(tie_pre and tie_post and d_emb == 0.0)}
    ART["gates"].setdefault("G1_g_tied_embeds_fp", {})[f"q{q}"] = g1
    if not g1["ok"]:
        fatal(f"G1 FAIL (q={q}): embeds-fp/tie нарушен (см. gates.G1)")
    log(f"G1 ok (q={q}): tie_pre={tie_pre} tie_post={tie_post} max|Δembed|={d_emb:.3e} n_targets={len(targets)}")
    # доки pina (та же токенизация, что SB3a extraction)
    pin_sha = sha256_file(PIN)
    if pin_sha != PIN_SHA256:
        fatal(f"G-PIN: sha256 pina {pin_sha[:16]}… != {PIN_SHA256[:16]}…")
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"][:N_DOCS_EXPECT]
    if A.limit_docs:
        texts = texts[:A.limit_docs]
    docs = [tk(t, return_tensors="pt", truncation=True, max_length=CAP).input_ids for t in texts]
    lens = [int(d.shape[1]) for d in docs]
    n_pos = sum(T - ROWMIN for T in lens)
    # G6 (anchor-часть; n_pos-часть — только полный режим)
    g6 = {"T_d_8": lens[:8], "anchor": T_D_ANCHOR,
          "anchor_ok": lens[:8] == T_D_ANCHOR,
          "n_pos_anchor_sum": int(sum(T - ROWMIN for T in lens[:8])),
          "n_pos_anchor_ok": int(sum(T - ROWMIN for T in lens[:8])) == N_POS_ANCHOR}
    if not A.limit_docs:
        g6["n_pos"] = n_pos
        g6["n_pos_ok"] = n_pos == N_POS_EXPECT
        if not (g6["anchor_ok"] and g6["n_pos_anchor_ok"] and g6["n_pos_ok"]):
            fatal(f"G6 FAIL (q={q}): field/n_pos не совпадает с anchor (см. gates.G6)")
    ART["gates"].setdefault("G6_g_field_n_pos", {})[f"q{q}"] = g6
    log(f"G6 (q={q}): T_d[:8]={lens[:8]} anchor_ok={g6['anchor_ok']} "
        f"pos_anchor={g6['n_pos_anchor_sum']} n_pos={n_pos}")
    # forward: 25 residual-slices fp16
    L16: list[list[torch.Tensor]] = [[] for _ in range(25)]
    t0 = time.time()
    for di, ids in enumerate(docs):
        hs = S3A.fwd_hs(m, ids)
        for l in range(25):
            h = S3A.layer_slice(hs, l)          # [n_d, D] fp32
            L16[l].append(h.half())
        del hs
        if (di + 1) % 64 == 0:
            malloc_trim()
            mark_rss()
            log(f"q{q} F {di + 1}/{len(docs)} rss={rss():.2f}G "
                f"t={time.time() - t0:.0f}s t/doc={((time.time() - t0) / (di + 1)):.2f}s")
    H = [torch.cat(L16[l], 0) for l in range(25)]
    hQ = torch.stack(H, 0)                      # [25, n_pos, D] fp16
    del H, L16, m
    malloc_trim()
    mark_rss()
    # store + манифест
    store_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = store_p.with_suffix(".tmp.pt")
    torch.save({"h_Q": hQ, "T_d": lens,
                "doc_sha": [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts],
                "dtype": "float16", "bits": q, "group": GROUP,
                "embeds_quantized": False}, str(tmp_p))
    os.replace(tmp_p, store_p)
    sha = sha256_file(store_p)
    mani = {"path": str(store_p), "sha256": sha, "bytes": os.path.getsize(store_p),
            "bits": q, "group": GROUP, "embeds_quantized": False,
            "n_docs": len(lens), "n_pos": n_pos, "pin_sha256": pin_sha,
            "machine": MACHINE, "script_sha": SCRIPT_SHA, "git_commit": GIT_COMMIT,
            "smoke": bool(A.smoke),
            "started_at": datetime.now().isoformat(), "status": "ok"}
    mani_p.write_text(json.dumps(mani, ensure_ascii=False, indent=1), encoding="utf-8")
    ART.setdefault("stores", {})[f"q{q}"] = {"path": str(store_p), "sha256": sha,
                                             "bytes": mani["bytes"], "n_pos": n_pos}
    log(f"stage A q={q}: DONE {store_p} sha={sha[:16]}… {mani['bytes']}B rss={rss():.2f}G")


# ================================================================ Stage B (ТЗ §3)
def layer_metrics_json(r: dict) -> dict:
    """analyze_layer → JSON-безопасный словарь (A_pooled-тензор исключён)."""
    out = {}
    for k, v in r.items():
        if k == "A_pooled":
            continue
        if isinstance(v, list):
            out[k] = [float(x) for x in v]
        elif isinstance(v, dict):
            out[k] = {str(kk): (float(vv) if isinstance(vv, (int, float)) else vv)
                      for kk, vv in v.items()}
        elif isinstance(v, (int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def phase_B() -> None:
    tr_stage("analyze")
    mark_rss()
    if not A.smoke:
        mem_gate("B")
    if sha256_file(SB3A_STORE) != SB3A_STORE_SHA256:
        fatal(f"G-STORAGE: sha256 SB3a-стора != {SB3A_STORE_SHA256[:16]}…")
    log(f"load SB3a store {SB3A_STORE}")
    sb3a = torch.load(str(SB3A_STORE), map_location="cpu", weights_only=True)
    HF = sb3a["h_F"]                              # [25, n_pos, D] fp16
    T_d = [int(t) for t in sb3a["T_d"]]
    doc_sha_sb3a = [str(x) for x in sb3a["doc_sha"]]
    n_pos = int(HF.shape[1])
    assert n_pos == N_POS_EXPECT and HF.shape[0] == 25 and HF.shape[2] == D, \
        f"SB3a store shape {(tuple(HF.shape))} != [25,{N_POS_EXPECT},{D}]"
    mark_rss()
    docs = M.doc_slices(T_d)
    folds_full = M.kfold(docs, K_BLOCKS)   # полный корпус — для G4 (legacy-срез полный)
    # Эффективные фолды: полный режим = полный корпус; смок = префикс (T_d SB7-стора).
    # Позиции 0..n_pos_eff в HF (полном сторе) и в smoke-HQ — ОДНИ И ТОТЖЕ (та же
    # последовательность документов) ⇒ фолды префикса валидны для обоих тензоров.
    if A.smoke:
        _hq2 = torch.load(str(Path("/tmp") / "sb7_layers_q2.pt"),
                          map_location="cpu", weights_only=True)
        Td_eff = [int(t) for t in _hq2["T_d"]]
        del _hq2
    else:
        Td_eff = T_d
    folds_eff = M.kfold(M.doc_slices(Td_eff), K_BLOCKS)
    n_pos_eff = int(sum(t - ROWMIN for t in Td_eff))
    log(f"Stage B: n_pos_full={n_pos} n_pos_eff={n_pos_eff} "
        f"(smoke={A.smoke}: профиль по префиксу)")

    # --- G6 (doc_sha-часть): doc_sha SB7-сторов == doc_sha SB3a-стора
    g6b = {}
    for q in BITS_LIST:
        store_p = (Path("/tmp") if A.smoke else STORE_DIR) / f"sb7_layers_q{q}.pt"
        mani_p = store_p.with_suffix(".manifest.json")
        if not store_p.exists():
            fatal(f"Stage B: нет store {store_p} (сначала Stage A)")
        mani = json.loads(mani_p.read_text(encoding="utf-8"))
        HQq = torch.load(str(store_p), map_location="cpu", weights_only=True)
        HQ = HQq["h_Q"]
        Td_q = [int(t) for t in HQq["T_d"]]
        sha_q = [str(x) for x in HQq["doc_sha"]]
        # SB7-стор обязан быть ПРЕФИКСОМ SB3a-корпуса: полный режим = точное совпадение
        # (512==512), смок = первые N доков того же порядка (smoke-режим)
        nq = len(Td_q)
        ok = (nq <= len(T_d)) and (Td_q == T_d[:nq]) and (sha_q == doc_sha_sb3a[:nq])
        g6b[f"q{q}"] = {"n_docs_sb7": nq, "n_docs_sb3a": len(T_d),
                        "T_d_prefix_match": Td_q == T_d[:nq],
                        "doc_sha_prefix_match": sha_q == doc_sha_sb3a[:nq],
                        "ok": bool(ok)}
        if not ok:
            fatal(f"G6 FAIL (q={q}): T_d/doc_sha SB7-стора != SB3a-стора")
        ART_B_HQ[q] = HQ
    ART["gates"].setdefault("G6_g_field_n_pos", {})["stageB_doc_sha"] = g6b
    log("G6 stage-B ok: T_d/doc_sha всех SB7-сторов совпадают с SB3a-стором")

    # --- G2: slice 0 каждого SB7-стора vs h_F[0] (embeds-fp ⇒ тождественно)
    g2 = {}
    for q in BITS_LIST:
        HQ = ART_B_HQ[q]
        nq = HQ.shape[1]   # полный режим: 30748; смок: префикс (позиции совпадают)
        d0 = float((HQ[0].float() - HF[0][:nq].float()).abs().max())
        g2[f"q{q}"] = {"max_abs": d0, "n_pos": int(nq), "ok": d0 == 0.0}
    ART["gates"]["G2_g_slice0_zero"] = g2
    if not all(g2[f"q{q}"]["ok"] for q in BITS_LIST):
        fatal(f"G2 FAIL: slice 0 != h_F[0] (embeds-fp нарушен; см. gates.G2)")
    log(f"G2 ok: max|h_0^Q − h_0^F| = {max(v['max_abs'] for v in g2.values()):.3e} (все q)")

    # --- G4: legacy-срез (H_F vs h_Q b4-embedsQ из SB3a-стора) воспроизводит
    # опубликованные sb3a_layers.json rescue_disk ≤1e-9 (ДО Stage C; TZ §4 G4)
    art3a = json.loads(SB3A_ART.read_text(encoding="utf-8"))
    layers3a = art3a["layers"]
    g4 = {}
    for l in (0, 1, 6, 11, 16, 23, 24):
        r = S3A.analyze_layer(HF[l], sb3a["h_Q"][l], folds_full, n_pos)
        pub = layers3a[str(l)]["rescue_disk"]
        rec = r.get("rescue_disk")
        ok = rec is not None and abs(rec - pub) <= 1e-9
        g4[str(l)] = {"recomputed": rec, "published": pub,
                      "abs_diff": (abs(rec - pub) if rec is not None else None), "ok": bool(ok)}
        log(f"G4 l={l}: recomputed={rec} published={pub} diff={g4[str(l)]['abs_diff']}")
    ART["gates"]["G4_g_machine_vs_sb3a"] = g4
    if not all(v["ok"] for v in g4.values()):
        fatal("G4 FAIL: Stage-B машина не воспроизводит опубликованные SB3a-числа "
              "(≤1e-9) — машина карт не валидна, Stage C не запускается (TZ §4)")
    log("G4 ok: legacy-срез воспроизводит sb3a_layers.json rescue_disk ≤1e-9 (7 слоёв)")
    del sb3a
    malloc_trim()
    mark_rss()

    # --- профиль по слоям для q∈{2,3,4} (машина SB3a дословно)
    analysis = {}
    for q in BITS_LIST:
        HQ = ART_B_HQ[q]
        maps_q = {}
        t0 = time.time()
        for l in range(25):
            r = S3A.analyze_layer(HF[l][:n_pos_eff], HQ[l], folds_eff, n_pos_eff)
            analysis.setdefault(str(q), {})[str(l)] = layer_metrics_json(r)
            if not r.get("guard"):
                maps_q[l] = r["A_pooled"].float()     # [1024,1024] fp32 для Stage C
            mark_rss()
            log(f"q={q} l={l}: " + (
                f"guard (sst={r['sst']:.2e}, sse_id={r['sse_id_full']:.2e})" if r.get("guard")
                else f"rel_gap={r['rel_gap']:.5f} r2_loo={r['r2_loo']:.5f} "
                     f"rescue_disk={r['rescue_disk']:.5f}(±{r['rescue_disk_se']:.5f}) "
                     f"rescue0={r['rescue_disk_zero']:.5f} lam={r['lam_rel']:g}"))
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        maps_out = (Path("/tmp") if A.smoke else STORE_DIR) / f"maps_q{q}.pt"
        torch.save(maps_q, str(maps_out))
        log(f"q={q}: профиль DONE {time.time() - t0:.0f}s, карты → {maps_out} "
            f"(n_layers={len(maps_q)})")
        ART_B_HQ.pop(q, None)          # освободить HQ после профиля
        del HQ
    ART["analysis"] = analysis
    dump()

    # --- D1 (монотонность rel_gap по q: ожидается рост при снижении битов)
    d1 = {"per_l": {}, "n_violations": 0, "rule": "rel_gap(l,q=2) >= rel_gap(l,q=3) >= rel_gap(l,q=4)"}
    for l in range(25):
        g2v = analysis["2"][str(l)].get("rel_gap")
        g3v = analysis["3"][str(l)].get("rel_gap")
        g4v = analysis["4"][str(l)].get("rel_gap")
        if None in (g2v, g3v, g4v):
            d1["per_l"][str(l)] = {"rel_gap_q2": g2v, "rel_gap_q3": g3v, "rel_gap_q4": g4v,
                                   "monotone": None, "note": "guard-слой, нет rel_gap"}
            continue
        mono = (g2v >= g3v) and (g3v >= g4v)
        d1["per_l"][str(l)] = {"rel_gap_q2": g2v, "rel_gap_q3": g3v, "rel_gap_q4": g4v,
                               "monotone": bool(mono)}
        if not mono:
            d1["n_violations"] += 1
    ART["derived"]["D1_monotonicity"] = d1
    log(f"D1: нарушений монотонности rel_gap по q: {d1['n_violations']}/25")

    # --- D2 (wrong-layer, ось E): карта A_ℓ, применённая к данным среза ℓ+1
    # пре-рег отношение (TZ §3 Stage B D2): cross_rescue <= 0.5 × same_rescue
    d2 = {"rule": "cross_rescue_l(q) <= 0.5 × same_rescue_l(q); нарушение = наблюдение, "
                  "не гейт (TZ r2)", "cells": {}}
    # HQ по q — с диска (ART_B_HQ освобождён после профиля; позиции = префикс SB3a)
    for q in BITS_LIST:
        store_p = (Path("/tmp") if A.smoke else STORE_DIR) / f"sb7_layers_q{q}.pt"
        HQq = torch.load(str(store_p), map_location="cpu", weights_only=True)["h_Q"]
        maps_q = {int(k): v for k, v in
                  torch.load(str((Path("/tmp") if A.smoke else STORE_DIR) / f"maps_q{q}.pt"),
                             map_location="cpu", weights_only=True).items()}
        for l in (1, 23):
            l2 = l + 1
            hq2_d = HQq[l2].double()
            hf2_d = HF[l2][:n_pos_eff].double()   # smoke: префикс (позиции совпадают)
            G2m = hq2_d.T @ hq2_d
            B2m = hq2_d.T @ hf2_d
            sst2 = float((hf2_d ** 2).sum())
            A_l = maps_q[l].double()
            sse_cross = S3A.sse_gramm(A_l, G2m, B2m, sst2)
            sse_id2 = analysis[str(q)][str(l2)]["sse_id_full"]
            if sse_id2 > 0:
                rescue_cross = 1.0 - sse_cross / sse_id2
            else:
                rescue_cross = None    # вырожденный слой ℓ+1 — rescue не определён (не NaN)
            same = analysis[str(q)][str(l)]["rescue_disk"]
            key = f"q{q}_l{l}"
            d2["cells"][key] = {"cross_rescue": rescue_cross,
                                "same_rescue": float(same) if same is not None else None,
                                "ratio": (float(rescue_cross / same)
                                          if (rescue_cross is not None and same) else None),
                                "ok_le_0.5": (bool(rescue_cross <= 0.5 * same)
                                              if (rescue_cross is not None and same is not None) else None)}
            log(f"D2 {key}: cross_rescue={rescue_cross} same_rescue={same} "
                f"ratio={d2['cells'][key]['ratio']}")
        del HQq
    ART["derived"]["D2_wrong_layer"] = d2

    # --- D3 (head-input доля, offline только; TZ §3 Stage B D3, §12.3)
    d3 = {}
    for q in BITS_LIST:
        d3[f"q{q}"] = {
            "rescue_disk_24": analysis[str(q)]["24"]["rescue_disk"],
            "rescue_disk_24_se": analysis[str(q)]["24"]["rescue_disk_se"],
            "rel_gap_24": analysis[str(q)]["24"]["rel_gap"],
            "r2_loo_24": analysis[str(q)]["24"]["r2_loo"],
        }
    d3["legacy_b4_embedsQ_cross_machine"] = {
        "rescue_disk_24": layers3a["24"]["rescue_disk"],
        "note": "cross-machine наблюдение (embeds-QUANTIZED legacy-стор, TZ §12.4): не сопоставимо напрямую"}
    ART["derived"]["D3_head_input"] = d3
    log("D3: rescue_disk_24 по q + legacy b4 (cross-machine) — в артефакт")
    dump()


ART_B_HQ: dict = {}   # q → HQ tensor (держится внутри phase_B)


# ================================================================ Stage C (ТЗ §3)
def install_hook(m, l: int, A_l: torch.Tensor) -> list:
    """Pre-hook блока l: z_in' = z_in · A (строки = позиции; конвенция подгонки h@A машины
    SB3a — БЕЗ транспонирования, TZ §1 [R1-F3]). A_l — fp32 [D, D]."""
    def h(module, inputs):
        z = inputs[0]
        assert z.dim() == 3, f"hook: ожидал [B,T,D], получен {tuple(z.shape)}"
        out = (z.float() @ A_l).to(z.dtype)
        return (out,) + tuple(inputs[1:])
    return [m.model.layers[l].register_forward_pre_hook(h)]


def setup_card(card: str, m, qtargets, orig: dict, maps_by_q: dict) -> list:
    """Состояние карты: weights (fp | fake_quant q) + hooks (A_ℓ(q) | нет). Returns handles."""
    handles = []
    bits = None
    use_maps = False
    if card != "fp":
        bits = int(card[1])
        use_maps = card.endswith("c")
    with torch.no_grad():
        for n, p in qtargets:
            if bits is None:
                p.data.copy_(orig[n])
            else:
                p.data.copy_(E2.fake_quant(orig[n], bits, GROUP))
    if use_maps:
        if bits in maps_by_q:
            for l in INTERVENE_L:
                handles.extend(install_hook(m, l, maps_by_q[bits][l]))
        else:
            I = torch.eye(D, dtype=torch.float32)
            for l in INTERVENE_L:
                handles.extend(install_hook(m, l, I))
            log(f"NOTE: card {card} — identity-карты (нет файла maps) — смок-режим")
    return handles


def gen_item(m, tk, pids) -> tuple:
    ids = torch.tensor([pids])
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
    out_ids = out[0].tolist()
    full = tk.decode(out[0], skip_special_tokens=True)
    cont = tk.decode(out[0][len(pids):], skip_special_tokens=True)
    trunc = len(out_ids) - len(pids) >= MAX_NEW
    return full, cont, out_ids, trunc


def binom_p_ge(k: int, n: int) -> float:
    """Односторонняя p = P(X >= k), X~Bin(n, 0.5); точная (n <= 51)."""
    from math import comb
    return sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n)


def compute_verdicts(items: list, gens: dict) -> dict:
    """TZ §6 (пре-рег, r2 по P1-1): парные флипы W/L/T + односторонний binomial sign-test."""
    vd = {
        "rule": ("TZ §6: YES ⇔ W>L ∧ p_one_sided<=0.05; POSITIVE_INSIGNIFICANT ⇔ W>L ∧ p>0.05; "
                 "NO_GAIN ⇔ W==L; NEGATIVE ⇔ L>W; p = P(X>=W), X~Bin(T,0.5), односторонний "
                 "(конвенция VF r8 verdicts.rule). c_corr - c_raw = (W-L)/51 — один сдвиг, "
                 "не два независимых наблюдения."),
        "GEN_HELP": {}}
    for q in BITS_LIST:
        key_raw, key_corr = f"q{q}", f"q{q}c"
        if key_raw not in gens or key_corr not in gens:
            vd["GEN_HELP"][f"q{q}"] = {"verdict": "NOT_RUN",
                                        "note": "smoke: карты не выполнялись в этом режиме"}
            continue
        raw_c = {it["i"]: gens[key_raw][str(it["i"])]["correct"] for it in items}
        corr_c = {it["i"]: gens[key_corr][str(it["i"])]["correct"] for it in items}
        W_items = [it["i"] for it in items if corr_c[it["i"]] and not raw_c[it["i"]]]
        L_items = [it["i"] for it in items if raw_c[it["i"]] and not corr_c[it["i"]]]
        T = len(W_items) + len(L_items)
        p = binom_p_ge(len(W_items), T) if T > 0 else None
        if len(W_items) > len(L_items) and p is not None and p <= 0.05:
            label = "YES"
        elif len(W_items) > len(L_items):
            label = "POSITIVE_INSIGNIFICANT"
        elif len(W_items) == len(L_items):
            label = "NO_GAIN"
        else:
            label = "NEGATIVE"
        flips = {}
        for it in items:
            i = it["i"]
            if raw_c[i] != corr_c[i]:
                flips[str(i)] = {"gold": it["gold"],
                                 "raw_ans": gens[key_raw][str(i)]["ans"],
                                 "corr_ans": gens[key_corr][str(i)]["ans"],
                                 "direction": "W" if corr_c[i] else "L"}
        vd["GEN_HELP"][f"q{q}"] = {
            "W": len(W_items), "L": len(L_items), "T": T, "p_one_sided": p,
            "verdict": label, "W_items": W_items, "L_items": L_items, "flips": flips,
            "c_raw": sum(raw_c.values()) / len(items),
            "c_corr": sum(corr_c.values()) / len(items),
            "n_items": len(items)}
    return vd


def phase_C() -> None:
    tr_stage("load")
    mem_gate("C")
    # exec ТОЧНЫХ скоринг-функций (дословно VF r8: exec, не копия)
    NS6 = exec_fns(str(ROOT / "experiments/e16/vf_gen_r6_t4.py"),
                   {"fold", "answer_line", "extract", "score", "looped"},
                   {"ANCHOR", "NUM_RE"})
    score_x, looped_x = NS6["score"], NS6["looped"]
    NSP = exec_fns(str(ROOT / "experiments/e16/vf_bank4_profile.py"),
                   {"p1_answer"}, {"BOLD_RE", "THINK_RE", "PUNCT"})
    p1_answer = NSP["p1_answer"]
    log(f"SCORING_EXEC | r6: fold/answer_line/extract/score/looped + profile: p1_answer "
        f"(exec из исходников, shas в meta)")
    ART["meta"]["src_r6"] = "experiments/e16/vf_gen_r6_t4.py"
    ART["meta"]["src_r6_sha"] = sha256_file(ROOT / "experiments/e16/vf_gen_r6_t4.py")
    ART["meta"]["src_profile"] = "experiments/e16/vf_bank4_profile.py"
    ART["meta"]["src_profile_sha"] = sha256_file(ROOT / "experiments/e16/vf_bank4_profile.py")
    # G-P1 known-answer (9 случаев, ИЗМЕРЕННЫЕ — VF r8 session 13.12; TZ §3 Stage C)
    P1_CASES = [
        ("\n\n\n\n\n\n**Птица**\n\n(Птица летает, но не", "Птица"),
        ("\n\n\n\n\n\n**Урок**\n\n(Пояснение: В загадке упомина", "Урок"),
        ("\n\n\n\n\n\nСобаки лают, Никак не достанут.\n(", "Собаки"),
        (" 7\nВопрос: Сколько дней в неделе?", "7"),
        (" да\nВопрос: Снег белый: да", "да"),
        (" не день\nВопрос: Слово наоборот к «", "не"),
        ("6\nПояснение: ...", "6"),
        ("снежинка-льдинка кружит", "снежинка-льдинка"),
        ("", ""),
    ]
    n_p1 = 0
    for raw, exp in P1_CASES:
        got = p1_answer(raw)
        assert got == exp, f"G-P1 FAIL: p1_answer({raw[:30]!r})={got!r} ожидалось {exp!r}"
        n_p1 += 1
    ART["gates"]["G_P1_known_answer"] = {"ok": True, "n_cases": n_p1}
    log(f"G-P1 ok: {n_p1}/{len(P1_CASES)} known-answer")
    # G-ext: скоринг/loop known-answer (14 случаев, дословно VF r8)
    n_g = 0
    for cond, name in [
        (score_x("Ответ: 8", "8", "num") == (True, False), "G-ext num"),
        (score_x("Рассуждение.\nОтвет: Париж", "Париж", "str") == (True, False), "G-ext str"),
        (score_x("Рассуждение Ответ: 8", "8", "num") == (False, True), "G-ext F2 якорь не в начале строки"),
        (score_x("Думаю, восемь\nОтвет: восемь", "8", "num") == (False, False), "G-ext слово != число"),
        (score_x("Всё сложно", "8", "num") == (False, True), "G-ext F2 нет якоря"),
        (score_x("Ответ: -2", "-2", "num") == (True, False), "G-ext F3 знак"),
        (score_x("Ответ: -2", "2", "num") == (False, False), "G-ext F3 -2 != 2"),
        (score_x("Ответ: H2O", "h2o", "str") == (True, False), "G-ext F7 lower"),
        (score_x("Ответ: Лёд", "лёд", "str") == (True, False), "G-fold заглавная"),
        (score_x("Ответ: лед", "лёд", "str") == (True, False), "G-fold ans без ё"),
        (score_x("Ответ: лёд", "лед", "str") == (True, False), "G-fold gold без ё"),
        (looped_x("Это ответ.\nОтвет: тень") is False, "G-loop норма"),
        (looped_x("Ответ: Ответ: Ответ: Ответ: х") is True, "G-loop якорный спам"),
        (looped_x("Ход рассуждений.\n" + "Ответ: 56\n" * 10) is True, "G-loop строка-повтор"),
    ]:
        assert cond, name
        n_g += 1
    ART["gates"]["G_ext_scoring"] = {"ok": True, "n_cases": n_g}
    log(f"G-ext ok: {n_g} scoring/loop known-answer")
    # банк + sha-гейт
    if sha256_file(BANK) != BANK_SHA256:
        fatal(f"G-BANK: sha256 банка != {BANK_SHA256[:16]}…")
    bank = json.loads(BANK.read_text(encoding="utf-8"))
    items = bank["items"]
    if A.limit:
        items = items[:A.limit]
    for it in items:
        assert "prompt" in it and "gold" in it and "gtype" in it, f"схема банка неполная: {sorted(it.keys())}"
    ART["meta"]["bank_n"] = len(items)
    log(f"G-BANK ok: sha={BANK_SHA256[:16]}… n={len(items)}")
    # VF r8 артефакт (референс G3)
    vf8 = json.loads(VF8_ART.read_text(encoding="utf-8"))
    ART["meta"]["vf8_artifact_sha256"] = sha256_file(VF8_ART)
    # модель
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log(f"LOAD {MODEL}")
    tk = AutoTokenizer.from_pretrained(str(MODEL))
    m = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    mark_rss()
    qtargets = path_targets(m)
    orig = {n: p.detach().clone() for n, p in qtargets}
    log(f"ORIG_COPY | params={len(orig)} rss={rss():.2f}G")
    # карты Stage B (smoke/full — разные корни, как сторы Stage A)
    maps_root = Path("/tmp") if A.smoke else STORE_DIR
    maps_by_q = {}
    for q in BITS_LIST:
        mp = maps_root / f"maps_q{q}.pt"
        if mp.exists():
            maps_by_q[q] = {int(k): v.float() for k, v in
                            torch.load(str(mp), map_location="cpu", weights_only=True).items()}
        elif not A.smoke:
            fatal(f"Stage C: нет карт {mp} (сначала Stage B)")
    if A.smoke and not maps_by_q:
        ART["deviations"].append("smoke: qNc-карты = identity (нет maps-файлов) — "
                                 "проверка hook-pipeline, не карты Stage B")
    # токенизация prompt'ов один раз (DO gen)
    for it in items:
        it["_pids"] = tk(it["prompt"])["input_ids"]
    # F8-детерминизм (greedy, предмет items[0] дважды) — до карт
    f1c, f1t, f1i, _ = gen_item(m, tk, items[0]["_pids"])
    f2c, f2t, f2i, _ = gen_item(m, tk, items[0]["_pids"])
    f8 = (f1i == f2i)
    ART["gates"]["F8_determinism"] = {"ok": bool(f8), "item": items[0]["i"]}
    if not f8:
        fatal("F8: greedy не детерминирован — ран невалиден (правило VF r8)")
    log(f"F8 ok: item {items[0]['i']} двойная генерация идентична ({len(f1i)} ids)")
    gens: dict = {}
    rows: list = []

    def run_card(card: str) -> None:
        tr_stage(f"gen_{card}")
        handles = setup_card(card, m, qtargets, orig, maps_by_q)
        try:
            gens[card] = {}
            t_c = time.time()
            for k, it in enumerate(items):
                full, cont, out_ids, trunc = gen_item(m, tk, it["_pids"])
                p1a = p1_answer(cont)
                ok, ferr = score_x("Ответ: " + p1a, it["gold"], it["gtype"])
                lp = looped_x(full)
                correct = bool(ok)   # TZ §3 Stage C (правило VF r8.5): correct := ok
                i_s = str(it["i"])
                gens[card][i_s] = {"ans": p1a, "ok": bool(ok), "correct": correct,
                                   "trunc": bool(trunc), "loop": bool(lp),
                                   "ferr": bool(ferr), "ids": out_ids}
                rows.append({"i": it["i"], "card": card, "gold": it["gold"],
                             "gtype": it["gtype"], "ans": p1a, "ok": bool(ok),
                             "correct": correct, "trunc": bool(trunc), "loop": bool(lp)})
                if (k + 1) % 10 == 0:
                    log(f"CARD {card} | {k + 1}/{len(items)} {time.time() - t_c:.0f}s "
                        f"rss={rss():.2f}G")
            n_ok = sum(1 for x in gens[card].values() if x["correct"])
            n_tr = sum(1 for x in gens[card].values() if x["trunc"])
            n_lp = sum(1 for x in gens[card].values() if x["loop"])
            ART["generation"][card] = {"correct": n_ok, "c": n_ok / len(items),
                                       "trunc": n_tr, "loop": n_lp, "n": len(items)}
            log(f"CARD_DONE {card} | correct={n_ok}/{len(items)} trunc={n_tr} loop={n_lp} "
                f"{time.time() - t_c:.0f}s peak_rss={rss():.2f}G")
            dump()
        finally:
            for h in handles:
                h.remove()

    cards_to_run = ("fp", "q2", "q2c") if A.smoke else CARDS
    for card in cards_to_run:
        if time.time() - _t0 > BUDGET_TOTAL_S:
            ART["meta"]["status"] = "interrupted"
            ART["deviations"].append(f"budget: BUDGET_TOTAL_S превышен на карте {card}")
            dump()
            return
        run_card(card)

    # G3 (TZ §4): fp-карта = 51/51 correct И per-item ответы == VF r8 fp-ответов
    vf8_fp = vf8["gens"]["fp"]
    n_ok_fp = ART["generation"]["fp"]["correct"]
    mismatch = []
    for it in items:
        i_s = str(it["i"])
        ref = vf8_fp.get(i_s, {}).get("ans")
        got = gens["fp"][i_s]["ans"]
        if ref != got:
            mismatch.append({"i": it["i"], "vf8": ref, "got": got})
    g3_full = (n_ok_fp == len(items)) and not mismatch
    g3 = {"n_correct": n_ok_fp, "n_items": len(items), "per_item_mismatch": mismatch,
          "ok": bool(g3_full),
          "detail": ("51/51 correct + per-item ans == VF r8 fp (полный режим)"
                     if not A.smoke else "smoke: частичная G3 (подмножество предметов)")}
    ART["gates"]["G3_g_fp_card"] = g3
    if not A.smoke and not g3_full:
        fatal("G3 FAIL: fp-карта не воспроизвела VF r8 fp-эталон — генерационная машина "
              "сломана (см. gates.G3)")
    log(f"G3 {'ok' if g3_full else 'PARTIAL(smoke)'}: fp correct={n_ok_fp}/{len(items)} "
        f"mismatch={len(mismatch)}")

    # G5 (TZ §4): identity-карты (hooks A=I, блоки 1..23) ⇒ token-в-token == raw q2
    if "q2" in gens:
        tr_stage("gen_q2_id")
        with torch.no_grad():
            for n, p in qtargets:
                p.data.copy_(E2.fake_quant(orig[n], 2, GROUP))
        I = torch.eye(D, dtype=torch.float32)
        handles = []
        for l in INTERVENE_L:
            handles.extend(install_hook(m, l, I))
        n_mismatch = 0
        t_g5 = time.time()
        try:
            for it in items:
                _, _, out_ids, _ = gen_item(m, tk, it["_pids"])
                ref_ids = gens["q2"][str(it["i"])]["ids"]
                if out_ids != ref_ids:
                    n_mismatch += 1
                    log(f"G5 MISMATCH item {it['i']}: {len(out_ids)} vs {len(ref_ids)} ids")
        finally:
            for h in handles:
                h.remove()
        g5 = {"n_items": len(items), "n_mismatch": n_mismatch, "ok": n_mismatch == 0,
              "detail": "q2-веса + A=I hooks (блоки 1..23): token-в-token == raw q2"}
        ART["gates"]["G5_g_identity"] = g5
        log(f"G5 {'ok' if n_mismatch == 0 else 'FAIL'}: mismatch={n_mismatch}/{len(items)} "
            f"{time.time() - t_g5:.0f}s")
        if n_mismatch:
            fatal("G5 FAIL: identity-карты не дали token-идентичной генерации (см. gates.G5)")

    # вердикты (TZ §6)
    ART["verdicts"] = compute_verdicts(items, gens)
    ART["rows"] = rows
    for q in BITS_LIST:
        v = ART["verdicts"]["GEN_HELP"][f"q{q}"]
        if v.get("verdict") == "NOT_RUN":
            log(f"VERDICT q={q}: NOT_RUN (smoke)")
            continue
        log(f"VERDICT q={q}: {v['verdict']} W={v['W']} L={v['L']} T={v['T']} "
            f"p={v['p_one_sided']} c_raw={v['c_raw']:.4f} c_corr={v['c_corr']:.4f}")
    dump()


# ================================================================ main
def main() -> int:
    global _LOGF
    (ROOT / LOG_REL).parent.mkdir(parents=True, exist_ok=True)
    _LOGF = open(ROOT / LOG_REL, "w", encoding="utf-8")
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(SEED)
    log(f"SB7 qcorr start | stage={A.stage} smoke={A.smoke} limit={A.limit} "
        f"limit_docs={A.limit_docs} threads={TORCH_THREADS}")
    log(f"meta: script_sha={SCRIPT_SHA[:16]}… git={GIT_COMMIT} tz_sha={TZ_SHA_AT_LAUNCH[:16]}… "
        f"machine={MACHINE} subrev={MACHINE_SUBREV[:60]}…")
    trackio_init()
    known_answer_gates()          # G8 + G7 (до данных, до первого кванта; TZ §4)
    if A.stage in ("all", "A"):
        for q in BITS_LIST:
            extract_q(q)
    if A.stage in ("all", "B"):
        phase_B()
    if A.stage in ("all", "C"):
        phase_C()
    # p.10: status не перезаписывать, если phase_C пометил ран interrupted (budget)
    if ART["meta"].get("status") != "interrupted":
        ART["meta"]["status"] = "ok"
    dump()
    if TIO is not None:
        try:
            TIO.log({"t": round(time.time() - _t0, 1), "stage": "finish", "status": "ok"},
                    step=round(time.time() - _t0, 1))
            TIO.finish()
        except Exception:
            pass
    log(MARKER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
