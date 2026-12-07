#!/usr/bin/env python
"""Одностраничный дамп: rms(forward vs store) по ВСЕМ 25 слоям, на 1 доке.

Зачем: r5-preflight гейтит только l∈{3,11,23}(A_TRIO)+{4,12,20}(GDN_TRIO) — т.е. минимум
после 3 первых блоков. Утверждение «расхождение рождается в GDN-слоях 0–2» было индукцией,
не замером. Этот дамп меряет все 25 слоёв сразу: l=0 = вход (embed), значит l=0 обязан
совпасть со стором на уровне fp16-хранения на ЛЮБОМ устройстве; где именно остаток
отделяется от этого пола — и есть ответ.

Совпадение с preflight: та же загрузка модели, что у машины (X._load_q_model: fp32 на CPU,
quantize_model_ на CPU, перенос на DEV, пин quant_fp), тот же forward (S3.fwd_hs:
use_cache=False, attention_mask=ones), те же доки (build_docs).
Замер device-agnostичен: DEV берётся из SB5_DEV.
"""
import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e16s_sb5 as X
import e16s_sb3a_layers as S3
import e16s_sb2_sweep as M
import torch

DEV = X.DEV
st = X._load_store()
tok = X.build_tokenizer()
docs, lens, _ = X.build_docs(tok, 1)
mQ, q = X._load_q_model("(layer_dump)")   # R6 minor-1: ровно та же конструкция, что у машины:
# квант на CPU -> .to(DEV) + пин quant_fp; иначе при SB5_DEV=cuda forward падал бы
# (CPU-веса vs CUDA-вход) и T4-профиль «~4% по слоям» этим скриптом нельзя было бы воспроизвести
core = mQ.model

hooks = {}
for l in range(25):
    def mk(ll):
        def h(module, inputs):
            hooks[ll] = inputs[0][0, M.ROWMIN:].float().detach().clone()
        return h
    # у слоя 25-го (final norm) нет pre-hook входа в layers — вход l берём как pre-hook layers[l]
    if l < len(core.layers):
        core.layers[l].register_forward_pre_hook(mk(l))
with torch.no_grad():
    S3.fwd_hs(mQ, docs[0].to(DEV))

npos = hooks[0].shape[0]
print(f"DEV={DEV} npos={npos} lens={lens} layers_model={len(core.layers)}")
print(f"{'l':>3} {'rms(forward)':>13} {'rms(store)':>12} {'resid':>11} {'resid/rms_store':>16}")
rows = []
for l in range(len(core.layers)):
    cat = hooks[l]
    sl = st["h_Q"][l, :cat.shape[0]].float().to(DEV)
    resid = float((cat - sl).pow(2).mean().sqrt())
    scale = float(sl.pow(2).mean().sqrt())
    rows.append((l, resid / scale if scale else float("nan")))
    print(f"{l:>3} {float(cat.pow(2).mean().sqrt()):>13.4e} {scale:>12.4e} {resid:>11.3e} "
          f"{(resid / scale if scale else float('nan')):>16.3e}")
lt = X.json.loads((X.MODEL / "config.json").read_text(encoding="utf-8"))
tc = lt.get("text_config", lt)
print("layer_types:", tc.get("layer_types"))
print("SB5_LAYER_DUMP_DONE", {l: f"{r:.3e}" for l, r in rows})
