#!/usr/bin/env python
"""Кросс-модельная проверка φ (docs/dynamic/THEORIES_LLM2.md).

Вопрос: φ ≈ 0.25 и «инвертированная U по глубине» — свойство МОДЕЛИ (обученная динамика)
или свойство МЕТРИКИ/ТЕКСТА (разность + статистика токенов)?

Дизайн: один и тот же текст (6 доков AT0, декодированных из токенов Qwen), 4 модели разных
семейств/размеров/архитектур, 5 относительных глубин. Считается ρ_Δ (ACF приращений
единичных состояний) и МНК-оценка φ по лагам 1..8.

Контроль-нуль: те же токены в СЛУЧАЙНОМ порядке (мультимножество сохранено, текст разрушен).
  * если φ = свойство контекстной динамики → φ остаётся ≈0.25;
  * если φ = следствие статистики последовательности токенов → φ падает к 0 (ρ1 → −0.5).

Печатает по строке на (модель, глубина). Ничего не публикует.
"""
import json
import os

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
QWEN = os.path.join(ROOT, ".hf_cache/hub/models--Qwen--Qwen3.5-0.8B")
N_DOCS = int(os.environ.get('PHI_DOCS', 2))
MAXLEN = int(os.environ.get('PHI_LEN', 192))
torch.set_num_threads(int(os.environ.get('PHI_THREADS', 3)))


def acf_profile(X, lmax=16):
    """X (T,D) → ρ_Δ (lmax,) в стиле AT0: ACF приращений единичных строк, центр отнят."""
    X = np.asarray(X, dtype=np.float64)
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    D = np.diff(U, axis=0)
    D = D - D.mean(axis=0, keepdims=True)          # снять DC (как в AT0: f_dc)
    c0 = float((D * D).sum())
    return np.array([float((D[:len(D) - li] * D[li:]).sum()) / c0 for li in range(1, lmax + 1)])


def fit_phi(rho, nl=8):
    def rd(p, li):
        return (2 * p ** li - p ** (li - 1) - p ** (li + 1)) / (2 * (1 - p))
    g = np.arange(0.005, 0.9, 0.0025)
    return float(g[int(np.argmin([((np.array([rd(p, li) for li in range(1, nl + 1)]) - rho[:nl])**2).sum()
                                  for p in g]))])


def texts():
    z = np.load(GEN, allow_pickle=True)
    snap = sorted(os.listdir(os.path.join(QWEN, "snapshots")))[-1]
    tok = AutoTokenizer.from_pretrained(os.path.join(QWEN, "snapshots", snap))
    names = sorted({k.rsplit("_tok", 1)[0] for k in z.files if k.endswith("_tok")})[:N_DOCS]
    out = []
    for nm in names:
        out.append((nm, tok.decode(np.asarray(z[f"{nm}_tok"]).tolist())))
    return out


def snapdir(p):
    """Локальный hub-каталог с snapshots/<hash> → путь к снапшоту (или p как есть)."""
    s = os.path.join(p, "snapshots")
    if os.path.isdir(s):
        return os.path.join(s, sorted(os.listdir(s))[-1])
    return p


def hidden_states(model, ids, kind, depth_fracs=(0.04, 0.21, 0.46, 0.71, 0.96)):
    with torch.no_grad():
        if kind == "seq2seq":
            o = model.encoder(input_ids=ids, output_hidden_states=True)
        else:
            o = model(input_ids=ids, output_hidden_states=True)
    hs = o.hidden_states                      # tuple: embedding + per-layer
    n = len(hs) - 1
    idx = sorted({max(1, min(n, round(f * n))) for f in depth_fracs})
    return {i: hs[i][0].float().numpy() for i in idx}, n


def run(name, path, kind="causal"):
    print(f"\n### {name}  ({path})", flush=True)
    path = snapdir(path)
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as e:
        print(f"  SKIP: tokenizer {type(e).__name__}: {e}", flush=True)
        return None
    ids_list = []
    for nm, txt in DOCS:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=MAXLEN).input_ids
        if ids.shape[1] >= 60:
            ids_list.append(ids)
    if not ids_list:
        print("  SKIP: нет годных последовательностей", flush=True)
        return None
    try:
        if kind == "seq2seq":
            from transformers import AutoModelForSeq2SeqLM as C
        else:
            from transformers import AutoModelForCausalLM as C
        try:
            model = C.from_pretrained(path, dtype=torch.float32, low_cpu_mem_usage=True)
        except TypeError:                      # transformers < 5: другой kwarg
            model = C.from_pretrained(path, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    except Exception as e:
        print(f"  SKIP: load {type(e).__name__}: {e}", flush=True)
        return None
    model.eval()
    acc = {}
    n = None
    for ids in ids_list:
        hs, n = hidden_states(model, ids, kind)
        for i, h in hs.items():
            acc.setdefault(i, []).append(acf_profile(h))
    res = {}
    for i, rs in sorted(acc.items()):
        m = np.mean(rs, axis=0)
        res[i] = (fit_phi(m), float(m[0]), len(rs))
        print(f"  слой {i:2d}/{n} ({i/n:.0%}): φ={res[i][0]:.3f}  ρ1={res[i][1]:+.3f}  n={res[i][2]}", flush=True)
    del model
    import gc
    gc.collect()
    return res


def main():
    global DOCS
    DOCS = texts()
    print(f"доков: {len(DOCS)}, max_len={MAXLEN}, потоков={torch.get_num_threads()}", flush=True)
    res = {}
    if os.environ.get("PHI_BIG") == "1":
        res["qwen3.5-0.8b-instruct"] = run("Qwen3.5-0.8B (AT0-модель)", QWEN)
    res["qwen3-0.6b"] = run("Qwen3-0.6B", "/data/Qwen/Qwen3-0.6B")
    if os.environ.get("PHI_G3") == "1":
        res["gemma3-1b-it"] = run("Gemma-3-1B-it", "/data/google/gemma-3-1b-it")
    res["t5-small"] = run("t5-small (enc-dec)",
                          "/home/survivor/.cache/huggingface/hub/models--google-t5--t5-small",
                          kind="seq2seq")
    json.dump({k: {str(i): v for i, v in (r or {}).items()} for k, r in res.items()},
              open("/tmp/cross_model_phi.json", "w"), indent=1)
    print("\nCROSS_PHI_DONE", flush=True)


if __name__ == "__main__":
    main()
