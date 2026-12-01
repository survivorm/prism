#!/usr/bin/env python
"""S11 v3 r3: model-free структура пар (doc, d) для пула n16 (gpt2 BPE).

Структура детерминирована пулом (sha) и токенизатором gpt2 — не зависит от модели.
ТЗ §5: MC mde_global использует структуру main (10 доков, 6..15); per-d суммы
заморожены в ТЗ (NPAIR_MAIN = {1:5, 2:7, 4:6, 8:5, 16:4, 32:2}) и assert-проверяются.
"""
import hashlib
import json
from collections import defaultdict

TGRID = (128, 224, 320)
DGRID = (1, 2, 4, 8, 16, 32)
WIN = 32
POOL_REL = "data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json"
POOL_SHA = "251ea70a8c6925a21f50aba141a28d8e4a53c10fa019810119b2b0ce176692ca"
NPAIR_MAIN = {1: 5, 2: 7, 4: 6, 8: 5, 16: 4, 32: 2}
MAIN_DOCS = (6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
PILOT_DOCS = (0, 1, 2, 3)


def load_pool(repo_root):
    path = f"{repo_root}/{POOL_REL}"
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if h != POOL_SHA:
        raise SystemExit(f"G8: pool sha mismatch: {h} != {POOL_SHA}")
    return json.load(open(path))["texts"]


def compute_structure(texts, doc_idxs):
    """model-free: (units [(doc,d) с парой], per_d counts, T_list)."""
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("gpt2")
    arms = defaultdict(dict)  # (doc, d) -> {"high": n_t, "low": n_t}
    T_list = {}
    for i in doc_idxs:
        ids = tk(texts[i], add_special_tokens=False)["input_ids"]
        T = len(ids)
        T_list[i] = T
        for t in TGRID:
            if t + 1 >= T:
                continue
            for d in DGRID:
                j = t + 1 - d
                if j < 0:
                    continue
                tok = ids[j]
                r = sum(1 for k in range(max(0, t - WIN), t + 1) if k != j and ids[k] == tok)
                w = "high" if r >= 1 else "low"
                arms[(i, d)][w] = arms[(i, d)].get(w, 0) + 1
    units = [(doc, d) for (doc, d), a in sorted(arms.items()) if "high" in a and "low" in a]
    per_d = {d: sum(1 for u in units if u[1] == d) for d in DGRID}
    return units, per_d, T_list


if __name__ == "__main__":
    import os
    repo_root = os.environ.get("PRISM_ROOT", os.getcwd())
    texts = load_pool(repo_root)
    units_main, per_d_main, T_main = compute_structure(texts, list(MAIN_DOCS))
    units_pilot, per_d_pilot, T_pilot = compute_structure(texts, list(PILOT_DOCS))
    print("main units:", units_main)
    print("main per-d:", per_d_main)
    print("pilot units:", units_pilot)
    print("pilot per-d:", per_d_pilot)
    print("T main:", [T_main[i] for i in MAIN_DOCS])
    print("T pilot:", [T_pilot[i] for i in PILOT_DOCS])
    assert per_d_main == NPAIR_MAIN, f"n_pair main != замороженного ТЗ: {per_d_main} != {NPAIR_MAIN}"
    print("STRUCTURE_OK")
