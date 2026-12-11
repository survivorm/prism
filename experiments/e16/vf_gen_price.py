#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF r4: ЗАМЕР ЦЕНЫ генерации (дёшево, до полного прогона).
2 предмета x greedy 128 токенов fp32 CPU -> sec/item; от этого цена полного
прогона (80 x 4 карты). Замер цены НЕ результат: числа не идут в доки (п.14).
Запуск через run_one.sh не обязателен (RSS ~5G, machine free проверена), но
одна CPU-задача за раз (ревьюеры read-only, не CPU-прогоны)."""
import time, torch, json, sys

MP = '/data/Qwen/Qwen3.5-0.8B'
sys.path.insert(0, 'experiments')

from transformers import AutoTokenizer, AutoModelForCausalLM

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MP)
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32).eval()
print('@@LINE load | %.1f s' % (time.time() - t0), flush=True)

SUFFIX = ("Solve step by step. Put the final answer on the LAST line exactly in the "
          "format: Answer: <answer>")
items = [
    "What is 17 + 25? " + SUFFIX,
    "In Python, what does 5 // 2 evaluate to? " + SUFFIX,
]
tt = time.time()
for q in items:
    ids = tok(q, add_special_tokens=False)['input_ids']
    t1 = time.time()
    out = m.generate(torch.tensor([ids]), max_new_tokens=128, do_sample=False)
    dt = time.time() - t1
    txt = tok.decode(out[0], skip_special_tokens=True)
    nt = len(out[0]) - len(ids)
    print('@@LINE gen | %.1f s, %d new tokens | last: %r' % (dt, nt, txt[-80:]), flush=True)
print('@@LINE price | %.1f s/item (2 items, max 128 tokens)' % ((time.time() - tt) / 2), flush=True)
print('GEN_PRICE_DONE', flush=True)
