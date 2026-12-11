#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Designed-гейты r6b (AGENTS 11d): известный ответ, ДО любых чисел, падать обязаны ДО прогона.
Отдельный прогон: python3 experiments/e16/test_vf_r6b_gates.py"""
import sys
import types
import torch

sys.argv = ['vf_gen_r6b_lfm3_t4.py']   # модуль парсит argv при импорте
sys.path.insert(0, 'experiments/e16')
import vf_gen_r6b_lfm3_t4 as M

n = 0
# G-B0: remap нейтрализован / no-op / копия
c = M.patch_layer_types(types.SimpleNamespace(layer_types=['linear_attention']), {'layer_types': ['conv', 'conv']})
assert c.layer_types == ['conv', 'conv'], 'B0 remap'; n += 1
c2 = M.patch_layer_types(types.SimpleNamespace(), {'x': 1})
assert getattr(c2, 'layer_types', None) is None, 'B0 noop'; n += 1
raw = ['conv', 'linear_attention']
c3 = M.patch_layer_types(types.SimpleNamespace(), {'layer_types': raw})
assert c3.layer_types == raw and c3.layer_types is not raw, 'B0 список-копия'; n += 1

# G-EMBED: quant_targets name-agnostic — найден нестандартно именованный embed; нет embed -> FATAL
mod = torch.nn.Module()
mod.pre = torch.nn.Linear(4, 4)                      # weight numel=16
mod.tied = torch.nn.Linear(4, 4)
mod.tied.weight = mod.pre.weight                     # tie: data_ptr дубль -> dedup
embm = torch.nn.Embedding(5, 4)
class Wrap(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.blocks = torch.nn.ModuleList([mod])
        s.lm_embeddings = embm                       # нестандартное имя ('...embed_tokens.weight' нет)
w = Wrap()
tg = dict(M.quant_targets(w))
assert any(k.endswith('weight') and k != 'blocks.0.pre.weight' for k in tg), 'embed не добавлен: %s' % list(tg)
n += 1
assert sum(1 for k in tg if k.startswith('blocks.0.tied')) == 0, 'tied weight должен дедуплицироваться'
n += 1

class NoEmb(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.l = torch.nn.Linear(4, 4)
try:
    M.quant_targets(NoEmb())
    raise SystemExit('FATAL TEST: отсутствие embed обязано было упасть (B-1c)')
except AssertionError:
    n += 1

# G-FQ: уровни/монотонность уже в статике скрипта — прогон штатного реестра:
n_g = M.run_static_gates()
assert n_g >= 29, f'штатный реестр гейтов не догружен: {n_g}'
print(f'R6B_DESIGN_GATES_OK | свои {n} + реестр {n_g}')
