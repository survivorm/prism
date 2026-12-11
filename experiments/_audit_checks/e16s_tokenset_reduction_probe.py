"""Сверка ПРОИЗВОДНЫХ чисел token_set (‖ΔW[K]‖_F, ρ) и стиля редукции с объявленными в ТЗ.

Зачем: ‖ΔW[token_set]‖_F = 13.9553 — это доза N1/N2 и порог G15b с допуском 1e-9, но в ТЗ она записана
как «13.955310» (6 значащих после точки), а fsum-fp64 по опубликованному тензору даёт другое 6-е число.
Разные редукции (fp16 norm, fp32 sum, fp64 sum, fsum) дают РАЗНЫЕ значения с разрывом до 1e-2 — это тот же
класс, что AGENTS п.1 «одинаковая статистика на обеих сторонах сравнения».

Артефакт: results/E16s/tokenset_reduction_probe_r4.json.
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

SNAP = ROOT / 'results' / 'exp16_deltas' / 'exp16_dW_snapshots.pt'
FINAL = ROOT / 'results' / 'exp16_lm_head_final.pt'


def main():
    d = torch.load(SNAP, map_location='cpu', weights_only=False)
    K = list(d['token_set'])
    W = torch.load(FINAL, map_location='cpu', weights_only=False)['delta_W'].double()
    sub = W[K]
    full_fp64 = math.sqrt(float((W * W).sum()))
    k_fp64 = math.sqrt(float((sub * sub).sum()))
    k_fp32 = math.sqrt(float((W[K].float() ** 2).sum()))
    k_fp16 = float(torch.load(FINAL, map_location='cpu', weights_only=False)['delta_W'][K].norm())
    k_fsum = math.sqrt(math.fsum(float(x) for x in (sub * sub).flatten()))      # fsum по КВАДРАТАМ
    k_fsum_values = math.sqrt(math.fsum(float(x) for x in sub.flatten()))       # буквально «fsum значений»
    rng = torch.Generator().manual_seed(0)
    rand = torch.randperm(W.shape[0], generator=rng)[:256]
    neg = W[rand]
    out = {
        'probe': 'tokenset_reduction', 'snapshot': str(SNAP.relative_to(ROOT)),
        'final': str(FINAL.relative_to(ROOT)), 'K': len(K), 'K_unique': len(set(K)),
        'K_min': min(K), 'K_max': max(K), 'V': int(W.shape[0]),
        'd_star_fp64': full_fp64,
        'row_norm': {'fp64': k_fp64, 'fp32_sum': k_fp32, 'fp16_norm': k_fp16,
                     'fsum_of_squares': k_fsum,
                     'fsum_literal_of_values_WRONG': k_fsum_values},
        'rho_fp64': k_fp64 ** 2 / full_fp64 ** 2,
        'designed_negative_random_256': {
            'row_norm': math.sqrt(float((neg * neg).sum())),
            'rho': float((neg * neg).sum()) / (full_fp64 ** 2)},
        'tz_constant': 13.955310,
        'tz_constant_rel_err_vs_fp64': abs(13.955310 / k_fp64 - 1.0),
        'g15b_tolerance': 1e-9,
        'g15b_hardcoded_constant_passes': abs(13.955310 / k_fp64 - 1.0) <= 1e-9,
    }
    path = ROOT / 'results' / 'E16s' / 'tokenset_reduction_probe_r4.json'
    dump_json_atomic(out, path)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\nartifact: {path.relative_to(ROOT)}")


if __name__ == '__main__':
    main()
