"""Исполнимость ПРЕДПИСАННОЙ конструкции N2 (§5 ТЗ r4) и выполнимость гейта G15b (§6).

ТЗ объявляет: support(u) = token_set (256 строк), ‖u‖₂ = 1 на них, v = d_K · mean_row(W[K])/‖mean_row‖₂
где d_K = ‖ΔW[token_set]‖_F, знак ⟨u, 1_K⟩ > 0, сборка в fp64; гейт G15b требует
|row_norm/‖ΔW[K]‖_F − 1| ≤ 1e-9 в fp64 (и утверждает, что fp32-сборка даёт 1.3e-9, т.е. гейт невыполним).

Проверяем арифметику ранга-1 без материализации [V,D] (как требует G16: чанки по V), на синтетике
правильной формы (V=248320, D=1024, K=256) и на РЕАЛЬНЫХ числах: ‖ΔW[K]‖_F = 13.955310 берётся из
docs/dynamic/E16S_TZ_CLAIMS_PROBE.md §1, rows K — из пина токенов, если он есть на диске.
Артефакт: results/E16s/n2_construction_probe_r4.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

V, D, K = 248_320, 1024, 256
D_K = 13.955310          # ‖ΔW[token_set]‖_F, docs/dynamic/E16S_TZ_CLAIMS_PROBE.md §1
D_STAR = 161.85190737449375


def build(dtype, seed=42):
    """u (support первые K строк) и v по формуле §5; возвращает u, v, m."""
    rng = np.random.default_rng(seed)
    u = np.zeros(V, dtype=dtype)
    u[:K] = rng.standard_normal(K).astype(dtype)
    if float(np.sum(u[:K], dtype=np.float64)) <= 0:      # знак: ⟨u, 1_K⟩ > 0 (не ⟨u, mean_row⟩)
        u[:K] = -u[:K]
    u[:K] /= np.linalg.norm(u[:K].astype(np.float64)).astype(dtype)
    m = rng.standard_normal(D).astype(dtype)             # заглушка mean_row(W[K]); его роль — только ‖·‖
    v = (dtype(D_K) * m / np.linalg.norm(m.astype(np.float64)).astype(dtype)).astype(dtype)
    return u, v, m


def norms_rank1(u, v, chunk=8192):
    """‖u vᵀ‖_F и ‖(u vᵀ)[K]‖_F по чанкам (без [V,D]) — как предписано G16."""
    v2 = float(np.dot(v.astype(np.float64), v.astype(np.float64)))
    full_sq = 0.0
    for s in range(0, V, chunk):
        uc = u[s:s + chunk].astype(np.float64)
        full_sq += float(np.dot(uc, uc)) * v2
    uK = u[:K].astype(np.float64)
    row_sq = float(np.dot(uK, uK)) * v2
    return float(np.sqrt(full_sq)), float(np.sqrt(row_sq))


def main():
    out = {'probe': 'n2_construction', 'tz': 'docs/dynamic/TZ_E16s.md §5 N2 + §6 G15b',
           'unit': 'relative error of rank-1 norm identity, chunked over V (no [V,D] materialization)',
           'shape': {'V': V, 'D': D, 'K': K}, 'd_K': D_K, 'd_star': D_STAR, 'seed': 42}
    for name, dt in (('fp64', np.float64), ('fp32', np.float32)):
        u, v, m = build(dt)
        full, row = norms_rank1(u, v)
        out[name] = {
            'full_norm': full, 'row_norm': row,
            'gate_g15b_rel_err': abs(row / D_K - 1.0),
            'full_vs_row_rel': abs(full / row - 1.0),
            'gate_1e-9_passes': abs(row / D_K - 1.0) <= 1e-9,
            'sign_inner_1K': float(np.sum(u[:K].astype(np.float64))),
            'support_nonzero_outside_K': int(np.count_nonzero(u[K:])),
        }
    # что даёт НЕсогласованная доза: ‖v‖ = d* при support = K, и плотный u с ‖u‖ = 1 по всем V
    u, v, m = build(np.float64)
    out['row_matched_vs_real'] = {
        'gt1_factor_if_v_norm_is_d_star': D_STAR / D_K,
        'dense_u_row_norm': D_STAR * float(np.sqrt(K / V)),
        'dense_u_ratio_to_real': D_STAR * float(np.sqrt(K / V)) / D_K,
    }
    path = ROOT / 'results' / 'E16s' / 'n2_construction_probe_r4.json'
    dump_json_atomic(out, path)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    ok = out['fp64']['gate_1e-9_passes'] and out['fp64']['support_nonzero_outside_K'] == 0
    print(f"\nfp64 G15b passes: {ok}; fp32 passes: {out['fp32']['gate_1e-9_passes']} "
          f"(rel={out['fp32']['gate_g15b_rel_err']:.3e})")
    print(f"artifact: {path.relative_to(ROOT)}")


if __name__ == '__main__':
    main()
