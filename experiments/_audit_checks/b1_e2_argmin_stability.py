#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED B1 — E-2: argmin-стабильность (self-bridge, disk-only reanalysis).

TZ: docs/dynamic/TZ_STRAYED_B1.md (v1.1 — TZ-ревью REVISE: MAJOR-1/2,
MINOR-1..4, NIT-2 применены). Runbook: docs/dynamic/STRAYED_RUNBOOK.md,
задача B1 (№20).

Что делает (CPU, ТОЛЬКО чтение jcache + E из HF-кэша — без forward):
  - K-свип {8,32,64,128} (первые K строк U128, uniform-веса) по 5 якорным
    слоям {6,12,18,22,23} и 4 кандидатам (l_b ≠ l_a):
      g(l_a→l_b) = jacobian_gap(J_a, J_b, E, E, uniform) =
      1 − mean_k cos(row_k(J_a @ P), row_k(J_b)),  P = EᵀE·pinv(EᵀE);
  - argmin-агрегация (TZ v1.1): базовый argmin(K, l_a) = argmin_l_b
    среднего gap по 4096 позициям (tie-break: порядок слоёв 6<12<18<22<23);
  - bootstrap по документам (32 юнита = 4 домена × 8 доков, B=2000, seed 0,
    перцентили 2.5/97.5): stability(K, l_a) = P(argmin_ресэмпл = argmin_base);
  - flip_rate(K=8→K=64) per-позиционно (доля позиций, где argmin переехал);
  - min-vs-floor в ЕДИНЫХ единицах (bridge): bridge_min = 1 − min_l_b
    mean_gap vs S1 floor.L[l_a].same_doc.bridge_median (uniform-арм);
  - cross-check с официальной jacobian_gap (torch) на 8 пар (|diff| < 1e-5,
    иначе STOP) — как в S1. «mine» — ТО ЖЕ fp32-цепочка, что у официальной
    ((J@Eᵀ)@E)@Ginv, Ginv = _inverse_gramian(E) (fp32, тот же диск-кэш);
    единственное различие под проверкой — косинус (numpy num/den против
    F.cosine_similarity). fp64-проектор P (ядро B1) в cross-check не
    участвует: fp64-vs-fp32 pinv на почти-ортогональных парах даёт ~1.4e-5
    (замерено r1: p=1259 L23→L6) — разница прецизионного класса, не формулы.

Store не перепускается: jcache, S1/S1B-артефакты — только чтение.

Запуск (только через ./run_one.sh + trackio, TZ §4):
  ./run_one.sh b1_e2_argmin "python3 experiments/trackio_run.py \
    e2_argmin_stability_r1 --rev r1 --seed 0 --device cpu --model 0.8B \
    -- .venv/bin/python experiments/_audit_checks/b1_e2_argmin_stability.py"
Артефакт: results/e2_argmin_stability.json (machine e2_argmin_stability r4).
Сводка:   docs/dynamic/STRAYED_B1_RESULT.md (маркер B1_DONE).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'tools') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
if os.path.join(ROOT) not in sys.path:
    sys.path.insert(0, ROOT)

from artifact_io import dump_json_atomic  # noqa: E402
from prism.model.bridge import jacobian_gap  # noqa: E402
from prism.model.bridge import _inverse_gramian  # noqa: E402  (официальный fp32 кэш)

LAYERS = [6, 12, 18, 22, 23]
K_SWEEP = [8, 32, 64, 128]
CACHE_T = '/data/prism_kernels/exp27b/results/exp27b_jcache_L{L}.pt'
MODEL_DIR = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B'
S1_ARTIFACT = os.path.join(ROOT, 'results', '_audit_checks',
                           's1_self_bridge.json')
S1B_ARTIFACT = os.path.join(ROOT, 'results', '_audit_checks',
                            's1b_weight_path.json')
OUT = os.path.join(ROOT, 'results', 'e2_argmin_stability.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_B1_RESULT.md')

MACHINE = 'e2_argmin_stability'
MACHINE_SUBREV = 'r4'  # r1 — 2 краха; r2 — verdict-баги (n_floor=len, а не
                        # Trues; f-string с литеральными скобками); r3 — фиксы
                        # отчёта; r4 — вычищен мёртвый код (datetime-импорт,
                        # pos_t — артефакт-ревью B1, AGENTS п.9), числа
                        # пер-слоев бит-идентичны r2/r3
SEED = 0
N_BOOT = 2000
N_CROSSCHECK = 8
N_DOCS = 8
N_T = 128


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def _load_embedding() -> torch.Tensor:
    """E (V=248320, D=1024) из HF-кэша 0.8B (safetensors) — дословно S1."""
    from safetensors.torch import load_file
    shards = sorted(MODEL_DIR.glob('snapshots/*/model*.safetensors'))
    assert shards, f'нет safetensors в {MODEL_DIR}'
    for sh in shards:
        sd = load_file(str(sh), device='cpu')
        for k in sd:
            if 'embed_tokens.weight' in k:
                return sd[k].float()
    raise RuntimeError('embed_tokens.weight не найден')


def _projector(E: torch.Tensor) -> tuple[torch.Tensor, float]:
    """P = (EᵀE)·pinv(EᵀE) в fp64; assert ‖P−I‖_max < 1e-9 (S1 step-0)."""
    E64 = E.double()
    G = E64.T @ E64
    P = G @ torch.linalg.pinv(G)
    err = float((P - torch.eye(G.shape[0], dtype=torch.float64)).abs().max())
    assert err < 1e-9, f'‖P−I‖_max = {err} — STOP (проектор не I)'
    return P, err


def _layer_rows(c: dict) -> np.ndarray:
    """JR → (4096, 128, 1024) float32 в фиксированном порядке позиций
    (домен, док, t) — порядок = отсортированные ключи (детерминированно)."""
    keys = sorted(c['JR'].keys())
    assert len(keys) == 4096, f'позиций = {len(keys)} ≠ 4096'
    arr = np.empty((4096, N_T, 1024), dtype=np.float32)
    for i, k in enumerate(keys):
        arr[i] = c['JR'][k].numpy()
    return arr, keys


def _cos_gap(JaP: np.ndarray, Jb: np.ndarray, K: int) -> np.ndarray:
    """per-позиционный uniform gap = 1 − mean_k cos(row_k(JaP), row_k(Jb)),
    k = 0..K-1 (первые K строк U128). Vекторизовано по 4096 позициям."""
    a = JaP[:, :K, :]
    b = Jb[:, :K, :]
    num = (a * b).sum(axis=2)
    den = np.sqrt((a * a).sum(axis=2) * (b * b).sum(axis=2))
    cos = num / den
    return 1.0 - cos.mean(axis=1)


def main() -> int:
    t0 = time.time()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0))

    # ---- источники: assert ----
    s1 = json.load(open(S1_ARTIFACT, encoding='utf-8'))
    s1b = json.load(open(S1B_ARTIFACT, encoding='utf-8'))
    assert s1b['verdict'] == 'weight_path_dead', (
        f"S1B verdict = {s1b['verdict']} ≠ weight_path_dead — TZ v1.1 "
        f'обоснование uniform недействительно')
    assert s1['meta']['primary_arm'] == 'uniform', (
        f"S1 primary_arm = {s1['meta']['primary_arm']} ≠ uniform")
    for L in LAYERS:
        f = s1['floor'][f'L{L}']['same_doc']
        assert 'bridge_median' in f and 'gap_median' in f

    print('[B1] loading E (0.8B embed_tokens)...', flush=True)
    E = _load_embedding()
    D = int(E.shape[1])
    assert E.shape[0] == 248320 and D == 1024, f'E = {E.shape}'
    print('[B1] projector P = EᵀE·pinv(EᵀE) (fp64)...', flush=True)
    P, p_err = _projector(E)
    P32 = P.numpy().astype(np.float32)
    print(f'[B1] P: ‖P−I‖_max = {p_err:.3e}', flush=True)

    # ---- загрузка 5 слоёв (f32, в памяти; JaP считаем по якорю на лету) ----
    Jraw = {}
    cache_sha = {}
    cache_keys = {}
    for L in LAYERS:
        cpath = CACHE_T.format(L=L)
        cache_sha[L] = _sha256(cpath)
        print(f'[B1] loading L{L} ({os.path.getsize(cpath)/1e9:.2f} GB)...',
              flush=True)
        c = torch.load(cpath, map_location='cpu', weights_only=False)
        arr, keys = _layer_rows(c)
        # прогрев (S1): J пер-t, не константа
        warm = float(np.max(np.abs(arr[0] - arr[1])))
        assert warm > 1e-6, f'L{L}: нет прогрева по t — STOP'
        Jraw[L] = arr
        cache_keys[L] = keys
        del c, arr
        gc.collect()
    # память: 5 × (4096×128×1024) f32 ≈ 10.7 GB + E (1 GB); JaP по якорю

    # единый порядок позиций (все слои = те же ключи)
    ref_keys = cache_keys[6]
    for L in LAYERS:
        assert cache_keys[L] == ref_keys, f'L{L}: ключи позиций ≠ L6'
    # (dom, doc, t) → индекс позиции
    pos_dom = [k[0] for k in ref_keys]
    pos_doc = [k[1] for k in ref_keys]
    # документ-индекс: домен × 8 + док (32 юнита, как в S1)
    doms = sorted(set(pos_dom))
    assert len(doms) == 4, f'доменов = {len(doms)} ≠ 4'
    doc_id = np.array([doms.index(d) * N_DOCS + d2
                       for d, d2 in zip(pos_dom, pos_doc)], dtype=np.int64)
    assert doc_id.max() == 31 and len(set(doc_id.tolist())) == 32

    # ---- cross-check с официальной jacobian_gap (torch) ----
    # «mine» — та же fp32-цепочка, что у официальной ((J@Eᵀ)@E)@Ginv, где
    # Ginv = _inverse_gramian(E) (fp32, диск-кэш — ТОТ ЖЕ, что в jacobian_gap);
    # единственное различие под проверкой — косинус (numpy num/den против
    # F.cosine_similarity с clamp_min=1e-12). fp64-проектор P (ядро B1) в
    # cross-check НЕ участвует: fp64-vs-fp32 pinv на почти-ортогональных
    # парах даёт ~1.4e-5 (замерено: p=1259 L23→L6, cos≈−0.086) — это
    # разница прецизионного класса, не формулы.
    print(f'[B1] cross-check vs jacobian_gap ({N_CROSSCHECK} пар)...',
          flush=True)
    Ginv32 = _inverse_gramian(E)  # fp32, тот же диск-кэш, что в jacobian_gap
    assert Ginv32.dtype == torch.float32, f'Ginv dtype {Ginv32.dtype}'
    rng = np.random.default_rng(SEED)
    chk_pos = sorted(rng.choice(4096, N_CROSSCHECK, replace=False).tolist())
    chk_diffs = []
    for i, p in enumerate(chk_pos):
        la = LAYERS[i % 5]
        lb = LAYERS[(i + 1) % 5]
        Ja = torch.from_numpy(Jraw[la][p]).float()
        Jb = torch.from_numpy(Jraw[lb][p]).float()
        Et = E
        K8 = 8
        probs = torch.ones(K8)  # uniform; jacobian_gap нормализует сама
        # официальная: строки 0..K8-1
        off = jacobian_gap(Ja[:K8], Jb[:K8], Et, Et, probs, threshold=0.0)
        proj = (Ja[:K8] @ Et.T) @ Et @ Ginv32  # официальный fp32-порядок
        a32 = proj.numpy()[None]  # (1, 8, 1024)
        b32 = Jraw[lb][p:p + 1, :K8, :]  # (1, 8, 1024)
        mine = float(_cos_gap(a32, b32, K8)[0])
        chk_diffs.append(abs(float(off) - mine))
    max_diff = max(chk_diffs)
    print(f'[B1] cross-check max|diff| = {max_diff:.3e}', flush=True)
    assert max_diff < 1e-5, f'cross-check: max|diff| = {max_diff} ≥ 1e-5 — STOP'

    # ---- per-(K, l_a, l_b): mean gap по 4096 позициям + per-pos gap ----
    print('[B1] K-sweep + cross-layer gaps...', flush=True)
    cand_idx = {}  # l_a → [индексы l_b в LAYERS] (по возрастанию — tie-break)
    for la in LAYERS:
        cand_idx[la] = [i for i, lb in enumerate(LAYERS) if lb != la]

    mean_gap = {}    # (K, la) → dict(lb → mean over 4096)
    perpos = {}      # (K, la) → (Gp (4096,4), argmin per-pos, cands)
    docsum = {}      # (K, la) → (32, 4) сумма gap по докам (bootstrap)
    for la in LAYERS:
        print(f'[B1] anchor L{la}: J_a @ P...', flush=True)
        # один большой gemm (524288×1024)@P — в ~12× быстрее пер-позиционных
        # einsum (замерено: 7.7s vs 94s на слое)
        JaP_la = np.matmul(Jraw[la].reshape(4096 * 128, 1024), P32).reshape(
            4096, 128, 1024)
        for K in K_SWEEP:
            Gp = np.empty((4096, len(cand_idx[la])), dtype=np.float64)
            for j, lbi in enumerate(cand_idx[la]):
                Gp[:, j] = _cos_gap(JaP_la, Jraw[LAYERS[lbi]], K)
            # argmin per-позиция (cand_idx по возрастанию lb → np.argmin
            # берёт первый минимум = меньший слой = tie-break по порядку)
            am = np.argmin(Gp, axis=1)
            perpos[(K, la)] = (Gp, am,
                               [LAYERS[i] for i in cand_idx[la]])
            mean_gap[(K, la)] = {LAYERS[i]: float(Gp[:, j].mean())
                                 for j, i in enumerate(cand_idx[la])}
            # сумма gap по докам (32, n_cand) — для bootstrap
            dsum = np.stack([
                np.bincount(doc_id, weights=Gp[:, j], minlength=32)
                for j in range(Gp.shape[1])], axis=1)
            docsum[(K, la)] = dsum
        del JaP_la
        gc.collect()
    del Jraw, E, P32
    gc.collect()

    # ---- базовый argmin + stability (bootstrap по докам) ----
    print('[B1] bootstrap по документам (32 юнита, B=2000, seed 0)...',
          flush=True)
    rng_b = np.random.default_rng(SEED)
    base_argmin = {}
    stability = {}
    for K in K_SWEEP:
        for la in LAYERS:
            mg = mean_gap[(K, la)]
            cands = [LAYERS[i] for i in cand_idx[la]]
            vals = np.array([mg[c] for c in cands])
            base = cands[int(np.argmin(vals))]  # cand_idx по возрастанию → tie-break
            base_argmin[(K, la)] = base
            dsum = docsum[(K, la)]  # (32, 4)
            counts = np.zeros(N_BOOT)
            for b in range(N_BOOT):
                docs = rng_b.integers(0, 32, 32)
                # среднее gap per кандидата = (сумма по 32 выбранным юнитам)/32
                # (масштаб не меняет argmin — но формула — истинное среднее)
                v = dsum[docs].sum(axis=0) / 32.0
                bbase = cands[int(np.argmin(v))]
                counts[b] = 1.0 if bbase == base else 0.0
            stability[(K, la)] = {
                'base_argmin': base,
                'stability': float(counts.mean()),
                'ci95': [float(np.percentile(counts, 2.5)),
                         float(np.percentile(counts, 97.5))],
                'base_mean_gap': {c: mg[c] for c in cands},
            }

    # ---- flip_rate K=8 → K=64 (per-позиционно) ----
    flip_rate = {}
    for la in LAYERS:
        _, am8, _ = perpos[(8, la)]
        _, am64, _ = perpos[(64, la)]
        flip_rate[la] = float((am8 != am64).mean())

    # ---- min-vs-floor (ЕДИНЫЕ единицы — bridge) ----
    min_vs_floor = {}
    for la in LAYERS:
        floor_b = float(s1['floor'][f'L{la}']['same_doc']['bridge_median'])
        floor_g = float(s1['floor'][f'L{la}']['same_doc']['gap_median'])
        for K in K_SWEEP:
            mg = mean_gap[(K, la)]
            best_lb = min(mg, key=mg.get)
            bridge_min = 1.0 - mg[best_lb]
            min_vs_floor.setdefault(K, {})[la] = {
                'best_lb': best_lb,
                'min_gap': mg[best_lb],
                'bridge_min': bridge_min,
                'floor_bridge_median': floor_b,
                'floor_gap_median': floor_g,
                'not_artifact': bool(bridge_min >= floor_b),
            }

    # ---- verdict (TZ v1.1 §2: квантификованные правила) ----
    stab64 = {la: stability[(64, la)]['stability'] for la in LAYERS}
    flip = {la: flip_rate[la] for la in LAYERS}
    mvg64 = {la: min_vs_floor[64][la]['not_artifact'] for la in LAYERS}
    n_stab = sum(1 for v in stab64.values() if v >= 0.8)
    n_flip = sum(1 for v in flip.values() if v <= 0.2)
    n_floor = sum(1 for v in mvg64.values() if v)
    if n_stab >= 3 and n_flip >= 3 and n_floor >= 3:
        verdict = 'argmin_stable'
    else:
        verdict = 'argmin_unstable'

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-2 (self-bridge-аналог): argmin-стабильность '
                       '«лучшей пары слоёв» при K-свипе {8,32,64,128} + '
                       'bootstrap по документам; disk-only reanalysis по '
                       'jcache exp27b (0.8B, U128-базис, uniform-веса)'),
        'scope': {
            'note': ('self-bridge (0.8B, cross-layer в одной модели), НЕ '
                     'cross-model E-2 (4B→0.8B): кросс-модельная версия '
                     'требует 4B cross-model Якобианов (не кэшированы; '
                     'прецедент A2 → Kaggle). НЕ утверждать «E-2 '
                     'подтверждён/опровергнут» — только self-bridge-аналог.'),
            'window_note': ('окно B1 = 4 кандидата (все другие слои) — '
                            'ШИРЕ окна E-2 (3 кандидата); вывод о «лучшей '
                            'паре» — по 4 кандидатам'),
            'k256_note': ('K=256 недоступен (в кэше 128 U128-токенов); '
                          'порог E-4 (K≥32) покрыт K=64/128'),
            's1b_verdict': s1b['verdict'],
            's1_primary_arm': s1['meta']['primary_arm'],
        },
        'params': {
            'layers': LAYERS, 'k_sweep': K_SWEEP,
            'k_rule': 'первые K строк U128 (порядок кэша), одинаково для '
                      'всех (dom,doc,t) и слоёв',
            'weights': 'uniform (по K токенам; S1B=weight_path_dead → '
                       'uniform primary, пол S1 — uniform-арм)',
            'metric': 'jacobian_gap (uniform) = 1 − mean_k cos(row_k(J_a@P), '
                      'row_k(J_b)), P = EᵀE·pinv(EᵀE)',
            'n_positions': 4096, 'n_docs': 32,
            'bootstrap': {'unit': 'document (32)', 'B': N_BOOT,
                          'seed': SEED, 'percentiles': [2.5, 97.5]},
            'tie_break': 'фиксированный порядок слоёв 6<12<18<22<23',
            'aggregation': 'базовый argmin(K, l_a) = argmin_l_b среднего gap '
                           'по 4096 позициям',
            'model': 'Qwen/Qwen3.5-0.8B', 'D': D,
        },
        'cross_check': {
            'vs_official_jacobian_gap': max_diff,
            'n_pairs': N_CROSSCHECK,
            'positions': chk_pos,
            'tolerance': 1e-5,
            'precision_note':
                'mine — та же fp32-цепочка, что у официальной '
                '((J@Eᵀ)@E)@Ginv, Ginv = _inverse_gramian(E) fp32 диск-кэш; '
                'fp64-проектор (ядро B1) в cross-check не участвует: '
                'fp64-vs-fp32 pinv на почти-ортогональных парах даёт ~1.4e-5 '
                '(замерено: p=1259 L23→L6, cos≈−0.086)',
        },
        'per_k_layer': {
            str(K): {
                str(la): {
                    'mean_gap': {f'L{lb}': v for lb, v in
                                 mean_gap[(K, la)].items()},
                    'base_argmin': base_argmin[(K, la)],
                    'stability': stability[(K, la)]['stability'],
                    'stability_ci95': stability[(K, la)]['ci95'],
                    'flip_rate_k8_to_k64': flip_rate[la] if K == 8 else None,
                    'min_vs_floor': min_vs_floor[K][la],
                } for la in LAYERS
            } for K in K_SWEEP
        },
        'verdict': {
            'status': verdict,
            'rules': {
                'stability_k64_ge_0p8': {la: stab64[la] for la in LAYERS},
                'n_layers_pass': n_stab,
                'flip_rate_le_0p2': flip,
                'n_layers_pass_flip': n_flip,
                'bridge_min_ge_floor': mvg64,
                'n_layers_pass_floor': n_floor,
                'rule': 'argmin_stable ⟺ (stability≥0.8 для ≥3 из 5) И '
                        '(flip_rate≤0.2 для ≥3 из 5) И (bridge_min≥floor '
                        'для ≥3 из 5)',
            },
            'summary': None,  # заполнится ниже
        },
        'null_refs': [
            'N2_pair_vector_cosine_floor',
            'N1_matrix_cosine_floor_F',
        ],
        'null_note': ('jacobian_gap — построчная (per-token) взвешенная '
                      'метрика → корректный нуль = N2 (cos одной пары '
                      'векторов, 1/√D); N1 — матричный косинус (справочно) '
                      '— как в S1'),
        'provenance': {
            'jcache': {f'L{L}': {'path': CACHE_T.format(L=L),
                                 'sha256': cache_sha[L]} for L in LAYERS},
            'E_source': str(MODEL_DIR),
            's1_artifact': {'path': os.path.relpath(S1_ARTIFACT, ROOT),
                            'sha256': _sha256(S1_ARTIFACT)},
            's1b_artifact': {'path': os.path.relpath(S1B_ARTIFACT, ROOT),
                             'sha256': _sha256(S1B_ARTIFACT)},
            'script_path': os.path.relpath(os.path.abspath(__file__), ROOT),
            'script_sha256': _sha256(os.path.abspath(__file__)),
            'git_commit': subprocess.run(
                ['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                capture_output=True, text=True).stdout.strip(),
            'seed': SEED,
            'device': 'cpu (disk-only)',
            'started_at': started_iso,
            'finished_at': None,
            'duration_s': None,
        },
    }
    stab64_r = {la: round(stab64[la], 3) for la in LAYERS}
    flip_r = {la: round(flip[la], 3) for la in LAYERS}
    res['verdict']['summary'] = (
        f'{verdict}: stability(K=64) ≥ 0.8 на {n_stab}/5 якорей '
        f'{stab64_r}; flip_rate(K=8→K=64) ≤ 0.2 на {n_flip}/5 {flip_r}; '
        f'bridge_min ≥ floor на {n_floor}/5. Self-bridge-аналог; '
        f'кросс-модельная версия — Kaggle (не в B1).')
    res['provenance']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    res['provenance']['duration_s'] = round(time.time() - t0, 1)
    dump_json_atomic(res, OUT)

    # ---- сводка ----
    L = []
    L.append('# STRAYED B1 — результат (E-2: argmin-стабильность, self-bridge)')
    L.append('')
    L.append(f"Machine: **{MACHINE} {MACHINE_SUBREV}** — CPU, disk-only "
             f"(jcache exp27b + E из HF-кэша, без forward). "
             f"Артефакт: `results/e2_argmin_stability.json`.")
    L.append('')
    L.append('## Скоуп (ограничения)')
    L.append('- **Self-bridge (0.8B, cross-layer в одной модели), НЕ '
             'cross-model E-2 (4B→0.8B)**: 4B cross-model Якобианы не '
             'кэшированы (jcache = single-model 0.8B; прецедент A2 → Kaggle). '
             'НЕ «E-2 подтверждён/опровергнут» — только self-bridge-аналог.')
    L.append('- Окно = 4 кандидата (все другие слои) — ШИРЕ окна E-2 (3).')
    L.append('- K=256 недоступен (128 U128-токенов); порог E-4 (K≥32) — '
             'K=64/128.')
    L.append(f"- Метрика: jacobian_gap (uniform; S1B = {s1b['verdict']} → "
             f"uniform primary; пол S1 — uniform-арм).")
    L.append(f"- Cross-check vs официальная jacobian_gap: max|diff| = "
             f"{max_diff:.2e} (8 пар, tol 1e-5).")
    L.append('')
    L.append('## Argmin-стабильность (K-свип)')
    L.append('| K | l_a | base_argmin | stability (CI95) | flip_rate 8→64 | '
             'bridge_min (best_l_b) | floor | not_artifact |')
    L.append('|---|---|---|---|---|---|---|---|')
    for K in K_SWEEP:
        for la in LAYERS:
            s = stability[(K, la)]
            m = min_vs_floor[K][la]
            L.append(f"| {K} | L{la} | L{s['base_argmin']} | "
                     f"{s['stability']:.3f} [{s['ci95'][0]:.3f}, "
                     f"{s['ci95'][1]:.3f}] | "
                     f"{('%.3f' % flip_rate[la]) if K == 8 else '—'} | "
                     f"{m['bridge_min']:.3f} (L{m['best_lb']}) | "
                     f"{m['floor_bridge_median']:.3f} | "
                     f"{'✓' if m['not_artifact'] else '✗'} |")
    L.append('')
    L.append('## Verdict')
    L.append(f'- **{res["verdict"]["summary"]}**')
    L.append('- Правило: stability(K=64)≥0.8 для ≥3 из 5 И flip_rate≤0.2 '
             'для ≥3 из 5 И bridge_min≥floor для ≥3 из 5 → argmin_stable; '
             'иначе argmin_unstable (формулировка E-2 снимается до «монотонный '
             'профиль уровня устойчив, выбор пары — нет»).')
    L.append('')
    L.append('## Spec кросс-модельной Kaggle-версии (решение заказчика)')
    L.append('- Что: стабильность argmin «лучшей пары» 4B-якоря → 0.8B-окна '
             'при K∈{8,32,64,256} + bootstrap по сэмплам (оригинальный E-2).')
    L.append('- Что нужно: 4B cross-model Якобианы (не кэшированы; прецедент '
             'A2). Порядок Kaggle-волн: B2→B3→B6→K1 (ранбук).')
    L.append('')
    L.append('## Провенанс')
    pr = res['provenance']
    for Lk in LAYERS:
        L.append(f"- jcache L{Lk}: {pr['jcache'][f'L{Lk}']['sha256'][:16]}…")
    L.append(f"- S1: {pr['s1_artifact']['sha256'][:16]}…; S1B: "
             f"{pr['s1b_artifact']['sha256'][:16]}…")
    L.append(f"- E: {pr['E_source']}")
    L.append(f"- script_sha256: {pr['script_sha256']}")
    L.append(f"- git_commit: {pr['git_commit']}")
    L.append(f"- started/finished: {pr['started_at']} / "
             f"{pr['finished_at']}, {pr['duration_s']}s")
    L.append('')
    L.append('## Отчёт о диффе (runbook п.10)')
    L.append('Канон не тронут. Свои файлы: скрипт + артефакт + сводка.')
    L.append('')
    L.append('git status --short (момент прогона; numstat по своим файлам — при коммите):')
    L.append('```')
    L.append(subprocess.run(
        ['git', 'status', '--short',
         os.path.relpath(os.path.abspath(__file__), ROOT),
         os.path.relpath(OUT, ROOT),
         os.path.relpath(SUMMARY, ROOT)],
        cwd=ROOT, capture_output=True, text=True).stdout.rstrip())
    L.append('```')
    L.append('')
    L.append('B1_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(f'[B1] SAVED {OUT}')
    print(json.dumps({'verdict': verdict,
                      'stability_k64': {la: round(stab64[la], 3)
                                       for la in LAYERS},
                      'flip_rate': {la: round(flip[la], 3) for la in LAYERS}},
                     ensure_ascii=False, indent=1))
    print('B1_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
