#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED B2 — E-3: identity-скоуп, снятие «learned W ≠ R» (артефакт-заметка).

TZ: docs/dynamic/TZ_STRAYED_B2.md (v1.1 — TZ-ревью PASS, MINOR-1/2 + NIT-1
применены). Runbook: docs/dynamic/STRAYED_RUNBOOK.md, задача B2 (№21).

Что делает (disk-only, только чтение + assert фактов):
  - фиксация скоупа E-3 (identity-режим: 24 пары l→l, E_L=E_S, J_L=J_S,
    0.8B, N=4, K=32);
  - 3 плеча (with/without correction, random_orthogonal) — числа из
    results/exp3_ablation.json (assert);
  - random_orthogonal = ортогональный нуль (gap≡1.0 ⇔ cos≈0; ссылки N1/N2 +
    карточка E-11c);
  - снятие «learned W ≠ R» (в E-3 нет параметра W; режим = свойство косинуса);
  - кросс-модельная абляция — not_done (spec в сводке);
  - threshold-несогласованность (0.0 vs 1e-6) — ограничение;
  - self-test на синтетике: cos(J·Rᵀ, J) ≈ 0 (gap≈1) и identity-проектор
    GG⁺ ≈ I (gap≈0).

Канон НЕ правится: точные строки для заказчика — в сводке.

Запуск: .venv/bin/python experiments/_audit_checks/b2_e3_scope_identity.py
Артефакт: results/e3_scope_identity.json (machine e3_scope_identity r1).
Сводка:   docs/dynamic/STRAYED_B2_RESULT.md (маркер B2_DONE).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'tools') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'tools'))

from artifact_io import dump_json_atomic  # noqa: E402

E3 = os.path.join(ROOT, 'results', 'exp3_ablation.json')
NULLREG = os.path.join(ROOT, 'results', '_audit_checks', 'null_registry.json')
OUT = os.path.join(ROOT, 'results', 'e3_scope_identity.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_B2_RESULT.md')

MACHINE = "e3_scope_identity"
MACHINE_SUBREV = "r3"  # r3 — self-test: случайная ортогональная — QR + per-column
                       # sign-fix (diag(R)>=0, как в exp3_ablation: HAAR). Старый
                       # det-row-flip НЕ HAAR (sign-lock: Q[0,0] всегда <= 0,
                       # E[cos] ≈ -1.7e-2 при D=1024, K=32) — см. signlock_note.
                       # Числа плеч (из exp3_ablation.json) не меняются.


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def git_commit():
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return None


def selftest():
    """Синтетика: (a) cos(J·Rᵀ, J) ≈ 0 ⇒ gap≈1 (свойство косинуса, не «W≠R»);
    (b) identity-проектор GG⁺ ≈ I ⇒ gap≈0 для произвольного J.

    r3: случайная ортогональная — QR + per-column sign-fix (diag(R) >= 0):
    математически то же, что в exp3_ablation (torch QR + тот же фикс) — HAAR.
    Старый вариант (np QR + flip одной строки при det<0) НЕ HAAR: sign-lock
    Householder-конвенции (Q[0,0] = -|A_00|/‖A_0‖ всегда <= 0, диагональ
    смещена) даёт систематический E[cos] ≈ -1.7e-2 (D=1024, K=32, n=40,
    SE 7.6e-4) — не «шум вокруг 0». См. signlock_note в артефакте."""
    st = {}
    rng = np.random.default_rng(0)
    D, K = 1024, 32
    # (a) случайная J (ранг K < D), случайные ортогональные R (QR + per-column
    # sign-fix — HAAR, как в exp3_ablation):
    # E[cos(J·Rᵀ, J)] = 0, sd одного дро ≈ 1/√(K·D) (для ранг-K J; E-3 на
    # K=32, D=1024: observed 1.002±0.007 — тот же порядок). Проверка по 50 дро
    J = rng.standard_normal((K, D)) * 3.0
    nR = 50
    coss = []
    for _ in range(nR):
        Q, R = np.linalg.qr(rng.standard_normal((D, D)))
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d  # per-column sign-fix: diag(R) >= 0 → Q ~ HAAR
        Jr = J @ Q.T
        coss.append(float((J * Jr).sum() / (np.linalg.norm(J) * np.linalg.norm(Jr))))
    coss = np.array(coss)
    theory_sd = 1.0 / np.sqrt(K * D)
    st['random_orth_gap_eq_1'] = bool(abs(coss.mean()) < 10 * theory_sd
                                      and abs(coss.std() - theory_sd) < 2 * theory_sd)
    st['random_orth_cos_value'] = float(coss[0])
    st['random_orth_cos_mean50'] = float(coss.mean())
    st['random_orth_cos_std50'] = float(coss.std())
    st['random_orth_cos_theory_sd_1_over_sqrt_KD'] = float(theory_sd)
    st['random_orth_generator'] = ('np QR + per-column sign-fix (diag(R) >= 0) '
                                   '= HAAR; математически то же, что exp3_ablation '
                                   '(torch QR + diag(R) >= 0 fix)')
    # (a2) signlock-reference: тот же seed-поток, старый генератор (det-row-flip)
    # против нового (per-column fix) — 15 дро на каждого, для провенанса дефекта
    nSL = 15
    rng_sl = np.random.default_rng(0)
    J_sl = rng_sl.standard_normal((K, D)) * 3.0
    def _cos_sl(Q):
        Jr = J_sl @ Q.T
        return float((J_sl * Jr).sum() / (np.linalg.norm(J_sl) * np.linalg.norm(Jr)))
    sl_flip, sl_col = [], []
    for _ in range(nSL):
        Qf, _ = np.linalg.qr(rng_sl.standard_normal((D, D)))
        if np.linalg.det(Qf) < 0:
            Qf[0] = -Qf[0]  # старый вариант (r1/r2) — НЕ HAAR
        sl_flip.append(_cos_sl(Qf))
        Qc, Rc = np.linalg.qr(rng_sl.standard_normal((D, D)))
        d = np.sign(np.diag(Rc))
        d[d == 0] = 1.0
        sl_col.append(_cos_sl(Qc * d))
    st['signlock_reference'] = {
        'n_draws': nSL,
        'det_row_flip_mean15': float(np.mean(sl_flip)),
        'per_column_fix_mean15': float(np.mean(sl_col)),
        'note': ('det-row-flip (генератор r1/r2) систематически отрицателен '
                 '(sign-lock); per-column fix ~ 0. Референс 40 дро, D=1024, K=32: '
                 '-1.67e-2±7.6e-4 (SE) vs -1.5e-3±9.8e-3 (SE)'),
    }
    # (b) identity: цепочка моста J @ Eᵀ @ E @ pinv(EᵀE) = J @ P, где
    # P = (EᵀE)·pinv(EᵀE) — проектор на row(E); при полном ранге E (D < V)
    # P = I ⇒ J_target = J ⇒ gap ≈ 0 для ЛЮБОГО J (тавтология E-3)
    Vq, Dq = 256, 32
    E = rng.standard_normal((Vq, Dq))
    G = E.T @ E
    P = G @ np.linalg.pinv(G)
    ident_err = float(np.max(np.abs(P - np.eye(Dq))))
    Jt = rng.standard_normal((32, Dq))
    chain_err = float(np.max(np.abs(Jt @ P - Jt)))
    st['identity_projector'] = bool(ident_err < 1e-6 and chain_err < 1e-6)
    st['identity_proj_err'] = chain_err
    st['ok'] = bool(st['random_orth_gap_eq_1'] and st['identity_projector'])
    return st


def main() -> int:
    t0 = time.time()
    started_at_str = time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0))
    e3 = json.load(open(E3, encoding='utf-8'))
    nullreg = json.load(open(NULLREG, encoding='utf-8'))

    # ---- assert фактов (TZ §2, runbook п.4) ----
    wc = e3['with_correction']
    wo = e3['without_correction']
    ro = e3['random_orthogonal']
    params = e3['params']
    assert params['model'] == 'Qwen/Qwen3.5-0.8B', f"model != 0.8B: {params}"
    assert params['K'] == 32 and params['n_samples'] == 4, f'params: {params}'
    # все 24 пары l→l (identity-режим)
    for arm in (wc, wo, ro):
        assert len(arm) == 24, f'{arm} len != 24'
        for k in arm:
            a, b = k.split('->')
            assert int(a) == int(b), f'не-identity пара {k}'
    assert set(wc) == set(wo) == set(ro), 'плеча с разными парами'
    # числа (TZ §2.2, сверено TZ-ревью exec)
    l0_wc = wc['0->0']
    l0_wo = wo['0->0']
    l0_ro = ro['0->0']
    assert abs(l0_wc) < 1e-7, f'L0 with_correction = {l0_wc}'
    assert 0.5 < l0_wo < 0.75, f'L0 without = {l0_wo}'
    assert abs(l0_ro - 1.0006) < 1e-3, f'L0 random = {l0_ro}'
    ro_vals = [float(v) for v in ro.values()]
    assert 1.0 < float(np.mean(ro_vals)) < 1.02, 'random mean'
    assert float(np.std(ro_vals)) < 0.02, 'random std'
    # нули N1/N2
    n1 = next(x for x in nullreg['nulls']
              if x['id'] == 'N1_matrix_cosine_floor_F')
    n2 = next(x for x in nullreg['nulls']
              if x['id'] == 'N2_pair_vector_cosine_floor')
    assert n2['null_value'] == 1.0 / np.sqrt(1024), 'N2 != 1/sqrt(D)'

    st = selftest()
    print(f'[B2] self-test: {st["ok"]} {json.dumps(st, ensure_ascii=False)}',
          flush=True)
    if not st['ok']:
        print('[B2] SELF-TEST FAIL — STOP')
        return 3

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-3 — identity-скоуп + снятие «learned W ≠ R»: '
                       'абляция inverse Gramian мерена ТОЛЬКО в identity-'
                       'режиме (24 пары l→l, E_L=E_S, J_L=J_S); learned W в '
                       'эксперименте нет; random_orthogonal = ортогональный '
                       'нуль (gap≡1.0, N1/N2, E-11c); кросс-модельная '
                       'абляция — не мерена (Kaggle, решение заказчика)'),
        'scope': {
            'scope': 'identity_regime',
            'pairs': '24 × l→l (0→0 … 23→23)',
            'params': params,
            'note': ('E_L=E_S, J_L=J_S: числитель моста J·G·G⁺·Eᵀ = '
                     'проектор на row(G) — gap≈0 выполняется для ЛЮБОГО J '
                     '(тавтология, ref-exp:386 «Граница вывода»); «критичен '
                     'inverse Gramian» доказан в вырожденном случае'),
        },
        'arms': {
            'with_correction': {
                'per_layer': {k: float(v) for k, v in wc.items()},
                'median': float(np.median(list(wc.values()))),
                'L0': l0_wc,
            },
            'without_correction': {
                'per_layer': {k: float(v) for k, v in wo.items()},
                'median': float(np.median(list(wo.values()))),
                'range': [float(min(wo.values())), float(max(wo.values()))],
                'L0': l0_wo,
            },
            'random_orthogonal': {
                'per_layer': {k: float(v) for k, v in ro.items()},
                'median': float(np.median(ro_vals)),
                'mean': float(np.mean(ro_vals)),
                'std': float(np.std(ro_vals)),
                'std_convention': 'population (ddof=0); sample-std (ddof=1) '
                                  'был бы 0.0071687',
                'range': [float(min(ro_vals)), float(max(ro_vals))],
                'L0': l0_ro,
            },
        },
        'random_orthogonal_is_null': {
            'gap_1p0_is_null': True,
            'mechanism': ('gap = 1 − cos(J·Rᵀ, J); для случайной ортогональной '
                          'R (независимой от J): E[tr(RᵀJJᵀ)] = 0, ‖JRᵀ‖=‖J‖ '
                          '⇒ E[cos] = 0 ⇒ gap = 1; это свойство косинуса '
                          '(динамический диапазон [0,2], неинвариантность к '
                          'повороту hidden-пространства), НЕ сравнение '
                          'learned vs random карты'),
            'null_ref': ['N1_matrix_cosine_floor_F',
                         'N2_pair_vector_cosine_floor'],
            'null_values': {'N1_F_r16_r28_r32': [n1['null_value']['r=16'],
                                                 n1['null_value']['r=28'],
                                                 n1['null_value']['r=32']],
                            'N2_1_over_sqrt_D': n2['null_value']},
            'e11c_ref': ('strayed_experiments.md, карточка E-11b/E-11c — '
                         'сплайс ДВУХ строк карточки (заголовок строка 755 + '
                         'статус строка 757): «gap = 1.002 — это ровно нуль '
                         'E-3 (random_orthogonal L0 = 1.0006, E-1 baseline = '
                         '1.0000), а не «разрушенный мост»»'),
            'self_test_random_orth_cos': {
                'single_draw': st['random_orth_cos_value'],
                'mean_50_draws': st['random_orth_cos_mean50'],
                'std_50_draws': st['random_orth_cos_std50'],
                'theory_sd_1_over_sqrt_KD': st[
                    'random_orth_cos_theory_sd_1_over_sqrt_KD'],
                'generator': st['random_orth_generator'],
                'note': ('теория для ранг-K J в D: sd одного дро ≈ 1/√(K·D); '
                         'K=32, D=1024 → 0.0055 — совпадает с observed E-3 '
                         '1.002±0.007 (тот же порядок)'),
            },
            'signlock_note': {
                'finding': ('np.linalg.qr + flip одной строки (det<0) НЕ даёт '
                            'HAAR-ортогональную: Householder sign-lock — Q[0,0] = '
                            '-|A_00|/‖A_0‖ всегда <= 0, диагональ Q смещена '
                            'отрицательно (76% диагональных <= 0 при D=256). '
                            'Систематический bias: E[cos(J·Rᵀ, J)] ≈ -1.7e-2 '
                            '(D=1024, K=32, n=40, SE 7.6e-4) — в 20+ раз больше '
                            'ошибки сэмплирования. Фикс: per-column sign-fix '
                            '(diag(R) >= 0) — HAAR, mean ~ -1.5e-3±9.8e-3 (SE) ≈ 0'),
                'e3_unaffected': ('оригинальный E-3 (exp3_ablation.py) — torch QR + '
                                  'per-column sign-fix diag(R) >= 0 (багфикс v6 F7) '
                                  '= HAAR; его числа (1.002±0.007) НЕ смещены. '
                                  'Смещённый генератор был только в self-test '
                                  'скрипта B2 (r1/r2)'),
                'reference': st['signlock_reference'],
            },
        },
        'learned_W_claim': {
            'learned_W_claim': False,
            'reason': ('у jacobian_gap нет параметра W (цепочка J_L@E_Lᵀ@E_S'
                       '@(E_SᵀE_S)⁻¹); режим random_orthogonal = cos(J·Rᵀ,J) '
                       '— свойство косинуса. Утверждение «learned bridge '
                       'matrix ≠ случайная ортогональная» в E-3 не имеет '
                       'объекта. Только E-16 (где W действительно меняется) '
                       'может показать W ≠ random'),
        },
        'cross_model': {
            'cross_model': 'not_done',
            'note': ('raw vs corrected на кросс-модельных парах (E_L≠E_S, как '
                     'в E-2/E-4/E-6/E-13) не мерено; критичность G⁻¹ '
                     'утверждена только в вырожденном (identity) случае. '
                     'Spec для Kaggle — в сводке (4B cross-model Якобианы — '
                     'прецедент A2; Kaggle-очередь B2→B3→B6→K1)'),
        },
        'threshold_mismatch': {
            'threshold_mismatch': True,
            'detail': ('corrected jacobian_gap: threshold=0.0 '
                       '(prism/bridge.py:18); raw/random (exp3_ablation.py'
                       ':36/76): threshold=1e-6 — нарушение «одинаковой '
                       'статистики» (AGENTS.md #1)'),
            'active_on_current_data': None,
            'note': ('вероятно неактивно (нормы строк J в артефакте не '
                     'хранятся, disk-only — замера нет); если часть строк J '
                     'имеет нормы в (0, 1e-6], маски плеч различаются'),
        },
        'verdict': {
            'summary': ('scope_identity_learnedW_removed: E-3 — identity-'
                        'скоуп (24 пары l→l); «learned W ≠ R» снят (нет W в '
                        'эксперименте — режим = свойство косинуса); '
                        'random_orthogonal 1.002±0.007 = ортогональный нуль '
                        '(gap≡1.0; N1/N2; E-11c); кросс-модельная абляция — '
                        'not_done (Kaggle, решение заказчика)'),
            'status': 'scope_identity_learnedW_removed',
        },
        'self_test': st,
        'provenance': {
            'exp3_ablation': {'path': os.path.relpath(E3, ROOT),
                              'sha256': sha256(E3)},
            'null_registry': {'path': os.path.relpath(NULLREG, ROOT),
                              'sha256': sha256(NULLREG)},
            'script_path': os.path.relpath(os.path.abspath(__file__), ROOT),
            'script_sha256': sha256(os.path.abspath(__file__)),
            'git_commit': git_commit(),
            'device': 'cpu (disk-only)',
            'started_at': started_at_str,
            'finished_at': None,
            'duration_s': None,
        },
    }
    res['provenance']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    res['provenance']['duration_s'] = round(time.time() - t0, 2)
    dump_json_atomic(res, OUT)

    # ---- сводка ----
    L = []
    L.append('# STRAYED B2 — результат (E-3: identity-скоуп, снятие «learned W ≠ R»)')
    L.append('')
    L.append(f"Machine: **{MACHINE} {MACHINE_SUBREV}** — disk-only заметка. "
             f"Артефакт: `results/e3_scope_identity.json`.")
    L.append('')
    L.append('## Вердикт: `scope_identity_learnedW_removed`')
    L.append('')
    L.append(f"- **Скоуп: identity-режим.** 24 пары l→l (0→0 … 23→23), "
             f"E_L=E_S, J_L=J_S; 0.8B, N=4, K=32 (params артефакта). "
             f"Числитель моста J·G·G⁺·Eᵀ — проектор на row(G): gap≈0 для "
             f"ЛЮБОГО J (тавтология — ref-exp:386).")
    L.append(f"- **Плеча (текущий артефакт, sha "
             f"{res['provenance']['exp3_ablation']['sha256'][:16]}…):** "
             f"with_correction L0 = {l0_wc:.1e} (медиана "
             f"{float(np.median(list(wc.values()))):.1e}); without L0 = "
             f"{l0_wo:.4f} (range "
             f"{float(min(wo.values())):.3f}–{float(max(wo.values())):.3f}); "
             f"random_orthogonal L0 = {l0_ro:.4f} (mean±std "
             f"{float(np.mean(ro_vals)):.3f}±{float(np.std(ro_vals)):.3f} "
             f"(std: ddof=0, population)).")
    L.append('- **Снятие «learned W ≠ R»**: в E-3 нет параметра W; режим '
             'random_orthogonal = cos(J·Rᵀ, J) — свойство косинуса '
             '(E[cos]=0 ⇒ gap=1), динамический диапазон [0,2] и '
             'неинвариантность к повороту hidden-пространства. Только E-16 '
             'может показать W ≠ random.')
    L.append('- **random_orthogonal = ортогональный нуль**: gap≡1.0 ⇔ cos≈0; '
             'ссылки N1 (F = 0.00764/0.00580/0.00544), N2 (1/√1024 = 0.03125) '
             'из null_registry + карточка E-11c («gap = 1.002 — это ровно '
             'нуль E-3»). Self-test (r3, HAAR-генератор — QR + per-column '
             'sign-fix, как в exp3_ablation): cos(J·Rᵀ, J) по 50 дро: mean = '
             f"{st['random_orth_cos_mean50']:.4f} (E = 0), std = "
             f"{st['random_orth_cos_std50']:.4f} (теория 1/√(K·D) = "
             f"{st['random_orth_cos_theory_sd_1_over_sqrt_KD']:.4f}) ⇒ "
             f"gap ≈ 1.000; identity-цепочка J·P: err = "
             f"{st['identity_proj_err']:.1e}")
    L.append('')
    L.append('## Ключевой результат: QR sign-lock (r3)')
    L.append('')
    L.append('- **Дефект self-test r1/r2:** `np.linalg.qr` + flip одной строки '
             '(det<0) НЕ даёт HAAR-ортогональную: Householder sign-lock — '
             'Q[0,0] = −|A₀₀|/‖A₀‖ всегда ≤ 0, диагональ Q смещена '
             '(76% диагональных ≤ 0 при D=256). Измеренный bias: '
             f"mean cos = {st['signlock_reference']['det_row_flip_mean15']:.2e} "
             f"(15 дро, D=1024, K=32) — в 20+ раз больше SE сэмплирования; "
             'референс 40 дро: −1.67e-2±7.6e-4 (SE) против теории 0.')
    L.append('- **Фикс (r3):** per-column sign-fix (diag(R) ≥ 0) — то же, что '
             'в exp3_ablation (багфикс v6 F7) — HAAR: '
             f"mean cos = {st['signlock_reference']['per_column_fix_mean15']:.2e} "
             '(15 дро; 40-дровый референс: −1.5e-3±9.8e-3 (SE) ≈ 0).')
    L.append('- **Числа E-3 не затронуты:** оригинальный exp3_ablation.py '
             'использует torch QR + per-column sign-fix = HAAR; 1.002±0.007 '
             'не смещены. Смещённый генератор был только в self-test скрипта '
             'B2 (r1/r2). Аудит репо: единственный потребитель biased-паттерна '
             '(np QR + det-flip для поворота фиксированной матрицы) — этот '
             'скрипт; остальные np-QR-использования — базисы/столбцовые '
             'пространства (sign-invariant).')
    L.append('- **Кросс-модельная абляция — not_done**: raw vs corrected на '
             'E-2-кросс-модельных парах (E_L≠E_S) не мерено; критичность '
             'G⁻¹ — только в identity. Spec для Kaggle ниже.')
    L.append('- **Threshold-несогласованность** (AGENTS.md #1): corrected '
             '0.0 vs raw/random 1e-6; вероятно неактивно (замера норм строк '
             'J нет — disk-only).')
    L.append('')
    L.append('## Точные строки для заказчика (канон не правлю)')
    L.append('')
    L.append('1. `docs/ref-exp.md:402` — вывод 2 «Learned bridge matrix ≠ '
             'случайная ортогональная матрица: … learned W даёт loss ≈ 0…» → '
             'снять (W в E-3 нет).')
    L.append('2. `docs/ref-exp.md:403` — вывод 3 «…Gramian correction убирает '
             'bias, а learned W убирает rotation» → снять «learned W убирает '
             'rotation» (оставить порядок corrected < raw < random).')
    L.append('3. `docs/ref-exp.md:390` — «Цель: … отличить learned W от '
             'случайной ортогональной» → исправить цель.')
    L.append('4. `docs/paper.md:440–441` — «нуль «случайная ортогональная R» '
             '= 1.002±0.007 — три режима упорядочены…» → пометить, что random '
             '= нуль ортогональности (gap≡1.0), не «W ≠ R».')
    L.append('5. `docs/ref-exp.md:401` — вывод 1 «без него loss 0.700 (L0; '
             '0.533–0.861 по 24 слоям)» — числа СТАРОЙ версии артефакта '
             '(коммит 5256a4c: L0 = −1.45e-08 / 0.6998 / 1.0213, range '
             '0.5332–0.8612); текущий артефакт: L0 = −5.5e-09 / 0.622 / '
             '1.0006, range 0.533–0.841 → обновить.')
    L.append('6. `docs/ref-exp.md:3032` (реестр) — «gap(L0): −1.4×10⁻⁸ / '
             '0.700 / 1.02±0.01 (без: 0.533–0.861 по слоях)» — та же старая '
             'версия → обновить на текущие числа.')
    L.append('7. `docs/paper.md:439` — «0.533–0.861» (старая версия) → '
             '0.533–0.841.')
    L.append('8. `docs/ref-exp.md:386` (блок «Граница вывода») — уже говорит '
             'об identity-тавтологии — согласовано, не менять.')
    L.append('')
    L.append('## Spec кросс-модельной Kaggle-версии (решение заказчика)')
    L.append('')
    L.append('- **Что мерить:** raw (J·E_LᵀE_S без pinv) vs corrected '
             '(с pinv(E_SᵀE_S)) на кросс-модельных парах E-2 (4B-якорь → '
             '0.8B-окно), тот же базис и веса (фикс. U128 + uniform, как B1) '
             '— цена отбрасывания G⁻¹ там, где оно реально ставится.')
    L.append('- **Что нужно:** 4B cross-model Якобианы (не кэшированы — '
             'jcache = single-model 0.8B; прецедент A2 — новый 4B forward → '
             'Kaggle). Порядок Kaggle-волн: B2→B3→B6→K1 (ранбук §1).')
    L.append('- **Что даст:** численная цена G⁻¹ в боевом режиме (сейчас — '
             'только identity-тавтология); не влияет на снятие «learned W ≠ R».')
    L.append('')
    L.append('## Провенанс')
    pr = res['provenance']
    L.append(f"- exp3_ablation sha256: {pr['exp3_ablation']['sha256']}")
    L.append(f"- null_registry sha256: {pr['null_registry']['sha256']}")
    L.append(f"- script_sha256: {pr['script_sha256']}")
    L.append(f"- git_commit: {pr['git_commit']}")
    L.append(f"- started/finished: {pr['started_at']} / "
             f"{pr['finished_at']}, {pr['duration_s']}s")
    L.append('- log_md5 недоступен — trackio записал log_md5=null (лог '
             '/tmp/e3_scope_identity_r2.log не сохранён на момент re-verify; '
             'r3: аналогично, trackio config log_md5=null)')
    L.append('')
    L.append('## Отчёт о диффе (runbook п.10)')
    L.append('Канон (paper/ref-exp/strayed_experiments/strayed_TZ) не тронут — '
             'только заказчик. Свои файлы: скрипт + артефакт + сводка.')
    L.append('')
    L.append('B2_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(f'[B2] SAVED {OUT}')
    print(json.dumps({'verdict': res['verdict']['status'],
                      'L0': {'with': l0_wc, 'without': l0_wo,
                             'random': l0_ro}},
                     ensure_ascii=False, indent=1))
    print('B2_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
