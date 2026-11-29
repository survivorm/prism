#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED B7 — E-39a: снять «54×», переименовать κ′.

Runbook: docs/dynamic/STRAYED_RUNBOOK.md, пакет B, задача B7 (№26).
Карточка E-39a (docs/strayed_experiments.md): «flattening 54×» — тождество
конструкции (M_kp строится с ОДНИМ V_new на все позиции и V_new ⊥ û_t ⇒
κ′ = 0 ТОЧНО), а не измеренный эффект хирургии. Проверено чек-ом
C8_surgery_identity (results/_audit_checks/audit_checks.json): A_perp
(ρ_noise = 7.05e-34, max угол 0.0526°) vs B_not_perp (8.44e-4, 9.75°) vs
C_noop (9.72e-4, 10.38°).

Скрипт: disk-only, только чтение + assert фактов; пишет НОВЫЙ
results/e39a_identity_note.json + сводку docs/dynamic/STRAYED_B7_RESULT.md
с точными строками для заказчика (κ′ → κ′_procrustes_selfconsistency;
снять «54×» из headline).

Запуск: .venv/bin/python experiments/_audit_checks/b7_e39a_identity_note.py
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'tools') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'tools'))

from artifact_io import dump_json_atomic  # noqa: E402

E39A = os.path.join(ROOT, 'results', 'exp39a_u_obs_rank.json')
AUDIT = os.path.join(ROOT, 'results', '_audit_checks', 'audit_checks.json')
OUT = os.path.join(ROOT, 'results', 'e39a_identity_note.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_B7_RESULT.md')

MACHINE = "e39a_identity_note"
MACHINE_SUBREV = "r2"  # r2: NIT-1 (№27→№26 в docstring) — перепуск disk-only, числа не меняются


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


def main() -> int:
    t0 = time.time()
    e39a = json.load(open(E39A, encoding='utf-8'))
    audit = json.load(open(AUDIT, encoding='utf-8'))
    c8 = audit['checks']['C8_surgery_identity']

    # ---- assert фактов ----
    kb = e39a['kappa_baseline']['median']
    assert abs(kb - 0.0162334) < 1e-5, f'kappa_baseline.median = {kb}'
    dr = e39a['surgery_dryrun']
    kpa = dr['a_random']['kappa']
    assert abs(kpa - 0.000297) < 1e-5, f'κ′_a_random = {kpa}'
    ratio_54 = kb / kpa
    assert 53.0 < ratio_54 < 55.0, f'«54×» не воспроизводится: {ratio_54}'
    cases = c8['cases']
    assert cases['A_perp']['max_angle_deg_between_positions'] < 0.1, (
        'A_perp: угол между позициями не ~0 — тождество не подтверждено')
    assert cases['B_not_perp']['max_angle_deg_between_positions'] > 5, (
        'B_not_perp: без ⊥ разброс обязан остаться на уровне базы')
    assert c8['identity_claim'].startswith('V_new'), 'identity_claim поехал'

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-39a — артефакт-заметка: «flattening 54×» — '
                       'тождество конструкции (V_new ⊥ û_t, один V_new на все '
                       'позиции), не измеренный эффект хирургии; κ′ → '
                       'κ′_procrustes_selfconsistency'),
        'identity': {
            'claim': ('M_kp = U_top·diag(s_top)·V_newᵀ + M_rest с ОДНИМ '
                      'V_new на все позиции и V_new ⊥ û_t ⇒ топ-16 правых '
                      'СВ J_t′ = V_new для ВСЕХ t ⇒ Procrustes-разброс κ′ = 0 '
                      'ТОЧНО; остаток κ′_a_random = 0.000297 — численный '
                      'уровень ρ_noise (≈2e-4), не «измерение эффекта»'),
            'fifty_fours': {
                'kappa_baseline_median': kb,
                'kappa_prime_a_random': kpa,
                'ratio': ratio_54,
                'note': '«54×» = baseline/κ′_a_random — артефакт ⊥-условия, '
                        'публиковать как эффект хирургии — неверно',
            },
            'C8_surgery_identity': cases,
            'identity_claim_source': c8['identity_claim'],
        },
        'rename': {
            'from': 'κ′ (surgery_dryrun.kappa_prime_*)',
            'to': 'κ′_procrustes_selfconsistency',
            'reason': ('κ′ в dry-run — диагностика согласованности '
                       'конструкции (выполнена ли собственная посылка '
                       'V_new ⊥ û_t), а не мера выпрямления листа; при '
                       'её отсутствии (B_not_perp) разброс остаётся на '
                       'уровне базы (9.75° vs 0.053°)'),
        },
        'lines_for_customer': [
            'docs/ref-exp.md:1457 — «…— **flattening 54×**; целевое '
            'состояние flat leaf (κ < 0.005) достигается в превью…» → '
            'снять «54×» из headline; κ′ переименовать в '
            'κ′_procrustes_selfconsistency и пометить «диагностика '
            '⊥-условия, не эффект хирургии»',
            'docs/ref-exp.md:1468 — «M_K-хирургия (V_new ⊥ û_t) даёт ~98% '
            'снижения κ (54×) без тренировки» → «~98% снижение κ — '
            'тождество ⊥-конструкции (C8_surgery_identity), не измеренный '
            'эффект»',
            'docs/ref-exp.md:3083 (реестр) — «dry-run κ\' 0.0162→0.00030 '
            '(54× flattening, V_new ⊥ û_t)» → пометка «identity of '
            'construction»',
            'docs/paper.md — «54×» отсутствует (проверено grep); '
            'κ′ в paper:605 — E-39d (flatness-тренировка), другой объект — '
            'не трогать',
        ],
        'store': {
            'repassthrough': False,
            'exp39a': {'path': os.path.relpath(E39A, ROOT),
                       'sha256': sha256(E39A)},
            'audit_checks': {'path': os.path.relpath(AUDIT, ROOT),
                             'sha256': sha256(AUDIT),
                             'check': 'C8_surgery_identity'},
        },
        'meta': {
            'script_path': os.path.relpath(os.path.abspath(__file__), ROOT),
            'script_sha256': sha256(os.path.abspath(__file__)),
            'git_commit': git_commit(),
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'finished_at': None,
            'duration_s': None,
        },
    }
    res['meta']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    res['meta']['duration_s'] = round(time.time() - t0, 2)
    dump_json_atomic(res, OUT)

    L = []
    L.append('# STRAYED B7 — результат (E-39a: снять «54×», переименовать κ′)')
    L.append('')
    L.append(f"Machine: **{MACHINE} {MACHINE_SUBREV}** — disk-only заметка. "
             f"Артефакт: `results/e39a_identity_note.json`.")
    L.append('')
    L.append('## Вердикт: «flattening 54×» — тождество конструкции')
    L.append('')
    L.append(f'- «54×» = κ_baseline_median / κ′_a_random_median = '
             f'{kb:.7f} / {kpa:.7f} = **{ratio_54:.1f}×** — воспроизведено '
             f'из артефакта (assert 53 < ratio < 55).')
    L.append(f"- C8_surgery_identity (audit_checks.json): A_perp "
             f"(V_new ⊥ û_t): ρ_noise = {cases['A_perp']['rho_noise']:.1e}, "
             f"max угол между позициями = "
             f"{cases['A_perp']['max_angle_deg_between_positions']:.4f}° "
             f"(числовой остаток); B_not_perp: "
             f"{cases['B_not_perp']['max_angle_deg_between_positions']:.2f}°; "
             f"C_noop: "
             f"{cases['C_noop_V_top']['max_angle_deg_between_positions']:.2f}°.")
    L.append('- Т.е. «κ′ → 0» — следствие ⊥-условия: при точной '
             'ортогональности позиции перестают различаться ТОЖДЕСТВЕННО; '
             'κ′ — диагностика согласованности конструкции, не мера '
             'выпрямления листа.')
    L.append('- Переименование: **κ′ → κ′_procrustes_selfconsistency**.')
    L.append('')
    L.append('## Точные строки для заказчика (канон не правлю)')
    L.append('')
    for s in res['lines_for_customer']:
        L.append(f'- {s}')
    L.append('')
    L.append('## Provenance')
    L.append(f"- exp39a sha256: {res['store']['exp39a']['sha256']}")
    L.append(f"- audit_checks sha256: {res['store']['audit_checks']['sha256']}")
    L.append(f"- script_sha256: {res['meta']['script_sha256']}")
    L.append(f"- git_commit: {res['meta']['git_commit']}")
    L.append('')
    L.append('B7_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(f'[B7] SAVED {OUT}')
    print(json.dumps({'ratio_54x': ratio_54,
                      'A_perp_angle_deg': cases['A_perp']['max_angle_deg_between_positions']},
                     ensure_ascii=False))
    print('B7_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
