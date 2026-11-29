#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED B5 — E-18: объявить эксперимент незавершённым (артефакт-манифест).

Runbook: docs/dynamic/STRAYED_RUNBOOK.md, пакет B, задача B5 (№24).
Карточка E-18 (docs/strayed_experiments.md:1630): в артефакте
comparison_with_exp17 = null; per_layer содержит только «after»-значения
(bridge_mean, KL_ed_orig ПОСЛЕ пары) — «before» ни в одном артефакте серии
нет; формула сравнения вырождена при единственной общей паре (exp17: 4_3):
  bridge = sum(bridge[p] for p in shared) - bridge[shared[0]] = 0 (len=1),
  kl = kl[last] - kl[first] = 0, ratio = inf vs inf.

Скрипт НЕ перепускает store: читает results/exp18_logit_kd.json,
results/exp17_lora_distill.json, results/exp16_readout_pull.json (только
чтение + assert фактов) и пишет НОВЫЙ манифест
results/exp18_incomplete_manifest.json со status="incomplete".

Запуск: .venv/bin/python experiments/_audit_checks/b5_exp18_incomplete.py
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

E18 = os.path.join(ROOT, 'results', 'exp18_logit_kd.json')
E17 = os.path.join(ROOT, 'results', 'exp17_lora_distill.json')
E16 = os.path.join(ROOT, 'results', 'exp16_readout_pull.json')
OUT = os.path.join(ROOT, 'results', 'exp18_incomplete_manifest.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_B5_RESULT.md')

MACHINE = "exp18_incomplete"
MACHINE_SUBREV = "r1"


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
    e18 = json.load(open(E18, encoding='utf-8'))
    e17 = json.load(open(E17, encoding='utf-8'))
    e16 = json.load(open(E16, encoding='utf-8'))

    # ---- assert фактов карточки (runbook п.4) ----
    assert e18.get('comparison_with_exp17') is None, (
        'exp18: comparison_with_exp17 не null — карточка устарела?')
    pairs18 = [x['pair'] for x in e18['per_layer']]
    # per_layer: только after-значения
    for x in e18['per_layer']:
        assert set(x.keys()) == {'pair', 'bridge_mean', 'KL_ed_orig'}, (
            f"per_layer[{x['pair']}] имеет неожиданные ключи: {set(x.keys())}")
    # exp17: ровно одна УНИКАЛЬНАЯ общая пара (4_3) на каждый order; она в exp18
    orders = list(e17['per_order'].keys())
    shared = []
    for o in orders:
        p17 = e17['per_order'][o]['pairs']
        shared += [p for p in p17 if p in pairs18]
    shared_set = sorted(set(shared))
    assert shared_set == ['4_3'], f'уникальные общие пары != [4_3]: {shared_set}'
    assert len(shared_set) == 1, f'ожидалась ровно 1 общая пара, {len(shared_set)}'

    # глобальный «before» серии — baseline exp16 (step 0)
    baseline_bridge = None
    s = json.dumps(e16)
    if '0.5999650210142136' in s:
        baseline_bridge = 0.5999650210142136
    assert baseline_bridge is not None, 'baseline exp16 не найден'

    # демонстрация вырождения на фактических данных
    degenerate = {}
    for o in orders:
        pl = e17['per_order'][o]['per_layer']
        common = [x for x in pl if x['pair'] in shared_set]
        b = sum(x['bridge_mean'] for x in common) - common[0]['bridge_mean']
        k = common[-1]['KL_ed_orig'] - common[0]['KL_ed_orig']
        degenerate[o] = {
            'n_common': len(common),
            'bridge_formula_value': float(b),
            'kl_formula_value': float(k),
            'ratio': None if k == 0 else (float(b) / k if b != 0 else None),
            'note': ('len(shared)=1 ⇒ bridge = 0, kl = 0 ⇒ ratio = '
                     'inf vs inf (демонстрировано численно)'),
        }

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-18 — объявление незавершённым: артефакт-манифест '
                       'status=incomplete; пересчёт «Δbridge на единицу '
                       'ΔKL» принципиально невозможен из хранимых данных'),
        'status': 'incomplete',
        'reason': {
            'comparison_with_exp17': 'null в закоммиченном артефакте '
                                     '(сравнение не выполнено)',
            'missing_before_values': (
                'per_layer содержит только «after»-значения (bridge_mean и '
                'KL_ed_orig ПОСЛЕ пары); «before» (bridge/KL до обучения '
                'LoRA на паре) отсутствуют ни в exp18, ни в exp17, ни в '
                'других артефактах серии'),
            'degenerate_formula': (
                'bridge = sum(bridge[p] for p in shared) − bridge[shared[0]] '
                '= 0 при len(shared)=1; kl = kl[last] − kl[first] = 0; '
                'ratio = inf vs inf — контроль не вычислим даже при наличии '
                'exp17_lora_distill.json (единая общая пара 4_3)'),
        },
        'degenerate_check': degenerate,
        'before_values_available': {
            'global_series_baseline': {
                'value': baseline_bridge,
                'source': 'results/exp16_readout_pull.json (step 0, '
                          'bridge=0.5999650210142136)',
                'note': ('глобальный baseline ДО всей серии (exp16 step 0), '
                         'НЕ per-pair «before» внутри exp18'),
            },
            'exp17_per_order': {
                o: {
                    'bridge_mean_after': e17['per_order'][o]['per_layer'][0][
                        'bridge_mean'],
                    'KL_ed_orig_after': e17['per_order'][o]['per_layer'][0][
                        'KL_ed_orig'],
                } for o in orders
            },
            'per_pair_before_in_exp18': 'отсутствуют',
        },
        'store': {
            'repassthrough': False,
            'exp18': {'path': os.path.relpath(E18, ROOT),
                      'sha256': sha256(E18),
                      'n_pairs': len(pairs18),
                      'pairs': pairs18},
            'exp17': {'path': os.path.relpath(E17, ROOT),
                      'sha256': sha256(E17),
                      'orders': orders,
                      'common_pair_with_exp18': shared_set},
            'exp16': {'path': os.path.relpath(E16, ROOT),
                      'sha256': sha256(E16)},
        },
        'what_is_needed_to_complete': (
            'записать «before»-значения (bridge_mean, KL_ed_orig до обучения '
            'LoRA) в per_layer на каждом шаге/паре и считать Δ по паре; '
            'ИЛИ оставить status=incomplete и исключить E-18 из контроля '
            '(выбрано; решение заказчика о правке карточки/paper)'),
        'decision_for_customer': (
            'карточка/paper не ссылаются на E-18 как на контроль (точные '
            'строки — в docs/dynamic/STRAYED_B5_RESULT.md)'),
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

    # ---- сводка ----
    L = []
    L.append('# STRAYED B5 — результат (E-18: объявить незавершённым)')
    L.append('')
    L.append('Machine: **exp18_incomplete r1** — disk-only манифест. '
             'Артефакт: `results/exp18_incomplete_manifest.json`.')
    L.append('')
    L.append('## Статус: `incomplete` (объявлен)')
    L.append('')
    L.append('Факты (assert-проверены скриптом):')
    L.append('- `comparison_with_exp17 = null` в закоммиченном '
             '`results/exp18_logit_kd.json` (сравнение не выполнено).')
    L.append('- `per_layer` (8 пар: 28_21 … 0_0) — только «after»-значения '
             '(`bridge_mean`, `KL_ed_orig` после пары); «before» отсутствуют.')
    L.append('- exp17 (`results/exp17_lora_distill.json`) имеет ровно одну '
             'пару `4_3` на каждый order; она входит в exp18 ⇒ '
             '`len(shared) = 1` ⇒ формула вырождена: bridge = 0, kl = 0, '
             'ratio = inf vs inf (демонстрировано в артефакте '
             '`degenerate_check`).')
    L.append('- Глобальный «before» серии существует (exp16 step 0: '
             'bridge = 0.5999650210142136), но он НЕ per-pair и не «до пары» '
             'внутри exp18 — для Δ по паре непригоден.')
    L.append('')
    L.append('## Точные строки для заказчика (карточка/paper не ссылаются '
             'на E-18 как на контроль)')
    L.append('')
    L.append('Канон я НЕ правлю (runbook: «правит заказчик»). Строки, '
             'требуемые правки:')
    L.append('')
    L.append('1. `docs/paper.md:84` — «…при этом logit-KD-контроль '
             'подтверждает направленность движения, а детектор разрушения '
             'различает направления.» → убрать/ослабить «logit-KD-контроль '
             'подтверждает» (контроль E-18 незавершён; направленность '
             'подтверждена самим exp17/exp16, не logit-KD-контролем).')
    L.append('2. `docs/paper.md:81` (таблица P2) и `:88` — «Exp 17–19» — '
             'E-18 в этом перечне должен читаться как incomplete (пометка '
             'заказчика).')
    L.append('3. `docs/strayed_experiments.md` (карточка E-18, строка ~1630) '
             '— статус итерации 2: b → incomplete (manifest '
             '`results/exp18_incomplete_manifest.json`).')
    L.append('4. `docs/ref-exp.md` — прямых ссылок на E-18/exp18 нет '
             '(проверено grep) — править нечего.')
    L.append('')
    L.append('## Provenance')
    L.append(f"- exp18 sha256: {res['store']['exp18']['sha256']}")
    L.append(f"- exp17 sha256: {res['store']['exp17']['sha256']}")
    L.append(f"- exp16 sha256: {res['store']['exp16']['sha256']}")
    L.append(f"- script_sha256: {res['meta']['script_sha256']}")
    L.append(f"- git_commit: {res['meta']['git_commit']}")
    L.append(f"- started/finished: {res['meta']['started_at']} / "
             f"{res['meta']['finished_at']}, {res['meta']['duration_s']}s")
    L.append('')
    L.append('B5_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(f'[B5] SAVED {OUT}')
    print(json.dumps({'status': 'incomplete',
                      'degenerate': res['degenerate_check'],
                      'baseline': baseline_bridge}, ensure_ascii=False,
                     indent=1))
    print('B5_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
