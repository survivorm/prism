#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED Q1 — E-33r: снять/рemar-нуть поле `verdict` в
results/exp33r_fixp_L23.json через НОВЫЙ файл results/exp33r_fixp_L23_r2.json
(store не перепускается) + краткая results/exp33r_fixp_L23_r2_note.md.

Runbook: docs/dynamic/STRAYED_RUNBOOK.md, пакет Q, задача Q1 (№29).
Карточка E-33r (docs/strayed_experiments.md, итер. 2): «поле `verdict` в
артефакте требует снятия/ремарки — вынесено в ранбук (M-пакет)».
Оригинальный verdict (v4.0) утверждает «лист L23 живёт в gauge-компоненте» —
это ОТОТВЕРЖДЕНО постскриптом E-33r.2 (ref-exp.md) и ре-аудитом E-33r (Q2):
структура J на L23 = (gauge-моды) × (per-position p_t); разрушает raw-лист
per-position вариация p_t (Δ_fixP = 0.152 < Δ_raw = 0.289), а не P-фильтр
(Δ_gf = 1.567 ≈ π/2).

Скрипт: disk-only — читает results/exp33r_fixp_L23.json, assert-проверяет
провенанс чисел, пишет results/exp33r_fixp_L23_r2.json (тот же контент,
`verdict` заменён на `verdict_original` + `verdict_current` + `verdict_remark`
+ `verdict_provenance`) и note-файл.

Запуск: .venv/bin/python experiments/_audit_checks/q1_e33r_verdict_remark.py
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

SRC = os.path.join(ROOT, 'results', 'exp33r_fixp_L23.json')
OUT = os.path.join(ROOT, 'results', 'exp33r_fixp_L23_r2.json')
NOTE = os.path.join(ROOT, 'results', 'exp33r_fixp_L23_r2_note.md')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_Q1_RESULT.md')

MACHINE = "e33r_verdict_remark"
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
    r = json.load(open(SRC, encoding='utf-8'))

    # ---- assert провенанса чисел (runbook п.4) ----
    l23 = r['layers']['23']
    d_raw = l23['delta']['1']['raw']['med']
    d_gf = l23['delta']['1']['gf']['med']
    d_gain = l23['delta']['1']['gain']['med']
    d_fixp = l23['diag']['E_fixed_p']['16']['1']['med']
    assert abs(d_raw - 0.289) < 5e-3, f'Δ_raw = {d_raw}'
    assert abs(d_gf - 1.567) < 5e-3, f'Δ_gf = {d_gf}'
    assert abs(d_gain - (-1.2696)) < 5e-4, f'Δ_gain = {d_gain}'
    assert abs(d_fixp - 0.152) < 5e-3, f'Δ_fixP = {d_fixp}'
    assert r['meta']['p0_method'] == 'fix', 'p0_method != fix'
    v_orig = r['verdict']
    assert 'gauge-компоненте' in v_orig, 'оригинальный verdict поехал'

    # ---- новый артефакт: verdict → original + current + remark ----
    res = dict(r)  # тот же контент
    res['verdict_original'] = v_orig
    res.pop('verdict')
    res['verdict_current'] = (
        'L23 (n = 1 слой, N = 32 доков, p0_method = fix): Δ_gain(1) = '
        f'{d_gain:.4f}, Δ_raw(1) = {d_raw:.4f}, Δ_gf(1) = {d_gf:.4f} '
        '(≈ π/2), Δ_fixP = '
        f'{d_fixp:.4f} (E_fixed_p, r = 16) — провенанс: этот артефакт. '
        'ПЕРЕВИЗАННЫЙ вывод (E-33r.2 + ре-аудит E-33r, Q2): v4.0-утверждения '
        '«лист L23 живёт в gauge-компоненте» и «структура J локализована в '
        'gauge-компоненте» ОТОТВЕРЖДЕНЫ. Структура J на L23 = (gauge-моды) × '
        '(per-position p_t): разрушает raw-лист per-position вариация p_t '
        f'(Δ_fixP = {d_fixp:.3f} < Δ_raw = {d_raw:.3f} — фиксированный p_0 '
        'сохраняет структуру), а не P-фильтр (Δ_gf = '
        f'{d_gf:.3f} ≈ π/2). Утверждение «P(p)·J неструктурирован по '
        'позиции/глубине» численно держится (Δ_gain(1) = '
        f'{d_gain:.4f}), но интерпретируется как следствие убийства '
        'per-position p_t, а не «листовой эффект». Статистика '
        '«Δ_gain < −0.05 on 1/1 layers» — вырождена (n = 1, только L23): '
        'кросс-слойного вывода нет, мощность 32 дока при σ ≈ 0.02 — низкая.')
    res['verdict_remark'] = (
        'Ремарка STRAYED Q1 (2026-11-29): оригинальный verdict (v4.0) '
        'отменён постскриптом E-33r.2 (ref-exp.md, блок E-33r) и ре-аудитом '
        'E-33r. Механизм-референс «E-33r.2 (docs/Exp33r2.md)» — файл В '
        'РЕПОЗИТОРИИ НЕТ (аудит v6 F3). Оператор P(p_t) в постскрипте '
        'описан неверно: формула «убивает ‖J‖_F² − ‖diag(J)‖²» НЕДействительна; '
        'точное тождество — 1 − ‖Jᵀ1‖²/(K‖J‖_F²); kill_frac 0.977–0.990 — '
        'норма оператора, а не свойство данных (E-33r re-audit Q2). '
        'p0-зависимость (0.256/0.202) не подтверждена артефактами — не '
        'публикуется. Числа вердикта — из этого артефакта (не перепущен).')
    res['verdict_provenance'] = {
        'delta_gain_1': d_gain,
        'delta_raw_1': d_raw,
        'delta_gf_1': d_gf,
        'delta_fixP_E_fixed_p_r16': d_fixp,
        'source': 'results/exp33r_fixp_L23.json (p0_method=fix, N=32, '
                  'sentinel endpoints, per-doc median)',
    }
    res['machine'] = MACHINE
    res['machine_subrevision'] = MACHINE_SUBREV
    res['store'] = {
        'repassthrough': False,
        'source': {'path': os.path.relpath(SRC, ROOT),
                   'sha256': sha256(SRC)},
    }
    res['meta_q1'] = {
        'task': 'STRAYED Q1 (E-33r): verdict → verdict_original + '
                'verdict_current',
        'script_path': os.path.relpath(os.path.abspath(__file__), ROOT),
        'script_sha256': sha256(os.path.abspath(__file__)),
        'git_commit': git_commit(),
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    res['meta_q1']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    res['meta_q1']['duration_s'] = round(time.time() - t0, 2)
    dump_json_atomic(res, OUT)

    # ---- note-файл ----
    N = []
    N.append('# E-33r: вердикт-ремарка (STRAYED Q1)')
    N.append('')
    N.append('`results/exp33r_fixp_L23.json` — НЕНАРУШЕН (sha256 в '
             f'`{os.path.relpath(OUT, ROOT)}`). Новый файл '
             f'`{os.path.relpath(OUT, ROOT)}`: тот же контент, поле '
             '`verdict` (v4.0) заменено на `verdict_original` (verbatim) + '
             '`verdict_current` (перевизанная формулировка) + '
             '`verdict_remark` + `verdict_provenance`.')
    N.append('')
    N.append('Суть: v4.0 «лист L23 живёт в gauge-компоненте» отменён '
             '(E-33r.2 + ре-аудит Q2): структура J на L23 = (gauge-моды) × '
             '(per-position p_t); разрушает raw-лист вариация p_t '
             f'(Δ_fixP = {d_fixp:.4f} < Δ_raw = {d_raw:.4f}), а не P-фильтр '
             f'(Δ_gf = {d_gf:.4f} ≈ π/2). Числа — из этого же артефакта '
             '(p0_method = fix, N = 32).')
    N.append('')
    N.append('Строки для заказчика (канон):')
    N.append('- `docs/strayed_experiments.md` (карточка E-33r): статус — '
             'verdict-ремарка выполнена (Q1, '
             f'`results/exp33r_fixp_L23_r2.json`);')
    N.append('- `docs/ref-exp.md` (блок E-33r, postscript E-33r.2): '
             'отсылка к артефакту — `exp33r_fixp_L23_r2.json` (remar-нутый '
             'вердикт);')
    N.append('- `docs/paper.md` — v4.0-формулировок («лист живёт в '
             'gauge-компоненте»/«структура локализована в gauge-компоненте») в '
             'актуальном paper (v6.0) НЕТ (проверено: «gauge-компоненте» — 0 '
             'вхождений; «§18» — раздела нет). Ближайшие места — §5.1 п.3 '
             '«Лист живёт на выходе» и п.4 «Gauge-анатомия … сохраняет '
             'фиксированный» — уже пересогласованы с E-33r.2. Править paper '
             'нечего — заказчику подтвердить при ревизии канона.')
    N.append('')
    N.append('Q1_DONE')
    with open(NOTE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(N) + '\n')

    L = []
    L.append('# STRAYED Q1 — результат (E-33r: verdict-ремарка)')
    L.append('')
    L.append(f"Machine: **{MACHINE} {MACHINE_SUBREV}** — disk-only. "
             f"Артефакт: `{os.path.relpath(OUT, ROOT)}` + note.")
    L.append('')
    L.append(f"- `verdict_original` (verbatim): «{v_orig}»")
    L.append(f"- Провенанс чисел (assert): Δ_gain(1) = {d_gain:.6f}, "
             f"Δ_raw(1) = {d_raw:.6f}, Δ_gf(1) = {d_gf:.6f} (≈ π/2), "
             f"Δ_fixP (E_fixed_p r=16) = {d_fixp:.6f}; p0_method = fix; N = 32.")
    L.append('- `verdict_current`: v4.0-утверждения отменены; структура '
             'J = (gauge-моды) × (per-position p_t); механизм — вариация '
             'p_t, не P-фильтр; «1/1 layers» — вырождено (n = 1).')
    L.append('- `verdict_remark`: docs/Exp33r2.md отсутствует в репозитории '
             '(аудит v6 F3); формула с `diag` недействительна (точное '
             'тождество 1 − ‖Jᵀ1‖²/(K‖J‖_F²)); p0-зависимость 0.256/0.202 '
             'не публикуется.')
    L.append('')
    L.append('## Провенанс')
    L.append(f"- источник sha256: {res['store']['source']['sha256']}")
    L.append(f"- script_sha256: {res['meta_q1']['script_sha256']}")
    L.append(f"- git_commit: {res['meta_q1']['git_commit']}")
    L.append('')
    L.append('Q1_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(f'[Q1] SAVED {OUT}')
    print(f'[Q1] SAVED {NOTE}')
    print('Q1_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
