#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF PILOT ARTEFACT — disk-only реанализ r1 (VF_PILOT_ART_REVIEW, REVISE) + R5 (гейт G7).
Правило п.10: store не перепускается ради смены вердикта; правки фактологических
полей артефакта — disk-only, машина версионируется (machine_subrevision).
Правки (каждая = замечание, источник на диске):
  R1: verdicts.V-F3b.discordance_note — статическая строка ложно описывает собственные
      числа (p_facets=0.1455 и p_within=0.2177 оба >= 0.05, дискорданса нет).
      [источник: docs/dynamic/VF_PILOT_ART_REVIEW.md]
  R2: D_channel — rho16 смешивает две формы PRED; честная аннотация (число не гейт).
      [источник: docs/dynamic/VF_PILOT_ART_REVIEW.md]
  R3: Q-CLOSURE строка L1/L2 в корень.
      [источник: docs/dynamic/VF_PILOT_ART_REVIEW.md]
  R4: P-правило: SINGLE_METHOD-статусы осей в корень.
      [источник: docs/dynamic/VF_PILOT_ART_REVIEW.md]
  R5: meta.bank_sha переезжает в dict bank={path, sha256}: P4 гейта читает sha-поле
      из того же dict, что и поле script, и пытался восстановить хэш БАНКА из файла
      СКРИПТА (P4_NESTED_SHA_NOT_RECONSTRUCTIBLE, поймано gate_all перед коммитом).
      bank={path,sha256} гейт проверяет против файлового хэша data/vfacet/bank_r1.json
      (для банка r1 канон-хэш == хэш байтов файла, замерено). [источник: gate_all.log]
Числа-гейты (acc, p, break_rates) НЕ меняются. Оригинальный meta (script_sha=5cdd7d6b,
git_commit=7ed98c8) остаётся: ЧИСЛА восстанавливаются из той ревизии; этот скрипт —
генератор текущего файла (его sha в meta.art_review). Идемпотентен (повторный прогон
без изменений)."""
import json, hashlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic

ART = ROOT / 'results/E16s/vf_pilot_r1.json'
REVIEW = ROOT / 'docs/dynamic/VF_PILOT_ART_REVIEW.md'
SCRIPT = ROOT / 'experiments/e16/e16s_vf_pilot_artfix_r1.py'
ORIG_SCRIPT = ROOT / 'experiments/e16/vf_pilot_r1.py'


def sha256(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


a = json.load(open(ART))
first_run = a.get('machine_subrevision') == 'r2-pilot'

if first_run:
    # --- верификация: патчим именно тот артефакт, что ревью смотрело ---
    orig_note = a['verdicts']['V-F3b']['discordance_note']
    assert ('значим' in orig_note) and ('11c' in orig_note), 'R1: исходная note не та: %r' % orig_note
    pf, pw = (a['verdicts']['V-F3b']['p_facets'],
              a['verdicts']['V-F3b']['p_within_quartile_same_stat'])
    assert round(pf, 4) == 0.1455 and round(pw, 4) == 0.2177, (pf, pw)
    assert sha256(ORIG_SCRIPT).startswith(a['meta']['script_sha'][:16]), \
        'G7: original script_sha не восстанавливается с диска'
else:
    assert a.get('machine_subrevision') == 'r2-pilot+artreview-r1', \
        'повторный прогон на уже исправленном/чужом файле: %r' % a.get('machine_subrevision')
    pf, pw = (a['verdicts']['V-F3b']['p_facets'],
              a['verdicts']['V-F3b']['p_within_quartile_same_stat'])

# --- R1 ---
a['verdicts']['V-F3b']['discordance_note'] = (
    'дискорданса не обнаружено (p_facets=%.4f >= 0.05, p_within=%.4f >= 0.05); '
    'исходная строка r2-pilot была статической (VF_PILOT_ART_REVIEW R1)' % (pf, pw))

# --- R2 ---
a['D_channel']['formula_note'] = (
    "R2 (VF_PILOT_ART_REVIEW): смешанная форма — fp16-сторона: разность средних норм "
    "(форма r1), fp32-сторона: средняя per-position норма разности (форма r3 §R1'); "
    "rho = сравнение форм, не повторение канала; число не гейт и не цитируется как D-канал")

# --- R3 ---
a['Q_closure'] = ('L1: NO (V-F1) + UNANSWERABLE: пайплайн (V-F2p); L2: вне пилота '
                  '(R6\' — c4-прогон, отдельный эксперимент)')

# --- R4 ---
a['p_rule_status'] = ('A: SINGLE_METHOD (acc/McNemar — один readout); C: SINGLE_METHOD '
                      '(V-F3 — одна статистика + перестановки); D: пара чтений fp32/fp16 '
                      '(см. D_channel.formula_note). Гейт-числа пилота НЕ опубликованы '
                      'как результат (V-F2p=UNANSWERABLE, AUC не считался) — запрет '
                      'SINGLE_METHOD-публикации (TZ §4) не нарушен')

# --- R5: bank_sha -> bank={path, sha256} (P4 гейт проверяет против файла) ---
if 'bank_sha' in a['meta']:
    a['bank'] = dict(path='data/vfacet/bank_r1.json', sha256=a['meta'].pop('bank_sha'))
assert sha256(ROOT / 'data/vfacet/bank_r1.json') == a['bank']['sha256'], \
    'R5: хэш банка r1 на диске != записанный'

# --- версионирование машины + провенанс правки ---
a['machine_subrevision'] = 'r2-pilot+artreview-r1'
a['meta']['art_review'] = dict(
    review_file=str(REVIEW.relative_to(ROOT)),
    review_sha256=sha256(REVIEW),
    fixes=['R1', 'R2', 'R3', 'R4', 'R5'],
    reanalysis_script=str(SCRIPT.relative_to(ROOT)),
    reanalysis_sha256=sha256(SCRIPT),
    date='2026-12-10',
    note=('disk-only; числа-гейты не менялись; оригинальная машина (script_sha=%s, '
          'git_commit=%s) осталась в meta') % (a['meta']['script_sha'][:16], a['meta']['git_commit']))

dump_json_atomic(a, str(ART))

# --- верификация после записи ---
b = json.load(open(ART))
assert 'дискорданса не обнаружено' in b['verdicts']['V-F3b']['discordance_note']
assert 'formula_note' in b['D_channel']
assert b['machine_subrevision'] == 'r2-pilot+artreview-r1'
assert b['meta']['art_review']['review_sha256'] == sha256(REVIEW)
assert 'bank_sha' not in b['meta'] and b['bank']['sha256'].startswith('3c712785')
# гейт-числа не тронуты
assert b['verdicts']['V-F1']['YES'] is False
assert b['verdicts']['V-F2p']['status'] == 'UNANSWERABLE: пайплайн'
assert b['verdicts']['V-F3']['p_D'] == 9.999000099990002e-05
print('@@LINE ARTFIX | R1-R5 applied, machine_subrevision=%s' % b['machine_subrevision'], flush=True)
print('ARTFIX_DONE', flush=True)
