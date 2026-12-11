#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF r8 test-separator (TZ r8.7): per-script language-detection по полным b2-генерациям.

ВОПРОС (TZ r8.7): «b2 = structural collapse (потеря русского языка)» — это утверждение
механизма, у которого зарегистрирован test-separator = per-token language-detection по
ПОЛНЫМ b2-генерациям (не только первому ответу). Этот скрипт его выполняет.

КАНАЛ: axis A readout-space, ТРЕТИЙ readout (после answer-correctness и hidden-L2 D/FR
из stage H HIDMET). DISK-ONLY по published-данным (results/E16s/vf_gen_r8_bank7.json,
gens.<card>.cont = continuation-текст генерации) — без нового прогона, без модели (п.14).

МЕРИМ: распределение букв по письменности (script) во ВСЕХ continuation-буквах с каждой
карты (fp / b4blk128 / b2blk128). Кириллица = «модель генерирует русский». Смещение
кириллицы 96%→несколько% + рост латиницы/CJK = «модель перестала генерировать русский».

Правило 11c: это НЕ «три независимых среза» — это ОДИН readout (script-дистрибуция) как
ТРЕТИЙ канал на readout-space-оси A, ортогональный answer-correctness и hidden-L2 (разные
физические величины: извлечённый ответ / внутренние hidden-states / поверхностная форма
вывода). Статус findings = REPLICATED(3+) по readout-space, но ОДНА машина/ОДИН ран
(axis D/C не покрыты) — поэтому «b2=коллапс» = много-канальный по readout, но не
много-машинный. Честно помечено в артефакте.
"""
import hashlib
import json
import os
import sys
import time

_t0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'results/E16s/vf_gen_r8_bank7.json')
OUT = os.path.join(ROOT, 'results/E16s/vf_r8_b2_langprobe.json')
SCRIPT = os.path.abspath(__file__)
SCRIPT_SHA = hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest()
SRC_SHA = hashlib.sha256(open(SRC, 'rb').read()).hexdigest()


def script_of(c):
    """Классификация одной буквы по письменности."""
    o = ord(c)
    if 0x0400 <= o <= 0x04FF:
        return 'cyr'        # кириллица (русский)
    if (0x0041 <= o <= 0x005A) or (0x0061 <= o <= 0x007A):
        return 'lat'        # латиница
    if (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF):
        return 'cjk'        # китайские иероглифы
    if 0x0600 <= o <= 0x06FF:
        return 'arb'        # арабский
    if c.isdigit():
        return 'digit'
    if c.isalpha():
        return 'other_alpha'
    return None


def main():
    a = json.load(open(SRC, encoding='utf-8'))
    cards = ('fp', 'b4blk128', 'b2blk128')
    per_card = {}
    for card in cards:
        rows = a['gens'][card]
        cnt = {}
        tot = 0
        n_items = 0
        for i, r in rows.items():
            cont = (r.get('cont') or '')
            n_items += 1
            for ch in cont:
                s = script_of(ch)
                if s:
                    cnt[s] = cnt.get(s, 0) + 1
                    tot += 1
        per_card[card] = {
            'n_items': n_items,
            'total_alpha_chars': tot,
            'counts': cnt,
            'frac': {k: (100.0 * v / tot if tot else 0.0) for k, v in cnt.items()},
        }

    # Главный контраст (механизм r8.7): доля кириллицы fp/b4 vs b2.
    cyr_fp = per_card['fp']['frac'].get('cyr', 0.0)
    cyr_b4 = per_card['b4blk128']['frac'].get('cyr', 0.0)
    cyr_b2 = per_card['b2blk128']['frac'].get('cyr', 0.0)
    lat_b2 = per_card['b2blk128']['frac'].get('lat', 0.0)
    cjk_b2 = per_card['b2blk128']['frac'].get('cjk', 0.0)

    # Test-separator verdict (прereg-правило TZ r8.7): если cyr_b2 << cyr_fp (порог:
    # cyr_b2 < 0.5 * cyr_fp) И cyr_fp > 90 (fp реально русская) => механизм «b2 = потеря
    # русского языка» ПОДТВЕРЖДЁН script-readout'ом. Порог 0.5*фиксирован ДО чтения cyr_b2.
    separator_confirmed = (cyr_fp > 90.0) and (cyr_b2 < 0.5 * cyr_fp)

    art = {
        'meta': {
            'script': 'experiments/e16/vf_r8_b2_langprobe.py',
            'script_sha': SCRIPT_SHA,
            'source_artifact': 'results/E16s/vf_gen_r8_bank7.json',
            'source_sha256': SRC_SHA,
            'channel': 'axis A readout-space, 3rd readout (script-distribution); disk-only по published-данным',
            'note': ('Test-separator TZ r8.7 для механизма «b2=structural collapse (потеря '
                     'русского языка)». НЕ новый прогон (п.14). Много-канально по readout '
                     '(answer-correctness + hidden-L2 + script), но ОДНА машина/ОДИН ран.'),
        },
        'per_card': per_card,
        'contrast': {
            'cyr_fp_pct': cyr_fp,
            'cyr_b4_pct': cyr_b4,
            'cyr_b2_pct': cyr_b2,
            'lat_b2_pct': lat_b2,
            'cjk_b2_pct': cjk_b2,
            'rule': 'separator_confirmed = (cyr_fp>90) AND (cyr_b2 < 0.5*cyr_fp) — порог ДО данных',
            'separator_confirmed': bool(separator_confirmed),
        },
        'status': {
            'readout_channels': 3,
            'machine_runs': 1,
            'label': 'MULTI_READOUT_SINGLE_MACHINE (readout-space REPLICATED(3+); axis D/C не покрыты)',
        },
    }
    art['meta']['duration_s'] = round(time.time() - _t0, 2)
    with open(OUT, 'w') as f:
        json.dump(art, f, ensure_ascii=False, indent=1)
    print('@@LINE LANGPROBE_DONE | out=%s cyr_fp=%.1f cyr_b2=%.1f lat_b2=%.1f sep_confirmed=%s'
          % (OUT, cyr_fp, cyr_b2, lat_b2, separator_confirmed), flush=True)


if __name__ == '__main__':
    main()
