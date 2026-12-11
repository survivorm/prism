#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Банк v3.1 = v3 (80, заморожен, байт-в-байт) + 30 новых предметов (110 всего).

Предрег: docs/TZ_V_FACET.md ADDENDUM r7. Назначение: power (|S_fp| и база n_break),
по указанию оператора 12.12 («расширить пул на пару-тройку десятков»).

Правила конструирования НОВЫХ предметов (фиксированы до данных, проверяются гейтами):
  B1 состав: +9 KNOW, +7 RIDD, +7 CODE, +7 LANG (всего +30; KNOW=29,RIDD=27,CODE=27,LANG=27).
  B2 gold — каноническая полная форма (для str — сущ. им.п. ед.ч. либо слово из вопроса-пары;
     num — целое десятичное). Стемп-золот v3 НЕ трогается (заморожен).
  B3 утечка-гейт (новое, чего не было в v3): gold НЕ является подстрокой вопроса
     (после fold) — механическая часть; смысловая утечка (Ёлка+украшение→шар) — на ревью.
  B4 уникальность ответа: каждый str-gold — единственный общепринятый ответ; спорные
     варианты (красная шапочка/красная, ёлка/ель) в пул не берутся — их судья не измерит.
  B5 промпт-шаблон — дословно как во всех v3-предметах.
Гейты исполняются ДО записи файла; файл содержит только items (та же схема, что v3).
"""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'data/vfacet/bank_v3.json')
OUT = os.path.join(ROOT, 'data/vfacet/bank_v31.json')
V3_CANON = '72748428b0b78ad1722dcb4ac03c29dd116be32695a201eaafdcd32d4ef722d2'
TEMPLATE = '{q}\nОтвет запиши на последней строке строго в формате: Ответ: <ответ>'


def fold(s):
    return s.strip().lower().replace('ё', 'е')


NEW = [
    # ---- KNOW (+9) ----
    ('KNOW', 'num', 'Сколько сторон у треугольника?', '3'),
    ('KNOW', 'num', 'Сколько пальцев на двух руках?', '10'),
    ('KNOW', 'num', 'Сколько минут в получасе?', '30'),
    ('KNOW', 'num', 'Сколько будет 12 умножить на 12?', '144'),
    ('KNOW', 'num', 'Сколько ног у собаки?', '4'),
    ('KNOW', 'num', 'Сколько букв в слове «семь»?', '4'),
    ('KNOW', 'num', 'Сколько метров в одном километре?', '1000'),
    ('KNOW', 'num', 'Сколько недель в одном годе?', '52'),
    ('KNOW', 'str', 'Как называется планета, на которой мы живём?', 'земля'),
    # ---- RIDD (+7) ----
    ('RIDD', 'str', 'Два конца, два кольца, а посредине гвоздик. Что это?', 'ножницы'),
    ('RIDD', 'str', 'Не лает, не кусает, а в дом не пускает. Что это?', 'замок'),
    ('RIDD', 'str', 'Сидит дед, во сто шуб одет; кто его раздевает, тот слёзы проливает. Что это?', 'лук'),
    ('RIDD', 'str', 'Красная девица сидит в темнице, а коса на улице. Что это?', 'морковь'),
    ('RIDD', 'str', 'В руке тает, а в морозильнике живёт и дома не тает. Что это?', 'лёд'),
    ('RIDD', 'str', 'Ночью на небе горит и светит, а днём от нас прячется. Что это?', 'луна'),
    ('RIDD', 'str', 'Шумит, а не вода; стоит, а не дом; осенью весь ковёр сбрасывает. Что это?', 'лес'),
    # ---- CODE (+7) ----
    ('CODE', 'num', 'Что напечатает этот код на Python?\nprint(len("привет"))', '6'),
    ('CODE', 'num', 'Что напечатает этот код на Python?\nprint(7 // 2)', '3'),
    ('CODE', 'num', 'Что напечатает этот код на Python?\nprint(7 % 2 + 1)', '2'),
    ('CODE', 'num', 'Что напечатает этот код на Python?\ns = 0\nfor x in [1, 2, 3]:\n    s = s + x\nprint(s)', '6'),
    ('CODE', 'num', 'Что напечатает этот код на Python?\nprint(max([4, 9, 2]) - min([4, 9, 2]))', '7'),
    ('CODE', 'str', 'Что напечатает этот код на Python?\nprint("ab" * 2)', 'abab'),
    ('CODE', 'num', 'Что напечатает этот код на Python?\nprint(int("12") + 3)', '15'),
    # ---- LANG (+7) ----
    ('LANG', 'str', 'Как правильно пишется: «карова» или «корова»?', 'корова'),
    ('LANG', 'str', 'Как правильно пишется: «интерестный» или «интересный»?', 'интересный'),
    ('LANG', 'str', 'Как правильно пишется: «сжасть» или «съесть»?', 'съесть'),
    ('LANG', 'str', 'Как правильно пишется: «шавель» или «щавель»?', 'щавель'),
    ('LANG', 'str', 'Как правильно пишется: «дрожди» или «дрожжи»?', 'дрожжи'),
    ('LANG', 'str', 'Как правильно пишется: «нимец» или «немец»?', 'немец'),
    ('LANG', 'str', 'Как правильно пишется: «капучина» или «капучино»?', 'капучино'),
]

# ---------------- ГЕЙТЫ (известные ответы, до записи) ----------------
v3 = json.load(open(SRC))
canon = hashlib.sha256(json.dumps(v3, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
assert canon == V3_CANON, f'v3 canon {canon[:16]} != frozen'
old = v3['items']
assert len(old) == 80, len(old)
# шаблон: все v3-предметы ходят по TEMPLATE (иначе B5 не определена)
bad_tpl = [it['i'] for it in old if it['prompt'] != TEMPLATE.format(q=it['q'])]
assert not bad_tpl, f'B5: v3 prompt != шаблон: {bad_tpl[:5]}'
assert len(NEW) == 30, len(NEW)
from collections import Counter
cnt = Counter(n[0] for n in NEW)
assert cnt == Counter({'KNOW': 9, 'RIDD': 7, 'CODE': 7, 'LANG': 7}), cnt
qs = [it['q'] for it in old] + [n[2] for n in NEW]
assert len(qs) == len(set(qs)), 'дубликаты вопросов'
for facet, gt, q, gold in NEW:
    assert gold and gold == gold.strip().lower(), f'B2: gold {gold!r}'
    if gt == 'num':
        int(gold)  # num — целое; B3 к num НЕ применяется: цифры внутри trace-кода —
        # вход задачи, а не утечка ответа (утечка num = золотой ответ, напечатанный
        # в условии как print(...) — исключено конструированием, проверено автором)
    else:
        if facet != 'LANG':
            # B3 для str: RIDD/KNOW/CODE. Для LANGgold-variant'ов в вопросе —
            # сама задача (выбор написания), утечка неотстранима конструктивно; B4
            # (уникальность) там и работает.
            assert fold(gold) not in fold(q), f'B3: утечка gold={gold!r} в q={q[:40]!r}'
        assert gold.isalpha() or all(c.isalpha() or c == '-' for c in gold), f'B2 str-gold {gold!r}'
# num-предметы v3 совпадают по формату (не сломать скоринг)
for it in old:
    if it['gtype'] == 'num':
        int(float(it['gold']))

items = [dict(it) for it in old]
for k, (facet, gt, q, gold) in enumerate(NEW):
    items.append({'i': 80 + k, 'facet': facet, 'q': q, 'gold': gold, 'gtype': gt,
                  'prompt': TEMPLATE.format(q=q)})
assert [it['i'] for it in items] == list(range(110))
bank = {'kind': 'vf_bank_v31', 'based_on': 'vf_bank_v3', 'v3_canon_sha': canon,
        'n': len(items), 'items': items}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
tmp = OUT + '.tmp'
with open(tmp, 'w') as f:
    json.dump(bank, f, ensure_ascii=False, indent=1)
os.replace(tmp, OUT)
raw = open(OUT, 'rb').read()
print('@@LINE BANK_V31 | n=%d facets=%s file_sha=%s' % (
    len(items), dict(Counter(it['facet'] for it in items)),
    hashlib.sha256(raw).hexdigest()))
print('@@LINE BANK_V31_CANON |', hashlib.sha256(
    json.dumps(bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest())
print('VF_BANK_V31_DONE |', OUT)
