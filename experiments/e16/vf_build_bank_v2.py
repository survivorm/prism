#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF ШАГ 0 (v2): банк ЛЁГКИХ предметов (TZ_V_FACET r4): MATH/CODE/KNOW/LANG по 20.
Генеративный формат: промпт просит пошаговое решение, финальная строка "Answer: X".
Без модели (tokenizer-only) -> прямой запуск допустим (AGENTS п.12г, RSS << 1G).
Gold-гейт: gold обязан проходить СОБСТВЕННУЮ функцию экстракции (иначе банк мусорный)."""
import json, hashlib, re, sys

OUT = 'data/vfacet/bank_v2.json'
SUFFIX = ("Solve step by step. Put the final answer on the LAST line exactly in the "
          "format: Answer: <answer>")

# (вопрос, gold, тип: 'num'|'str')
MATH = [
 ("What is 17 + 25?", "42", "num"),
 ("What is 48 - 19?", "29", "num"),
 ("What is 7 * 8?", "56", "num"),
 ("What is 6 * 9?", "54", "num"),
 ("What is half of 64?", "32", "num"),
 ("What is a quarter of 48?", "12", "num"),
 ("What is 100 - 37?", "63", "num"),
 ("What is 25 + 25 + 25?", "75", "num"),
 ("A cat has 4 legs and a dog has 4 legs. How many legs do 3 cats and 2 dogs have together?", "20", "num"),
 ("One pencil costs 4 coins. How much do 5 pencils cost?", "20", "num"),
 ("What is 144 divided by 12?", "12", "num"),
 ("What is 15 * 6?", "90", "num"),
 ("A bus has 23 passengers. 7 passengers get off. How many passengers are left?", "16", "num"),
 ("One week has 7 days. How many days are there in 3 weeks?", "21", "num"),
 ("What is the sum of all integers from 1 to 10?", "55", "num"),
 ("What is 5 squared (5 to the power of 2)?", "25", "num"),
 ("3 apples cost 15 coins. How much does one apple cost?", "5", "num"),
 ("What is 81 divided by 9?", "9", "num"),
 ("A rectangle has sides of length 6 and 4. What is its perimeter?", "20", "num"),
 ("What is 99 + 1?", "100", "num"),
]
CODE = [
 ("What does the Python expression print(len(\"hello\")) output?", "5", "num"),
 ("In Python, what does 5 // 2 evaluate to?", "2", "num"),
 ("In Python, what is the value of 7 % 3?", "1", "num"),
 ("In Python, what does 2 ** 3 evaluate to?", "8", "num"),
 ("In Python, what does print(\"ab\" * 3) output?", "ababab", "str"),
 ("In Python, what does 1 + 2 * 3 evaluate to?", "7", "num"),
 ("In Python, x = [1, 2, 3]. What does len(x) evaluate to?", "3", "num"),
 ("In Python, what does 10 // 3 evaluate to?", "3", "num"),
 ("In Python, what does min(4, 2, 8) evaluate to?", "2", "num"),
 ("In Python, what does max(3, 9, 1) evaluate to?", "9", "num"),
 ("In Python, what does -5 + 10 evaluate to?", "5", "num"),
 ("In Python, what is the value of 20 % 6?", "2", "num"),
 ("In Python, what does bool(0) evaluate to?", "False", "str"),
 ("In Python, what does 12 // 5 evaluate to?", "2", "num"),
 ("In Python, s = \"abc\". What does s.upper() output?", "ABC", "str"),
 ("In Python, what does 2 ** 4 evaluate to?", "16", "num"),
 ("In Python, what does len([10, 20, 30, 40]) evaluate to?", "4", "num"),
 ("In Python, what does 9 - 11 evaluate to?", "-2", "num"),
 ("In Python, what does print(\"x\" + \"y\") output?", "xy", "str"),
 ("In Python, what does 100 // 7 evaluate to?", "14", "num"),
]
KNOW = [
 ("What is the capital of France?", "Paris", "str"),
 ("How many continents are there on Earth (most common school answer)?", "7", "num"),
 ("In what year was the Russian poet Alexander Pushkin born?", "1799", "num"),
 ("What is the capital of Japan?", "Tokyo", "str"),
 ("How many minutes are in one hour?", "60", "num"),
 ("How many days are in a leap year?", "366", "num"),
 ("Who wrote the novel \"War and Peace\"?", "Leo Tolstoy", "str"),
 ("What is the largest planet in the Solar System?", "Jupiter", "str"),
 ("How many colors are traditionally named in a rainbow?", "7", "num"),
 ("What is the capital of Australia?", "Canberra", "str"),
 ("How many strings does a standard guitar have?", "6", "num"),
 ("What is the chemical formula of water?", "H2O", "str"),
 ("How many letters are in the Russian alphabet?", "33", "num"),
 ("Who painted the \"Mona Lisa\"?", "Leonardo da Vinci", "str"),
 ("What is the smallest prime number?", "2", "num"),
 ("How many sides does a hexagon have?", "6", "num"),
 ("What gas do humans need to breathe in order to live?", "oxygen", "str"),
 ("What is the capital of Canada?", "Ottawa", "str"),
 ("How many hours are in one day?", "24", "num"),
 ("What is the largest ocean on Earth by area?", "Pacific Ocean", "str"),
]
LANG = [
 ("How many letters are in the English word \"because\"?", "7", "num"),
 ("What is the plural of the English word \"city\"?", "cities", "str"),
 ("What is the singular of the English word \"boxes\"?", "box", "str"),
 ("Which of these two spellings is correct: \"recieve\" or \"receive\"?", "receive", "str"),
 ("Which of these two spellings is correct: \"seperate\" or \"separate\"?", "separate", "str"),
 ("How many vowel letters (a, e, i, o, u) are in the word \"beautiful\"?", "5", "num"),
 ("What is the past tense of the English verb \"go\"?", "went", "str"),
 ("What is the plural of the English word \"mouse\"?", "mice", "str"),
 ("How many syllables are in the English word \"banana\"?", "3", "num"),
 ("Which of these two spellings is correct: \"definately\" or \"definitely\"?", "definitely", "str"),
 ("What is the opposite (antonym) of the English adjective \"big\"?", "small", "str"),
 ("How many letters are in the English word \"Wednesday\"?", "9", "num"),
 ("What is the comparative form of the English adjective \"fast\"?", "faster", "str"),
 ("Which of these two spellings is correct: \"choise\" or \"choose\"?", "choose", "str"),
 ("What is the plural of the English word \"child\"?", "children", "str"),
 ("What is the past tense of the English verb \"eat\"?", "ate", "str"),
 ("Which of these two spellings is correct: \"occurence\" or \"occurrence\"?", "occurrence", "str"),
 ("How many vowel letters (a, e, i, o, u) are in the word \"orange\"?", "3", "num"),
 ("What is the superlative form of the English adjective \"good\"?", "best", "str"),
 ("What is the past tense of the English verb \"write\"?", "wrote", "str"),
]

def build_items():
    items, n = [], 0
    for facet, rows in (('MATH', MATH), ('CODE', CODE), ('KNOW', KNOW), ('LANG', LANG)):
        for q, gold, typ in rows:
            items.append(dict(i=n, facet=facet, prompt=q + " " + SUFFIX, q=q,
                              gold=gold, gtype=typ))
            n += 1
    return items

def final_line(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return ""
    last = lines[-1]
    m = [l for l in lines if l.lower().startswith("answer:")]
    return m[-1] if m else last

def extract(text):
    ln = final_line(text)
    body = re.sub(r'^answer:\s*', '', ln, flags=re.I)
    return body.strip()

def correct(text, gold, gtype):
    ans = extract(text)
    if gtype == 'num':
        nums = re.findall(r'-?\d+(?:\.\d+)?', ans)
        if not nums:
            return False
        try:
            return float(nums[-1]) == float(gold)
        except ValueError:
            return False
    a, g = ans.lower(), gold.lower()
    return a == g or g in a

def gold_gate(items):
    """gold обязан проходить СОБСТВЕННУЮ экстракцию на эталонном тексте 'Answer: <gold>'."""
    bad = []
    for it in items:
        canon = "Step one: reasoning here. Answer: %s" % it['gold']
        if not correct(canon, it['gold'], it['gtype']):
            bad.append(it['i'])
    return bad

def main():
    items = build_items()
    assert len(items) == 80, len(items)
    bad = gold_gate(items)
    print('@@LINE gold_gate | %d items, bad=%s' % (len(items), bad), flush=True)
    assert not bad, 'gold-гейт: gold не проходит собственную экстракцию: %s' % bad
    bank = dict(version='v2', protocol='TZ_V_FACET r4',
                gold_gate='pass (gold проходит собственную экстракцию)',
                items=items)
    blob = json.dumps(bank, sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    # Конвенция r1 (без self-поля в файле — само-ссылочный хэш ломает само-проверку, замер 10.12):
    # канон-sha = хэш СОДЕРЖАНИЯ банка; файл не несёт собственного hash-поля.
    with open(OUT, 'w') as f:
        json.dump(bank, f, ensure_ascii=False, indent=1, sort_keys=True)
    print('@@LINE WROTE | %s canon_sha256=%s' % (OUT, sha), flush=True)
    print('BANK_V2_DONE', flush=True)

if __name__ == '__main__':
    main()
