# -*- coding: utf-8 -*-
"""Пробер G3: разрешима ли проверка «число в paper обязано жить в артефактах».

Вопрос ставится машинно, потому что руками он решается неправильно: 6 млн чисел
в 435 артефактах покрывают числовую прямую настолько плотно, что «нашлось» само
по себе ничего не значит. Поэтому пробер считает не только «сколько чисел paper
найдено», но и **null-контроль** — как часто число ТОЙ ЖЕ точности, взятое
случайно, тоже находится. Отношение этих двух чисел и есть сила проверки.

Метод (границы сказаны вслух):
  * индекс — все числа из канона G6 (`results/**/*.json` + `*.json.gz`, без
    `results/**/store/**`); рекурсия по dict/list, bool исключён (в Python это int);
  * попадание — если в индексе есть значение |v - t| <= 0.5*10^-d для числа `t`
    с `d` знаками после точки, т.е. артефакт округляется ровно в напечатанное;
    отрицательные числа в paper проверяются и по индексу модулей (печать «-» и
    «+» одного и того же числа в карточках не различается последовательно);
  * null — то же самое для случайного числа с той же точностью и мантиссой в
    лог-диапазоне группы (seed=7, N=2000); это нижняя граница ложного попадания;
  * per-file вариант — тот же расчёт при индексе из ОДНОГО файла, который
    карточка называет (проверка «привязка к файлу спасает?»);
  * sha-якоря — токены `[0-9a-f]{16}` из карточек `docs/ref-exp.md`,
    разрешённые в фактический sha256[:16] файла репозитория: это единственная
    проверка с нулевым null из найденных (либо хеш совпал, либо нет). Часть
    цитат — не хеши файлов, а фингерпринты AT8 (math/code/chat/wiki), поэтому
    пробер их честно считает неразрешёнными, а не «битыми».

Запуск: .venv/bin/python experiments/_audit_checks/paper_numbers_probe.py
Пишет:  результаты в stdout (человекочитаемо) и, при --json PATH, те же числа
        в JSON (через tools/artifact_io.dump_json_atomic — allow_nan=False).
Замер 2026-11-20: индекс 5 979 771 число / 435 файлов / 47.8 МБ, 24 с.
"""

import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(REPO, 'docs', 'paper.md')
CARDS = os.path.join(REPO, 'docs', 'ref-exp.md')
NUM_RE = re.compile(r'(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?')
SHA16_RE = re.compile(r'\b[0-9a-f]{16}\b')
SEED = 7
NULL_N = 2000


def canon_files():
    """Канон G6: JSON-артефакты без store-кэшей (те — предмет G7)."""
    paths = glob.glob(os.path.join(REPO, 'results', '**', '*.json'), recursive=True)
    paths += glob.glob(os.path.join(REPO, 'results', '**', '*.json.gz'), recursive=True)
    return sorted(p for p in paths if '/store/' not in p.replace(os.sep, '/'))


def load_numbers(path):
    """Все конечные числа из JSON-файла (рекурсия; bool не число)."""
    opener = gzip.open if path.endswith('.gz') else open
    try:
        with opener(path, 'rt', encoding='utf-8') as fh:
            doc = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError, EOFError):
        return []
    out = []

    def walk(node):
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            out.append(node)
        elif isinstance(node, dict):
            for val in node.values():
                walk(val)
        elif isinstance(node, list):
            for val in node:
                walk(val)

    walk(doc)
    return out


def make_hit(abs_arr, signed_arr):
    """Попадание: значение в допуске округления до напечатанного числа."""
    def hit(value, tol):
        for arr in (signed_arr, abs_arr):
            lo = np.searchsorted(arr, value - tol, 'left')
            hi = np.searchsorted(arr, value + tol, 'right')
            if hi > lo:
                return True
        return False
    return hit


def abs_decimals(tok):
    """Сколько знаков после точки у числа в АБСОЛЮТНОЙ записи.

    Для `2.86e-06` это 8, а не 2: точность печати задаёт мантисса и экспонента
    вместе, иначе допуск выходит в 10^|exp| раз шире реального (первая версия
    пробера именно так и врала).
    """
    if 'e' in tok.lower():
        mantissa, exp = re.split('[eE]', tok)
        frac = len(mantissa.split('.')[1]) if '.' in mantissa else 0
        return frac - int(exp)
    return len(tok.split('.')[1])


def paper_tokens():
    with open(PAPER, encoding='utf-8') as fh:
        text = fh.read()
    return text, set(NUM_RE.findall(text))


def per_precision(tokens, hit):
    """По каждой точности: сколько чисел paper нашлось и null-контроль."""
    rows = []
    rnd = random.Random(SEED)
    for prec in sorted({abs_decimals(t) for t in tokens}):
        group = [float(t) for t in tokens if abs_decimals(t) == prec]
        tol = 0.5 * 10.0 ** -prec
        found = sum(1 for v in group if hit(v, tol))
        logs = [np.log10(abs(v)) for v in group if v != 0.0]
        lo, hi = min(logs), max(logs)
        null_hits = 0
        for _ in range(NULL_N):
            if hit(round(10 ** rnd.uniform(lo, hi), prec), tol):
                null_hits += 1
        rows.append({'precision': prec, 'paper': len(group), 'found': found,
                     'null_frac': null_hits / NULL_N,
                     'log10_range': [round(lo, 2), round(hi, 2)]})
    return rows


def sha_anchors():
    """sha256[:16] из карточек -> фактический файл репозитория (нулевой null)."""
    with open(CARDS, encoding='utf-8') as fh:
        quoted = sorted(set(SHA16_RE.findall(fh.read())))
    patterns = ['experiments/**/*.py', 'docs/**/*.md', 'results/**/*.log',
                'results/**/*.md', 'results/**/*.json', 'results/**/*.json.gz',
                'logs/**/*', 'tools/**/*.py']
    files = []
    for pat in patterns:
        files += [f for f in glob.glob(os.path.join(REPO, pat), recursive=True)
                  if os.path.isfile(f) and os.path.getsize(f) < 80_000_000]
    index = {}
    for path in files:
        try:
            with open(path, 'rb') as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()[:16]
        except OSError:
            continue
        index.setdefault(digest, []).append(os.path.relpath(path, REPO))
    resolved = {h: index[h] for h in quoted if h in index}
    return {'quoted': quoted, 'resolved': resolved,
            'unresolved': [h for h in quoted if h not in index],
            'scanned_files': len(files)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--json', default=None, help='куда положить JSON-результат')
    args = ap.parse_args(argv)

    files = canon_files()
    numbers = np.array([v for p in files for v in load_numbers(p)
                        if isinstance(v, (int, float)) and np.isfinite(v)], dtype=np.float64)
    signed = np.sort(numbers)
    abs_arr = np.sort(np.abs(numbers))
    report = {'paper_bytes': None, 'index_files': len(files),
              'index_numbers': int(numbers.size),
              'index_mb': round(numbers.nbytes / 1e6, 1)}
    print(f"индекс: файлов={report['index_files']} чисел={report['index_numbers']} "
          f"объём={report['index_mb']} МБ", flush=True)

    text, tokens = paper_tokens()
    report['paper_bytes'] = len(text)
    report['paper_lines'] = text.count('\n')
    report['paper_tokens'] = len(tokens)
    decimal = {t for t in tokens if '.' in t or 'e' in t.lower()}
    report['paper_decimal_tokens'] = len(decimal)
    print(f"paper: байт={len(text)} строк={report['paper_lines']} "
          f"токенов={len(tokens)} из них дробных={len(decimal)}", flush=True)

    hit_all = make_hit(abs_arr, signed)
    rows_all = per_precision(decimal, hit_all)
    report['whole_corpus'] = rows_all
    print("\nвесь канон (сравнение с null):")
    for row in rows_all:
        print(f"  точность {row['precision']}: paper {row['found']}/{row['paper']}"
              f"  null {100 * row['null_frac']:.1f}%")

    per_file = []
    for name in ('results/e94/Q1.json', 'results/e94/S6.json',
                 'results/e94/S4d.json', 'results/exp45g_cut_stability.json'):
        path = os.path.join(REPO, name)
        if not os.path.exists(path):
            continue
        vals = np.array([v for v in load_numbers(path) if np.isfinite(v)], dtype=np.float64)
        hit_one = make_hit(np.sort(np.abs(vals)), np.sort(vals))
        row = {'file': name, 'numbers': int(vals.size), 'by_precision': []}
        for prec in (2, 3, 4, 5):
            tol = 0.5 * 10.0 ** -prec
            rnd = random.Random(SEED)
            nulls = sum(1 for _ in range(NULL_N)
                        if hit_one(round(10 ** rnd.uniform(-7, 1), prec), tol))
            row['by_precision'].append({'precision': prec, 'null_frac': nulls / NULL_N})
        per_file.append(row)
        print(f"  один файл {name} ({row['numbers']} чисел): "
              + ', '.join(f"p{r['precision']} null {100 * r['null_frac']:.1f}%"
                          for r in row['by_precision']))
    report['per_file'] = per_file

    anchors = sha_anchors()
    report['sha_anchors'] = anchors
    print(f"\nsha-якоря: цитат={len(anchors['quoted'])} "
          f"разрешилось={len(anchors['resolved'])} "
          f"не разрешилось={len(anchors['unresolved'])} "
          f"(просканировано файлов={anchors['scanned_files']})")
    for digest, paths in list(anchors['resolved'].items()):
        print(f"  {digest} -> {paths[0]}")

    if args.json:
        sys.path.insert(0, os.path.join(REPO, 'tools'))
        from artifact_io import dump_json_atomic
        dump_json_atomic(report, args.json)
        print(f"\nартефакт: {args.json}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
