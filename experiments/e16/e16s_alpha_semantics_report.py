#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e16s_alpha_semantics_report.py — disk-only реанализ артефакта sb8_alpha_semantics.json.

Зачем (норма AGENTS п.23: «число без кода не публикуется»). Все величины, которые я вписала в
диспозиции и в ТЗ AB-BENCH, до этого момента доставались инлайн-однострочниками — т.е. кода,
которым они получены, на диске не было. Этот скрипт — постоянный источник этих чисел:
читает ТОЛЬКО results/E16s/sb8_alpha_semantics.json, ничего не считает по моделям, печатает
таблицу с ключами артефакта и пишет свой маленький отчёт-артефакт.

Три класса проверок, ответы для первых двух зафиксированы ДО данных (п.11d):

  HARD (тождества/консистентность внутри артефакта — падают до таблицы):
    A  опубликованный порог == первое пересечение power>=0.8, пересчитанное из ОПУБЛИКОВАННОЙ
       кривой мощности этого же артефакта (ловит «порог из более старой ревизии, кривая из новой»);
    B  alpha_min80_mean_channel == round(2.801585 * se/|mu_d|, 4) (константа = z_{0.975}+z_{0.80},
       зафиксирована до данных; se и mu_d — из артефакта);
    C  gates.failed пуст;
    D  G1 null FPR и G4 diff-null в полосе [0.03,0.07]; G3c_scale_power == 1.0;
       G3_shift_identity и G3d_scale_identity == 0 (допуск по факту: они float64-тождества);
    E  цена float32-хранения scale_f32_gap <= 0.01 * null_sd (порог 1% зафиксирован до данных;
       смысл: тождества держатся с точностью, на порядки меньше шума null);
    F  провенанс: meta.script_sha восстанавливается из git (перебором коммитов пути),
       иначе это P3-класс из прецедента sb5_r5.

  WARN (пересечение документов с артефактом — этот скрипт НЕ судит, только печатает кандидаты):
    для каждой строки названных документов, которая ссылается на `layers.<L>.<key>` (или `*`)
    и содержит десятичные литералы: литерал сверяется со значением(ями) артефакта по ключу.
      MISMATCH — литерал близок к значению (<=30% относительно) но НЕ совпадает на своей точности;
      COARSE   — совпадает, но точнее литерал не написан, а значение от него отличается
                 (ровно канал «1.0» вместо 1.0102, замечание B1 ревьюера гейта G8);
      COARSE_WILDCARD — то же, но ссылка ведёт на несколько слоёв/точек сетки (`layers.*.…`,
                 `…mix.*.power`): «0.3» из {0.4, 0.3, …} — нормальная запись одного из значений,
                 класс информационный, иначе шум заглушит COARSE;
      UNCITED  — числовая строка без разрешимой ссылки на артефакт (долг покрываемости).
  `*` разрешается на любом уровне пути; сверяются ТОЛЬКО десятичные литералы — «порог = None»
  и текстовые предикаты кодом не покрываются (печётся отдельной строкой в выводе).

  САМОТЕСТЫ (обязаны исполняться до таблицы; `--selftest` — только они, без артефакта):
    selftest_print — печать через единственный путь row_str: 9 слотов/9 полей, None и 1.19e-07
      формуются, ширина строки = ширине заголовка. Поймало TypeError на None (у mix-порога он во
      всех слоях) — прогон бы умер на печати;
    selftest_mutation — мутации обязаны убивать selftest_print, иначе это моя тавтология
      (прецедент G3b: max|0-0| не мог краснеть);
    selftest_resolve — разрешатель ссылок по известным ответам; поймало, что форма
      `layers.18.mix.*.power` давала [] — т.е. цитата в доке не проверялась молча.

  Граница честности (обязана печататься): скрипт гарантирует совпадение ЧИСЛА с АРТЕФАКТОМ и
  внутреннюю консистентность, но НЕ проверяет объект и предикат утверждения. Фраза «|Q8| ниже
  seed-пола» при верных 0.0068 и 0.0036 прошла бы все проверки ниже — этот класс остаётся
  внешнему ревью (AGENTS п.11e, прецедент 16.12).

Запуск: ./run_one.sh sb8_alpha_report .venv/bin/python experiments/e16/e16s_alpha_semantics_report.py
Только печатные самотесты (без артефакта): тот же скрипт с --selftest.
RSS < 100 МБ (читает 23 КБ JSON), моделей не грузит.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "results/E16s/sb8_alpha_semantics.json"
OUT = REPO / "results/E16s/sb8_alpha_report.json"
LAYERS = ["4", "8", "12", "18", "23"]
ALPHA_MIN80_K = 2.801585          # z_{0.975} + z_{0.80}, зафиксировано до данных
POWER_TARGET = 0.80
NULL_BAND = (0.03, 0.07)
F32_REL_TOL = 0.01                # цена float32 не больше 1% шума null
DOCS = [
    "docs/dynamic/ASK_OUTSIDE_STUCKPOINTS_DISPOSITION_R1.md",
    "docs/dynamic/ALPHA_SEMANTICS_CODE_ART_DISPOSITION_R1.md",
    "docs/TZ_E16S_SB8_ABSBENCH.md",
]
NEAR_REL = 0.30                   # «близок к значению» для класса MISMATCH
REL_MATCH = 0.05                  # дальше 5 % — уже другое число (иначе «0.1» = 0.083)
REL_INFO = 0.005                  # потерано >0.5 % точности — литерал стоит уточнить (COARSE)
HALF_ULP = 0.5                    # совпадение в половине последнего разряда литерала
# Шаблоны таблицы — с КОНСТОЙ слотов: два первых прогона умерли на рассинхроне формата
# (10 слотов против 9 полей, потом 'e' на строке), т.е. печатающий код обязан проверяться
# до данных (AGENTS п.11d: гейт с ответом, известным заранее).
FMT_HDR = "{:<4}" + "{:>12}" * 6 + "{:>21}{:>21}"
FMT_ROW = "{:<4}" + "{:>12}" * 5 + "{:>12.2e}" + "{:>21}{:>21}"
HDR = ("L", "alpha_min80", "recomp", "diff80", "mix80", "null_sd",
       "f32_gap", "halves odd(mix/diff)", "halves even(mix/diff)")


def cell(x):
    """None (порог не достигнут в пределах сетки) обязан печататься, а не ронять .format:
    у alpha_detectable80_var_mix значение None во ВСЕХ слоях, на этом и упал прогон."""
    return "None" if x is None else x


def row_str(L, r):
    """Единственный путь печати строки — его же гоняет selftest_print (тот же код, не копия)."""
    return FMT_ROW.format(
        L, cell(r["alpha_min80_mean_channel"]), cell(r["alpha_min80_recomputed"]),
        cell(r["alpha_detectable80_var_diff"]), cell(r["alpha_detectable80_var_mix"]),
        cell(r["null_sd"]), cell(r["scale_f32_gap"]),
        f"{r['halves']['odd']['mix']}/{r['halves']['odd']['diff']}",
        f"{r['halves']['even']['mix']}/{r['halves']['even']['diff']}")

fails, warns, flags = [], [], []


def die(msg):
    print(f"FATAL {msg}")
    sys.exit(1)


def sha256_file(path):
    return subprocess.run(["sha256sum", str(path)], capture_output=True,
                          text=True).stdout.split()[0]


def git_blob_sha(commit, rel):
    """sha256 содержимого файла в коммите (пустая строка, если коммита/пути нет)."""
    p = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=str(REPO),
                       capture_output=True)
    if p.returncode != 0:
        return ""
    import hashlib
    return hashlib.sha256(p.stdout).hexdigest()


def lit_decimals(lit):
    return len(lit.split(".")[1]) if "." in lit else 0


def lit_matches(lit, val):
    """«Это то же число»: литерал обязан лежать в HALF_ULP последнего разряда И не отличаться
    больше чем на REL_MATCH. Прежняя версия сравнивала round(val, dec) и на round-half-even
    Python'а ловила законное «0.119» против 0.1185 (MISMATCH без вины). Нижняя граница REL_MATCH
    нужна, чтобы «0.1» не признавалось совпавшим с 0.083 — это и есть канал прачечной точности.
    Оба правила — именованные константы: иначе мутационный тест не может их пощупать
    (первая версия мутации тыкала в REL_MATCH и была бессильна: для «0.10»/0.083 связывающей
    оказалась пол-ulp-проверка, и мутация ничего не меняла)."""
    dec = lit_decimals(lit)
    x, v = float(lit), float(val)
    if abs(v - x) > HALF_ULP * 10.0 ** (-dec) + 1e-12:
        return False
    return abs(v - x) <= REL_MATCH * abs(v)


def classify(val, lit, labels):
    """Единственный путь классификации (его же гоняет selftest_classify — не копия).
    GRID_LABEL: литерал — имя точки сетки (alpha=0.10), а не заявленное значение: на строках
    вида «мощность 0.083 / 0.163 / 0.302 при alpha 0.05/0.10/0.15» сверщик без этого правила
    принимает метки сетки за значения и даёт 3 ложных MISMATCH из 5 (замер первого прогона)."""
    x = float(lit)
    if any(abs(x - g) < 1e-12 for g in labels):
        return "GRID_LABEL"
    if lit_matches(lit, val):
        rel = abs(float(val) - x) / abs(float(val)) if val else 0.0
        return "COARSE" if rel > REL_INFO else "OK"
    return "MISMATCH"


def numeric_leaves(node, bag):
    if isinstance(node, dict):
        for v in node.values():
            numeric_leaves(v, bag)
    elif isinstance(node, list):
        for v in node:
            numeric_leaves(v, bag)
    elif isinstance(node, bool):
        pass
    elif isinstance(node, (int, float)):
        bag.append(float(node))
    return bag


def walk(node, parts, i, out, labels=None):
    """Спуск по путям, где КЛЮЧИ МОГУТ СОДЕРЖАТЬ ТОЧКИ (сетка alpha: '0.3', '0.05').
    Простой `split('.')` даёт путь layers/18/diff/0/3/power и молча не находит значение —
    это и ловил selftest_resolve. Поэтому сопоставление «самое длинное ключевое слово вперёд»,
    а `*` раскрывается на любом уровне."""
    if i == len(parts):
        numeric_leaves(node, out)
        return True
    if not isinstance(node, dict):
        return False
    for j in range(len(parts), i, -1):          # самые длинные сегменты раньше
        key = ".".join(parts[i:j])
        found = False
        if key == "*":
            for k, v in node.items():
                if labels is not None:
                    try:
                        labels.add(float(k))
                    except ValueError:
                        pass
                found = walk(v, parts, j, out, labels) or found
        elif key in node:
            found = walk(node[key], parts, j, out, labels)
        if found:
            return True
    return False


def resolve(art, ref, want_labels=False):
    """`layers.18.diff.0.3.power` / `layers.*.alpha_min80_mean_channel` -> список чисел.
    `*` понимается на ЛЮБОМ уровне пути, не только сразу после `layers`: форма
    `layers.18.mix.*.power` (звёздочка по сетке alpha) обязана разрешаться, иначе строка выглядит
    процитированной, попадает в `n_uncited` и НИКЕМ не проверяется (дыра покрытия, найдена
    собственным прогоном этого реанализа: покрываемость 7/244)."""
    parts = ref.split(".")
    if parts[0] != "layers" or len(parts) < 3:
        return []
    idx = parts[1]
    layer_keys = LAYERS if idx == "*" else ([idx] if idx in art["layers"] else [])
    if not layer_keys:
        return []
    out = []
    labels = set() if want_labels else None
    for L in layer_keys:
        walk(art["layers"][L], parts[2:], 0, out, labels)
    return (out, labels) if want_labels else out


KEY_RE = re.compile(r"layers\.(?:\*|\d+)(?:\.[A-Za-z0-9_*{}.,-]+)?")
NUM_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.])|(?<![\w.])\d+(?![\w.])")


def scan_docs(art):
    """Пересечение числовых литералов документов со значениями артефакта (WARN-класс)."""
    n_lines = n_uncited = 0
    for rel in DOCS:
        path = REPO / rel
        if not path.exists():
            warns.append(f"док не найден: {rel}")
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            lits = NUM_RE.findall(line)
            if not lits:
                continue
            refs = []
            for m in KEY_RE.finditer(line):
                for piece in re.split(r"\s*,\s*", m.group(0)):
                    refs.append(piece)
            vals, labels = [], set()

            def add(ref):
                """Один канал ссылки: пустое разрешение НЕ должно уронить разбор
                (resolve возвращает [] вместо None, иначе unpack падает на первой же
                не-ссылке) -- поэтому проверка идёт ДО распаковки."""
                got = resolve(art, ref, want_labels=True)
                if not got:
                    return
                vv, ll = got
                vals.extend(vv)
                labels.update(ll)   # |= не работает: это локальная привязка в замыкании (UnboundLocalError)
            # широкая ссылка: ноль в пороге не считается laundering (см. COARSE_WILDCARD)
            wide = any(".*" in r for r in refs)
            for r in refs:
                # {a,b}-раскрытие внутри ссылки
                for br in re.finditer(r"\{([^}]*)\}", r):
                    for alt in br.group(1).split(","):
                        add(r[:br.start()] + alt.strip() + r[br.end():])
                add(re.sub(r"\{[^}]*\}", "0", r))
            if not vals:
                n_lines += 1
                n_uncited += 1
                continue
            n_lines += 1
            for lit in lits:
                near = [v for v in vals
                        if abs(v) > 0 and abs(v - float(lit)) <= NEAR_REL * abs(v)]
                if not near:
                    continue
                # classify — единственный путь (его же гоняет selftest_classify).
                # Приоритет оправдан: ссылка ведёт на несколько значений, и если ЛИТЕРАЛ
                # совпадает хотя бы с одним из них (OK/GRID_LABEL) — он невиновен.
                cs = [classify(v, lit, labels) for v in near]
                if "OK" in cs or "GRID_LABEL" in cs:
                    continue
                if "COARSE" in cs:
                    cls = "COARSE_WILDCARD" if wide else "COARSE"
                elif "MISMATCH" in cs:
                    cls = "MISMATCH"
                else:
                    continue
                flags.append({"class": cls, "doc": rel, "line": i,
                              "lit": lit, "vals": sorted(set(near))[:6]})
    return n_lines, n_uncited


def selftest_print():
    """Печатный код проверяется ДО данных, И ТЕМ ЖЕ кодом, которым печатается прогон.
    Ответ известен заранее: 9 полей, 9 слотов, None в mix80 печатается, ширина строки равна
    ширине заголовка. Поймано этим тестом: TypeError на None (у mix-порога он во всех слоях)."""
    fix = {"alpha_min80_mean_channel": 0.4091, "alpha_min80_recomputed": 0.4091,
           "alpha_detectable80_var_diff": 0.3, "alpha_detectable80_var_mix": None,
           "null_sd": 0.139, "scale_f32_gap": 1.19e-07,
           "halves": {"odd": {"mix": 1.0, "diff": None}, "even": {"mix": None, "diff": 0.5}}}
    if FMT_HDR.count("{") != len(HDR) or FMT_ROW.count("{") != 9:
        raise AssertionError(f"конта слотов: hdr={FMT_HDR.count('{')}/{len(HDR)} "
                             f"row={FMT_ROW.count('{')}/9")
    line = row_str("4", fix)
    if len(line) != len(FMT_HDR.format(*HDR)):
        raise AssertionError(f"ширина строки {len(line)} != ширины заголовка "
                             f"{len(FMT_HDR.format(*HDR))} — поля потеряны")
    if "None" not in line:
        raise AssertionError("None-порог не напечатался (молчание = потерянный столбец)")
    if "1.19e-07" not in line:
        raise AssertionError("научная нотация в f32_gap не печатается")
    if "1.0/None" not in line or "None/0.5" not in line:
        raise AssertionError("halves-колонки не напечатались")
    print("[selftest] печатный код: 9 полей / 9 слотов, None и 1.19e-07 формуются, "
          f"ширина {len(line)} == заголовку — OK")


def selftest_mutation():
    """Проверка, что selftest_print МОЖЕТ упасть. Без неё это моя тавтология — ровно тот класс,
    что сидел в G3b прод-скрипта (max|0-0| не мог краснеть). Ответ зафиксирован: обе мутации
    обязаны убить тест, иначе сам тест бессилен."""
    global FMT_ROW, cell
    keep_fmt, keep_cell = FMT_ROW, cell
    try:
        FMT_ROW = keep_fmt + "{:>5}"
        try:
            selftest_print()
            fell_fmt = False
        except AssertionError:
            fell_fmt = True
        if not fell_fmt:
            raise AssertionError("мутация 'лишний слот' не убивает selftest — тест бессилен")
    finally:
        FMT_ROW = keep_fmt
    try:
        cell = lambda x: x
        try:
            selftest_print()
            fell_none = False
        except TypeError:
            fell_none = True
        if not fell_none:
            raise AssertionError("мутация 'None печатается как есть' не убивает selftest")
    finally:
        cell = keep_cell
    print("[selftest] мутации: лишний слот -> AssertionError, None -> TypeError — "
          "тест способен падать (не тавтология)")


def selftest_classify():
    """Известные ответы на арифметике классификации (до пересечения с доками). Ловит и то,
    что сверщик слишком строг (законное «0.119» против 0.1185 стало MISMATCH из-за
    round-half-even), и то, что слишком добр («0.1» против 0.083 = канал прачечной точности),
    и ложный класс меток сетки (3 из 5 MISMATCH первого прогона)."""
    cases = [
        ((0.1185, "0.119", set()), "OK", "законное округление 4-го знака"),
        ((1.0102, "1.0", set()), "COARSE", "лаундеринг точности (ровно 16.12)"),
        ((0.3, "0.3", set()), "OK", "точное совпадение"),
        ((0.083, "0.10", set()), "MISMATCH", "не то число, а не округление"),
        ((0.083, "0.10", {0.05, 0.10, 0.15}), "GRID_LABEL", "метка сетки alpha"),
        ((0.4, "0.3", set()), "MISMATCH", "соседний шаг сетки не считается"),
        ((0.1185, "0.12", set()), "COARSE", "округление до 2 знаков теряет >0.5%"),
        ((0.18, "0.2", set()), "MISMATCH", "пол-ulp пропускает, REL_MATCH — нет"),
    ]
    for (args, want, why) in cases:
        got = classify(*args)
        if got != want:
            raise AssertionError(f"classify{args} = {got}, ждалось {want} ({why})")
    if lit_matches("1.0", 1.2):
        raise AssertionError("1.0 признано равным 1.2 — REL_MATCH слишком широк")
    # и этот тест обязан мочь упасть ДВУМЯ независимыми дозами: (1) REL_INFO=0.9 открывает
    # канал прачечной точности (COARSE-кейсы становятся OK); (2) HALF_ULP=0.0 требует побитового
    # совпадения (законное «0.119» против 0.1185 становится MISMATCH). Ответ зафиксирован:
    # обе дозы обязаны сломать хотя бы один эталонный кейс.
    def breaks(what, name, val):
        global REL_INFO, HALF_ULP
        keep = globals()[name]
        globals()[name] = val
        try:
            for (args, want, _why) in cases:
                if classify(*args) != want:
                    print(f"[selftest] мутация {what} ломает эталон ({args[1]} vs "
                          f"{args[0]}): {classify(*args)} != {want} — тест способен падать")
                    return True
            return False
        finally:
            globals()[name] = keep

    if not breaks("REL_INFO=0.9", "REL_INFO", 0.9):
        raise AssertionError("REL_INFO=0.9 не ломает классификацию — прачечная точности "
                             "не закрыта, тест бессилен")
    if not breaks("HALF_ULP=0.0", "HALF_ULP", 0.0):
        raise AssertionError("HALF_ULP=0.0 не ломает классификацию — тест бессилен")
    if not breaks("REL_MATCH=0.5", "REL_MATCH", 0.5):
        raise AssertionError("REL_MATCH=0.5 не ломает классификацию — тест бессилен")
    if classify(0.083, "0.10", set()) != "MISMATCH" or classify(1.0102, "1.0", set()) != "COARSE":
        raise AssertionError("после отката мутаций классификация не вернулась к эталону")
    print(f"[selftest] classify: {len(cases)} известных ответов совпали; три мутации "
          "ломают эталон, после отката — восстановлен — OK")


def selftest_resolve(art):
    """Известный ответ ДО таблицы (AGENTS п.11d): разрешатель ссылок обязан находить то, что
    цитируют доки. Поймано им же: форма `layers.18.mix.*.power` до правки давала [] — т.е.
    цитата в доке не проверялась молча. Ответы фиксированы по структуре артефакта: 11 точек
    сетки alpha, 5 слоёв, мусор обязан давать []."""
    cases = {
        "layers.18.mix.*.power": 11,      # 11 точек сетки alpha (структура сетки)
        "layers.*.alpha_min80_mean_channel": 5,
        "layers.*.null_sd": 5,            # ровно по одному на слой
        "layers.18.diff.0.3.power": 1,
        "layers.18.mix.0.7.power": 1,     # ключ сетки с точкой внутри
        "layers.*.diff.0.7.power": 5,
        "layers.99.null_sd": 0,           # несуществующий слой
        "layers.18.ne_cheto_takogo": 0,   # несуществующий ключ
    }
    for ref, want in cases.items():
        got = resolve(art, ref)
        if len(got) != want:
            raise AssertionError(f"resolve({ref}) дал {len(got)} значений, ждалось {want}")
    # Структурная инвариантность (ответ не зависит от данных): у halves ровно 2*2*5 = 20 слотов,
    # и число НЕ-null обязано дополнять число null-ов до 20. Считать «20 чисел» было бы
    # подгонкой ожидания под наблюдаемый ответ (в первом варианте я так и написала, и тест
    # упал: None числами не считаются).
    half_none = sum(1 for L in LAYERS for hh in ("odd", "even")
                    for kk in ("mix", "diff")
                    if art["layers"][L]["alpha_detectable80_halves"][hh][kk] is None)
    got = len(resolve(art, "layers.*.alpha_detectable80_halves"))
    if got + half_none != 20:
        raise AssertionError(f"halves: чисел {got} + None {half_none} != 20 слотов")
    grid = sorted(resolve(art, "layers.18.mix.*.power"))
    if grid != sorted(art["layers"]["18"]["mix"][a]["power"]
                      for a in art["layers"]["18"]["mix"]):
        raise AssertionError("wildcard-разрешение не совпало с явным обходом сетки (2-й канал)")
    print(f"[selftest] resolve: {len(cases)} кейсов, 2-й канал (явный обход) совпал — OK")


def main():
    selftest_print()
    selftest_mutation()
    selftest_classify()
    if not SRC.exists():
        die(f"нет артефакта {SRC}")
    art = json.loads(SRC.read_text(encoding="utf-8"))
    gates = art.get("gates", {})
    gv = gates.get("values", {})
    if art.get("meta", {}).get("smoke"):
        die("артефакт — смоук, реанализ публикаций по нему запрещён")
    selftest_resolve(art)
    if "--selftest" in sys.argv:
        print("SELFTEST_OK")
        return

    # ---- A: опубликованный порог против пересчёта из опубликованной кривой ----------
    tab = {}
    for L in LAYERS:
        lay = art["layers"][L]
        row = {}
        for kind, pub in (("diff", "alpha_detectable80_var_diff"),
                          ("mix", "alpha_detectable80_var_mix")):
            rec = None
            for a in sorted(lay[kind], key=float):
                if lay[kind][a]["power"] >= POWER_TARGET:
                    rec = float(a)
                    break
            if rec != lay[pub]:
                fails.append(f"A: L{L} {kind}: порог {lay[pub]} != пересечение {rec}")
            row[pub] = lay[pub]
            row[f"{kind}_power"] = {a: lay[kind][a]["power"]
                                    for a in sorted(lay[kind], key=float)}
        # ---- B: тождество средней руки ------------------------------------------------
        k = ALPHA_MIN80_K * lay["se_paired_mean"] / abs(lay["mu_d"])
        if abs(round(k, 4) - lay["alpha_min80_mean_channel"]) > 5e-5:
            fails.append(f"B: L{L} alpha_min80 {lay['alpha_min80_mean_channel']} != {k:.4f}")
        row["alpha_min80_mean_channel"] = lay["alpha_min80_mean_channel"]
        row["alpha_min80_recomputed"] = round(k, 4)
        row["halves"] = lay["alpha_detectable80_halves"]
        row["mu_d"] = lay["mu_d"]
        row["se_paired_mean"] = lay["se_paired_mean"]
        row["var_Q4"] = lay["var_Q4"]
        row["var_FP"] = lay["var_FP"]
        row["null_sd"] = lay["null_sd"]
        row["scale_f32_gap"] = lay["scale_f32_gap"]
        row["anchor_pair_f32"] = lay["anchor_pair_f32"]
        row["mix_gate2_resolvable"] = lay["mix_gate2_resolvable"]
        # ---- E: цена float32-хранения -------------------------------------------------
        if lay["scale_f32_gap"] > F32_REL_TOL * lay["null_sd"]:
            fails.append(f"E: L{L} scale_f32_gap {lay['scale_f32_gap']:.3e} > "
                         f"{F32_REL_TOL} * null_sd {lay['null_sd']}")
        tab[L] = row

    # ---- C/D: состояние гейтов прод-скрипта ------------------------------------------
    if gates.get("failed"):
        fails.append(f"C: gates.failed непуст: {gates['failed']}")
    for L in LAYERS:
        for g, band in (("G1_null_fpr", NULL_BAND), ("G4_diff_null", NULL_BAND)):
            v = gv.get(f"{g}_L{L}")
            if v is None:
                fails.append(f"D: гейт {g}_L{L} отсутствует в values")
            elif not (band[0] <= v <= band[1]):
                fails.append(f"D: {g}_L{L} = {v} вне полосы {band}")
        if gv.get(f"G3c_scale_power_L{L}") != 1.0:
            fails.append(f"D: G3c_scale_power_L{L} != 1.0")
        for g in ("G3_shift_identity", "G3d_scale_identity"):
            if gv.get(f"{g}_L{L}") != 0.0:
                fails.append(f"D: {g}_L{L} = {gv.get(f'{g}_L{L}')} != 0.0")

    # ---- F: провенанс прод-скрипта ----------------------------------------------------
    meta = art["meta"]
    rel_src = Path(meta["script_path"]).relative_to(REPO)
    rec = sha256_file(REPO / rel_src)
    prov = {"script_sha_artifact": meta["script_sha"], "script_sha_disk": rec,
            "disk_matches_artifact": rec == meta["script_sha"],
            "git_commit_artifact": meta.get("git_commit"), "reconstructed_from": None}
    if not prov["disk_matches_artifact"]:
        fails.append("F: script_sha артефакта != sha скрипта на диске")
    cands = [meta.get("git_commit") or ""] + subprocess.run(
        ["git", "log", "--format=%H", "--", str(rel_src)], cwd=str(REPO),
        capture_output=True, text=True).stdout.split()
    for c in cands:
        if c and git_blob_sha(c, str(rel_src)) == meta["script_sha"]:
            prov["reconstructed_from"] = c
            break
    if prov["reconstructed_from"] is None:
        fails.append("F: script_sha не восстанавливается ни из одного коммита пути")

    n_lines, n_uncited = scan_docs(art)

    print(f"[src] {SRC.name} revision={meta['machine']['revision']} "
          f"seed={meta['seed']} peak_rss={meta['peak_rss_gb']}GB "
          f"gates_failed={len(gates.get('failed', []))}")
    print("[провенанс] disk==artifact:%s восстановлен из commit=%s"
          % (prov["disk_matches_artifact"], str(prov["reconstructed_from"])[:12]))
    hdr = HDR
    if FMT_HDR.count("{") != len(hdr) or FMT_ROW.count("{") != 9:
        die(f"шаблон таблицы рассинхронизирован с данными: hdr={FMT_HDR.count('{')}/"
            f"{len(hdr)} row={FMT_ROW.count('{')}/9")
    print(FMT_HDR.format(*hdr))
    for L in LAYERS:
        print(row_str(L, tab[L]))
    print("[кривая L18] diff:", {a: tab["18"]["diff_power"][a]
                                 for a in tab["18"]["diff_power"]})
    print("[кривая L18] mix :", {a: tab["18"]["mix_power"][a]
                                 for a in tab["18"]["mix_power"]})
    print("[гейты прод-скрипта] G1_null_fpr:",
          {L: gv[f"G1_null_fpr_L{L}"] for L in LAYERS})
    print("[гейты прод-скрипта] G4_diff_null:",
          {L: gv[f"G4_diff_null_L{L}"] for L in LAYERS})
    print(f"[док-пересечение] строк с числами={n_lines} без разрешимой ссылки={n_uncited} "
          f"(покрываемость {1 - n_uncited / max(n_lines, 1):.2f})")
    bycls = {}
    for f in flags:
        bycls[f["class"]] = bycls.get(f["class"], 0) + 1
    print(f"[док-пересечение] классы: {bycls}")
    for f in flags:
        print(f"[{f['class']}] {f['doc']}:{f['line']} литерал {f['lit']} против "
              f"артефакта {f['vals']}")
    if not flags:
        print("[док-пересечение] MISMATCH/COARSE не найдено")
    print("[граница] проверено совпадение числа с артефактом; объект и предикат "
          "утверждения НЕ проверяются — это внешний ревью (AGENTS п.11e)")
    print("[граница] сверяются ТОЛЬКО десятичные литералы; утверждения вида «порог = None» "
          "и текстовые предикаты (ниже/выше/отличим) этим кодом НЕ покрываются")

    if fails:
        for f in fails:
            print("FAIL " + f)
        die(f"{len(fails)} жёстких проверок не прошло")

    OUT_OK = {
        "meta": {"script": "experiments/e16/e16s_alpha_semantics_report.py",
                 "script_sha": sha256_file(Path(__file__).resolve()),
                 "git_commit": subprocess.run(
                     ["git", "rev-parse", "HEAD"], cwd=str(REPO),
                     capture_output=True, text=True).stdout.strip(),
                 "source_artifact": str(SRC.relative_to(REPO)),
                 "source_artifact_sha": sha256_file(SRC),
                 "source_revision": meta["machine"]["revision"],
                 "constants": {"ALPHA_MIN80_K": ALPHA_MIN80_K,
                               "POWER_TARGET": POWER_TARGET,
                               "NULL_BAND": list(NULL_BAND),
                               "F32_REL_TOL": F32_REL_TOL,
                               "NEAR_REL": NEAR_REL},
                 "honesty": ("числа сверены с артефактом; объект/предикат утверждения "
                             "не проверяются — внешний ревью")},
        "layers": tab,
        "gates_hard": {"failed": fails, "n_checks": 4 * len(LAYERS) + 2},
        "doc_cross": {"n_numeric_lines": n_lines, "n_uncited": n_uncited,
                      "flags": flags, "docs": DOCS},
        "provenance": prov,
    }
    sys.path.insert(0, str(REPO / "tools"))
    import artifact_io
    artifact_io.dump_json_atomic(OUT_OK, OUT)
    print(f"[out] {OUT.relative_to(REPO)}")
    print("ALPHA_SEMANTICS_REPORT_DONE")


if __name__ == "__main__":
    main()
