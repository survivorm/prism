"""Общий гейт «числа в документах» (G8): литералы текста сверяются со значениями артефакта.

Вынесен из experiments/e16/e16s_alpha_semantics_report.py (function-by-function, тот же код:
resolve/classify/lit_matches/scan-цикл) — править сам скрипт запрещено (script_sha в провенансе
опубликованного артефакта results/E16s/sb8_alpha_report.json). Чистый python: только stdlib +
json артефакта; без абсолютных путей — модуль переезжает в Kaggle-бандл вместе с остальным
прism/.

Имена полей сводки (n_numeric_lines / n_uncited / flags) — ТЕ ЖЕ, что в doc_cross
опубликованного артефакта: золотой тест (SHA-проверка 245/233/2 флага) написан на них.
Классы флагов: OK / GRID_LABEL (не флагосятся), COARSE, COARSE_WILDCARD, MISMATCH.
Класс UNCITED — строка с числами без ни одной разрешимой ссылки (отдельный счётчик n_uncited,
в flags не попадает — так же, как в исходном скрипте).

Пороги — именованные константы, значения перенесены БЕЗ ИЗМЕНЕНИЙ (калибровка чужая, менять
задним числом нельзя; спор по NEAR_REL=0.30 зафиксирован в docs/dynamic/G8_GATE_R1.md).
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

# ---- те же именованные константы, те же значения (см. докстрингу модуля) ----
NEAR_REL = 0.30    # «близок к значению»: дальше — литерал не относится ни к одной ссылке
REL_MATCH = 0.05   # дальше 5 % — уже другое число (иначе «0.1» = 0.083)
REL_INFO = 0.005   # потеряно >0.5 % точности — литерал стоит уточнить (COARSE)
HALF_ULP = 0.5     # совпадение в половине последнего разряда литерала

# Канонический артефакт сверки (относительно root) — тот же, что сверял e16s-скрипт.
DEFAULT_ARTIFACT = "results/E16s/sb8_alpha_semantics.json"
LAYERS = ["4", "8", "12", "18", "23"]   # имена слоёв артефакта; НЕ менять молча

KEY_RE = re.compile(r"layers\.(?:\*|\d+)(?:\.[A-Za-z0-9_*{}.,-]+)?")
NUM_RE = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.])|(?<![\w.])\d+(?![\w.])")


@dataclasses.dataclass
class Finding:
    """Строка документа, попавшая под гейт. `line_text` нужен предикатам-подсказкам шага 3."""
    doc: str        # путь относительно root
    line: int       # номер строки, с 1
    lit: str        # проблемный числовой литерал
    class_: str     # COARSE | COARSE_WILDCARD | MISMATCH (OK/GRID_LABEL не флагосятся)
    vals: list      # ближайшие разрешённые значения артефакта (первые 6)
    line_text: str = ""


def load_artifact(root):
    """Канонический артефакт сверки; root — корень репо (без абсолютных путей в модуле)."""
    p = Path(root) / DEFAULT_ARTIFACT
    if not p.exists():
        p = Path(root).resolve() / DEFAULT_ARTIFACT
    if not p.exists():
        raise FileNotFoundError(DEFAULT_ARTIFACT)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ---- ядро: те же функции, что в e16s_alpha_semantics_report.py ----

def lit_decimals(lit):
    return len(lit.split(".")[1]) if "." in lit else 0


def lit_matches(lit, val):
    """«Это то же число»: литерал обязан лежать в HALF_ULP последнего разряда И не отличаться
    больше чем на REL_MATCH. Оба правила — именованные константы (мутационная пара в selftest:
    связывающим правилом бывает ЛЮБОЕ из двух — подмена константы обязана менять класс)."""
    dec = lit_decimals(lit)
    x, v = float(lit), float(val)
    if abs(v - x) > HALF_ULP * 10.0 ** (-dec) + 1e-12:
        return False
    return abs(v - x) <= REL_MATCH * abs(v)


def classify(val, lit, labels):
    """Единственный путь классификации. GRID_LABEL: литерал — имя точки сетки (alpha=0.10),
    а не заявленное значение; без этого правила метки сетки читаются как значения и дают
    ложные MISMATCH (замер первого прогона e16s)."""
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
    """Спуск по путям, где КЛЮЧИ МОГУТ СОДЕРЖАТЬ ТОЧКИ (сетка alpha: '0.3', '0.05');
    сопоставление «самое длинное ключевое слово вперёд», `*` раскрывается на любом уровне."""
    if i == len(parts):
        numeric_leaves(node, out)
        return True
    if not isinstance(node, dict):
        return False
    for j in range(len(parts), i, -1):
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
    `*` понимается на ЛЮБОМ уровне пути: форма `layers.18.mix.*.power` обязана разрешаться,
    иначе строка выглядит процитированной, попадает в n_uncited и никем не проверяется."""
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


def scan_line(art, rel, i, line):
    """Одна строка -> (is_numeric_line, is_uncited, [Finding]). Тот же цикл, что в
    scan_docs исходного скрипта (порядок документов = порядок flags — для бит-в-бит теста)."""
    lits = NUM_RE.findall(line)
    if not lits:
        return False, False, []
    refs = []
    for m in KEY_RE.finditer(line):
        for piece in re.split(r"\s*,\s*", m.group(0)):
            refs.append(piece)
    vals, labels = [], set()

    def add(ref):
        """Один канал ссылки: пустое разрешение НЕ роняет разбор (resolve -> [])."""
        got = resolve(art, ref, want_labels=True)
        if not got:
            return
        vv, ll = got
        vals.extend(vv)
        labels.update(ll)

    # широкая ссылка: ноль в пороге не считается laundering (см. COARSE_WILDCARD)
    wide = any(".*" in r for r in refs)
    for r in refs:
        # {a,b}-раскрытие внутри ссылки
        for br in re.finditer(r"\{([^}]*)\}", r):
            for alt in br.group(1).split(","):
                add(r[:br.start()] + alt.strip() + r[br.end():])
        add(re.sub(r"\{[^}]*\}", "0", r))
    if not vals:
        return True, True, []
    out = []
    for lit in lits:
        near = [v for v in vals
                if abs(v) > 0 and abs(v - float(lit)) <= NEAR_REL * abs(v)]
        if not near:
            continue
        cs = [classify(v, lit, labels) for v in near]
        if "OK" in cs or "GRID_LABEL" in cs:
            continue
        if "COARSE" in cs:
            cls = "COARSE_WILDCARD" if wide else "COARSE"
        elif "MISMATCH" in cs:
            cls = "MISMATCH"
        else:
            continue
        out.append(Finding(doc=rel, line=i, lit=lit, class_=cls,
                           vals=sorted(set(near))[:6], line_text=line))
    return True, False, out


def scan_text(text, root, artifact=None) -> list[Finding]:
    """Публичное API: найти флаговые строки в тексте; ссылки разрешаются по артефакту
    (по умолчанию канонический DEFAULT_ARTIFACT из root)."""
    art = artifact if artifact is not None else load_artifact(root)
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        _is_num, _uncited, fs = scan_line(art, "<text>", i, line)
        out.extend(fs)
    return out


def scan_paths(paths, root, artifact=None) -> dict:
    """Сводка по файлам (пути относительно root) — Т Е Ж Е имена полей, что в doc_cross
    опубликованного артефакта: {n_numeric_lines, n_uncited, flags}. Порядок paths = порядок
    flags (бит-в-бит совпадение с артефактом зависит от порядка документов)."""
    art = artifact if artifact is not None else load_artifact(root)
    n_lines = n_uncited = 0
    flags: list[Finding] = []
    for rel in paths:
        p = Path(root) / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            is_num, uncited, fs = scan_line(art, rel, i, line)
            if is_num:
                n_lines += 1
            if uncited:
                n_uncited += 1
            flags.extend(fs)
    return {"n_numeric_lines": n_lines, "n_uncited": n_uncited, "flags": flags}


# ---- признаки-подсказки (ШАГ 3): отдельная функция-предикат на класс ложного срабатывания.
# Включаются/выключаются по одному в tools/g8_gate.py и пересчитывают сводку — не правят текст.

def is_version_number(finding):
    """«1.2.3» / «v1.2» в строке — семантика версии, а не измерения."""
    ctx = finding.line_text
    return bool(re.search(r"\d+\.\d+\.\d+", ctx) or re.search(r"[Vv]\d+\.\d+", ctx))


def is_section_ref(finding):
    """Литерал стоит сразу после § (или в форме «§3/§ 3»)."""
    return bool(re.search(r"§\s*" + re.escape(finding.lit), finding.line_text))


def is_quote_line(finding):
    """Строка — markdown-цитата (блок-цитата `>` или строка внутри кавычек «...»)."""
    return (finding.line_text.lstrip().startswith(">")
            or bool(re.search(r"«[^»]*" + re.escape(finding.lit), finding.line_text)))


def is_date(finding):
    """Дата: «2026-12-16», «16.12.2026», «12/16/2026» — литерал её элемент."""
    return bool(re.search(
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}\.\d{1,2}\.\d{4}|\d{1,2}/\d{1,2}/\d{4}",
        finding.line_text) and re.search(r"(?<![\w.])" + re.escape(finding.lit) + r"(?![\w.])",
                                         finding.line_text))


def is_list_item(finding):
    """Литерал — номер элемента перечисления «1.» / «12)» в начале (опционально «- ») строки."""
    return bool(re.match(r"^\s*(?:[-*]\s*)?(?:" + re.escape(finding.lit) + r"[.)])",
                         finding.line_text))


def is_assignment(finding):
    """Форма ИМЯ=число: литерал идёт сразу после «=»/«:=»/«->» (привязка переменной)."""
    return bool(re.search(r"[A-Za-z_]\w*\s*(?:=|:=|->)\s*" + re.escape(finding.lit) + r"(?![\w.])",
                          finding.line_text))


def is_grid_parameter(finding):
    """Метка сетки параметров: три и более дробных литерала в строке (перечисление сетки
    «0.05/0.10/0.15») ИЛИ ключевое слово сетки рядом."""
    ctx = finding.line_text
    decs = re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", ctx)
    return len(decs) >= 3 or bool(re.search(r"сетк|alpha|Alpha|\bgrid\b", ctx))


def is_dynamic_foreign(finding):
    """Документ лежит в docs/dynamic/ — чужой ревью/промт/ТЗ, а не стабильная док-страница."""
    return "/dynamic/" in finding.doc


PREDICATES = {
    "is_version_number": is_version_number,
    "is_section_ref": is_section_ref,
    "is_quote_line": is_quote_line,
    "is_date": is_date,
    "is_list_item": is_list_item,
    "is_assignment": is_assignment,
    "is_grid_parameter": is_grid_parameter,
    "is_dynamic_foreign": is_dynamic_foreign,
}


def hints_for(finding, predicates=None):
    """Списак имён сработавших предикатов (по умолчанию все; передать подмножество имён —
    пересчитать подсказки без правки текста ТЗ)."""
    names = list(PREDICATES) if predicates is None else predicates
    return [n for n in names if PREDICATES[n](finding)]


# ---- selftest: known-answer кейсы + мутационная пара на КАЖДУЮ из четырёх констант ----

_SYN_ART = {"layers": {
    "4": {"alpha_min80_mean_channel": 0.4091, "mix": {"0.05": {"power": 0.396}}},
    "8": {}, "12": {},                      # пустые слои: `layers.*` обязан пройти по всем LAYERS
    "18": {"diff": {"0.3": {"power": 0.1185}}},
    "23": {},
}}


def selftest():
    art = _SYN_ART
    # --- known-answer (ответы зафиксированы ДО запуска, по ручному расчёту) ---
    assert lit_matches("0.119", 0.1185), "half-ulp кейс обязан совпадать"
    assert classify(0.4091, "0.4091", set()) == "OK"
    assert classify(0.083, "0.1", set()) == "MISMATCH", "REL_MATCH: «0.1» != 0.083"
    assert classify(0.4091, "0.41", set()) == "OK", "0.22 % < REL_INFO=0.5 %"
    assert classify(0.0634, "0.063", set()) == "COARSE", "0.63 % > REL_INFO=0.5 % (half-ulp проходит: 0.0004 <= 0.0005)"
    assert classify(0.1185, "0.119", set()) == "OK", "законное 0.119 против 0.1185 (round-half-even)"
    assert classify(0.396, "0.05", {0.05}) == "GRID_LABEL", "0.05 — метка сетки, не значение"
    assert resolve(art, "layers.4.alpha_min80_mean_channel") == [0.4091]
    assert resolve(art, "layers.*.alpha_min80_mean_channel") == [0.4091]
    assert resolve(art, "layers.18.diff.0.3.power") == [0.1185]
    assert resolve(art, "layers.77.diff.0.3.power") == [], "неизвестный слой -> []"
    # NEAR_REL связывающий known-answer: 0.45 против [0.4091] вне полосы 30 % -> без флага,
    # внутри полосы (0.4091*1.3=0.532) -> флаг.
    fs = scan_text("см. layers.4.alpha_min80_mean_channel = 0.45", None, artifact=art)
    assert len(fs) == 1 and fs[0].class_ == "MISMATCH", f"ожидал 1 MISMATCH, got {fs}"
    fs = scan_text("см. layers.4.alpha_min80_mean_channel = 0.47", None, artifact=art)
    assert len(fs) == 1 and fs[0].class_ == "MISMATCH"
    fs = scan_text("нет ссылки вообще 0.45", None, artifact=art)
    assert fs == [], "строка без ссылки не флагоится (класс UNCITED — счётчик, не флаг)"
    # COARSE_WILDCARD: широкая ссылка + грубый литерал
    fs = scan_text("слои layers.*.mix.0.05.power дают 0.40 против 0.396", None, artifact=art)
    assert any(f.class_ == "COARSE_WILDCARD" for f in fs), "широкая ссылка -> COARSE_WILDCARD"

    # --- мутационная пара: для каждой константы кейс, где ИМЕННО ОНА связывающая;
    #     подмена константы меняет класс, возврат к оригиналу — нет. ---
    # HALF_ULP связывает: |0.119-0.1185| = 0.0005 = ровно HALF_ULP*10^-3 (при HALF_ULP=0.5).
    assert classify(0.1185, "0.119", set()) == "OK"
    orig = HALF_ULP
    globals()["HALF_ULP"] = 0.1
    assert classify(0.1185, "0.119", set()) == "MISMATCH", "мутация HALF_ULP должна сменить класс"
    globals()["HALF_ULP"] = orig
    assert classify(0.1185, "0.119", set()) == "OK"
    # REL_MATCH связывает: |0.1-0.083| = 20.5 % > REL_MATCH=5 % (half-ulp проходит: 0.017<=0.05).
    assert classify(0.083, "0.1", set()) == "MISMATCH"
    orig = REL_MATCH
    globals()["REL_MATCH"] = 0.25
    assert classify(0.083, "0.1", set()) == "COARSE", "мутация REL_MATCH должна сменить класс (MISMATCH -> COARSE)"
    globals()["REL_MATCH"] = orig
    assert classify(0.083, "0.1", set()) == "MISMATCH"
    # REL_INFO связывает: rel(0.063, 0.0634) = 0.63 % в (0.5 %, 5 %] -> COARSE, не MISMATCH.
    assert classify(0.0634, "0.063", set()) == "COARSE"
    orig = REL_INFO
    globals()["REL_INFO"] = 0.02
    assert classify(0.0634, "0.063", set()) == "OK", "мутация REL_INFO должна сменить класс"
    globals()["REL_INFO"] = orig
    assert classify(0.0634, "0.063", set()) == "COARSE"
    # NEAR_REL связывает: литерал 0.45 (rel 10 %) против значения 0.4091 входит в полосу
    # только благодаря NEAR_REL=0.30 (при 0.05 — не входит, литерал не проверяется вообще).
    orig = NEAR_REL
    globals()["NEAR_REL"] = 0.05
    fs = scan_text("см. layers.4.alpha_min80_mean_channel = 0.45", None, artifact=art)
    assert fs == [], "мутация NEAR_REL=0.05 должна снять флаг (литерал вне полосы)"
    globals()["NEAR_REL"] = orig
    fs = scan_text("см. layers.4.alpha_min80_mean_channel = 0.45", None, artifact=art)
    assert len(fs) == 1, "возврат NEAR_REL=0.30 обязан вернуть флаг"
    return True


if __name__ == "__main__":
    selftest()
    print("DOCS_NUMBER_GATE_SELFTEST_OK")
