"""E-16s: машины вердиктов §7.1–§7.7 проверены ИСПОЛНЯЕМО (r17).

r17 = r16 + приборные факты P0 в ТЗ (смысл машин §7.1–7.7 не менялся: правила, капы, пороги — те же):
(1) §3.3 — `h` = `hidden_states[n_layers]` уже после финальной нормы, опубликованный пайплайн
нормирует дважды, якоря G9/G1 определены с двойной нормировкой; (2) §6 G18 — покрытие нуля N5 =
6 из 24 слоёв (GDN без attention-логитов); (3) §6 G16b — фактический метод измерения; (4) §6 G9 —
якорь по среднему с публикуемым пер-документным разбросом. Машинные числа §7.0 и капы НЕ правились.

История: r4 проверял не ту машину; r5 переписал под текст, но код присваивался «первым совпадением»,
поэтому код 9 не мог появиться ни разу (r9 §4). В r6 — ровно одна реализация каждой машины, все маски,
редукция V2 по 9 комбинациям, CI как `mean ± 1.96·sd/√n`. В r7–r11 рос ТОЛЬКО гейт (правила машин не
менялись с r6).

Гейт r16 (`GATE: PASS`), каждый пункт — исполняемая проверка:
1. `multi=0`, `hole=0` по всем машинам на двух наборах порогов;
2. `CEIL` ≡ `PUBLISHED_CAPS` в ОБЕ стороны (`ceil_drift`, `ceil_extra_key`);
3. объявленный набор исходов каждой машины достигнут целиком при потолках (`declared_set_not_reached`);
4. достижимость: `θ + h ≤ E_max` для V3 п.3, V2-опровержения и роста V5, положительность порога V4 п.1;
5. капы, три класса: DECISION (`cap_silent`), CAP_CONDITION (условие обязано выполняться на самом капе —
   `cap_condition_false_at_cap` — и нарушаться в полосе ×0.5…×4 — `cap_condition_never_violated`, а флаг
   обязан переворачиваться — `cap_condition_flag_constant`), односторонние на колене клампа (печать
   `knee`/полосы обязательна: `one_sided_set_mismatch`);
6. пол капа: `b_eq ≥ 1.5·mde_V1`, `b_ret ≥ 1.5·mde_ret` (`threshold_below_1p5mde`);
7. опубликованные числа: `quoted_*` — правило УСЕЧЕНИЯ, поиск токеном только в таблице §7.0, presence
   строк для односторонних и безфлаговых капов (`quoted_row_missing`);
8. кап-срез по ТЗ: §6 `G12_resolution` ↔ §7.0 ↔ код (`tz_cap_*`), бродячие упоминания только в
   исторических строках (`tz_cap_stray`), кламп из ТЗ против кода (`tz_clamp_mismatch`), имя артефакта
   в §7.0 (`tz_artifact_name_absent`);
9. регрессии и r5-текст обязаны воспроизводить находки ревью (`regression_mismatch`,
   `r5_text_does_not_reproduce`);
10. кламп как ЕДИНЫЙ источник: `CLAMP_HI/CLAMP_LO/SLOPE` в `th()`, сверка порога с формулой
   (`clamp_impl_mismatch`), список зажатых осей с текстом `th()` (`clamp_axes_undeclared`), кап ниже
   нижнего колена (`cap_below_lower_knee`), все вхождения формулы в §7.0 против констант
   (`tz_clamp_mismatch`), подревизия машины в ТЗ (`tz_machine_subrevision_absent`).

Инъекционные прогоны обязаны писать артефакт в /tmp (`E16S_MACHINE_OUT=/tmp/x.json`): дважды копия
скрипта из репо затирала закоммиченный артефакт (r11- и r13-инъекции, оба восстановлены из git).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

Z95 = 1.96                        # §7.0: парный 95 % CI как percentile bootstrap ⇒ нормальное приближение
N_Q, N_D = 24, 8
SEED = 42
# Куда писать артефакт. Переопределяется E16S_MACHINE_OUT: инъекционные/красные прогоны ОБЯЗАНЫ
# писать в /tmp, иначе копия скрипта из репо затирает закоммиченный артефакт (произошло дважды:
# r11-инъекция оставила FAIL в machine_totality_r7.json, r13-инъекция — в r6.json).
# r22 зарезервировано под p0_pins_probe (E16S_P0_REVIEW_r3.md:194), работа НЕ сделана; r23 — номер
# ревизии машины (комментарий про r22 в прежней версии кода был ошибочен, ТЗ E16S r2 §2.1).
# r24 = РОВНО правка C5 (G13: допуск = 1·mde шага вместо 1e-6) + правка C6 (G17: вердикт по ЛЮБОМУ
# объявленному измерителю против ОДНОГО объявленного бюджета 8.0 ГБ) + новые наблюдаемые C1/C2/C7
# (`results/E16s/e16s_bistability_r24.json`, аддитивно) и провенанс C3/C4; ничего больше: правила
# V1–V6, пороги §7.0, капы и store НЕ менялись (docs/TZ_E16S_R24.md §3, §6).
SUBREV = 'r24'                                     # подревизия машины: в артефакт и в сверку с ТЗ
ARTIFACT_NAME = f'machine_totality_{SUBREV}.json'  # канон; E16S_MACHINE_OUT меняет только путь записи
OUT = Path(os.environ.get("E16S_MACHINE_OUT", ROOT / "results" / "E16s" / ARTIFACT_NAME))
N_SENS = 200_000          # входов на кап в тесте чувствительности (r8); кап ⇒ все 9 капов = 10 прогонов

# ---------------------------------------------------------------- r24 (ТЗ docs/TZ_E16S_R24.md)
STORE_PATH = 'results/E16s/replay_r2.json'
STORE_SHA = 'a6fc7b4d924abd92540f882a4744746636beab48a63a0e843d4e944bb124df07'   # F-store, НЕ перепускается
MARKER = 'E16S_R24_DONE'
# Управляющее ТЗ ПОДРЕВИЗИИ r24. База `docs/dynamic/TZ_E16s.md` (TZ_PATH) заморожена на r23 и по
# дисциплине r24 не правится, поэтому объявления версии/имени артефакта сверяются с этим файлом, а
# капы §6/§7.0, QUOTED-числа и P0-строки — по-прежнему с базовым (см. main, `tz_governance`).
TZ_SUBREV_PATH = ROOT / 'docs' / 'TZ_E16S_R24.md'
BIST_PATH = ROOT / 'results' / 'E16s' / f'e16s_bistability_{SUBREV}.json'


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _file_sha256(fp):
    h = hashlib.sha256()
    with open(fp, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _binom_cdf_le(k, n, pn, pd):
    """P(X ≤ k) для X ~ Bin(n, pn/pd) — ТОЧНО, целочисленной арифметикой (G24-6: без χ²)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    num = sum(math.comb(n, i) * pn ** i * (pd - pn) ** (n - i) for i in range(k + 1))
    return num / pd ** n


def _binom_p_ge(k, n):
    """P(X ≥ k) при p = 1/2 (односторонний exact-хвост McNemar)."""
    return 1.0 - _binom_cdf_le(k - 1, n, 1, 2)


def _cp95(k, n):
    """Clopper–Pearson 95 % для доли k/n (alpha=0.05, двусторонний, exact)."""
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        method = 'scipy.stats.beta.ppf (Clopper–Pearson, alpha=0.05)'
    except Exception:
        try:
            from scipy.stats import binomtest
            ci = binomtest(k, n).proportion_ci(method='exact')
            lo, hi = float(ci.low), float(ci.high)
            method = 'scipy.stats.binomtest(k,n).proportion_ci(method="exact")'
        except Exception:
            return {'k': k, 'lo': None, 'hi': None,
                    'method': 'недоступно: ни scipy.stats.beta.ppf, ни binomtest'}
    return {'k': k, 'lo': round(lo, 4), 'hi': round(hi, 4), 'method': method}

CEIL = {'V1': 0.06, 'field': 0.05, 'V3': 0.095, 'V4': 0.033, 'ret': 0.06, 'point': 0.05,
        'diff': 0.05, 'phi': 0.06, 'ret_RmB': 0.10}

# Замороженная копия капов, ОПУБЛИКОВАННЫХ в §7.0 ТЗ. Сверяется с CEIL: иначе кап можно поднять/опустить
# в одиночку, и перебор этого не заметит (ревью r13 §2б — V1/V4/ret/ret_RmB до правил не доходят вовсе).
PUBLISHED_CAPS = {'V1': 0.06, 'field': 0.05, 'V3': 0.095, 'V4': 0.033, 'ret': 0.06,
                  'point': 0.05, 'diff': 0.05, 'phi': 0.06, 'ret_RmB': 0.10}
# Нулевая доза — по ПОЛНОМУ опубликованному набору осей: если ключ упал из CEIL, это вердикт
# (`ceil_missing_key`), а не KeyError в th(ZERO) (ревью r23 МИНОР-7).
ZERO = {k: 0.0 for k in PUBLISHED_CAPS}

# Капы, которые не двигают счётчики вердиктов, но обязаны удерживать СВОЁ условие: каждое —
# исполняемое неравенство, зависящее от своего капа. Класс введён по ревью r15 §2 Б1/Б2 и r17 §2 п.2/3:
# «publish-only» без проверяемого следствия — заявление, а не гейт (у `ret_RmB` в r9 следа не было
# вовсе: кап можно было увеличить в 10 раз, и гейт молчал). Ключ → (текст условия, имя флага, макс.
# кратность, при которой условие ещё выполняется) — кратность печатается в артефакт.
# Флаг, которым класс публикует своё условие (None — условие проверяется напрямую, флага нет).
COND_FLAG = {'V4': 'V4_п1_positive', 'point': 'V2_refute_reachable_vs_field',
             'diff': 'V2_refute_reachable_vs_field', 'ret_RmB': None}

# Рабочий словарь: CEIL и PUBLISHED_CAPS обязаны совпадать по ключам, но расхождение обязано быть
# ВЕРДИКТОМ (`ceil_missing_key`/`ceil_extra_key`), а не KeyError до записи артефакта — в r13 цикл капов
# читал `CEIL[k]` и падал раньше, чем `ceil_missing_key` мог попасть в `bad` (ревью r23 МИНОР-7).
CEIL_RUN = {**PUBLISHED_CAPS, **CEIL}

# Литеральные ПОЛЫ порогов d_gain/b_u/dphi (0.10/0.03/0.05 в th()) вынесены в константы: в r13 их
# можно было снизить все три, и единственным следом был `thresholds_zero` (ревью r23 МИНОР-5).
GAIN_FLOOR, BU_FLOOR, DPHI_FLOOR = 0.10, 0.03, 0.05
# Замороженная копия полов, ОПУБЛИКОВАННЫХ в §7.0 (`max(0.10, 1.5·mde_V3)`, `max(0.03, …)`,
# `max(0.05, …)`): без неё сверка th(0) с константой тавтологична (r23 МИНОР-5).
PUBLISHED_FLOORS = {'d_gain': 0.10, 'b_u': 0.03, 'dphi': 0.05}

CAP_CONDITION = {
    'V4': 'V4 п.1 требует 0.05 − h_V4 > 0 (порог остаётся положительным)',
    'point': 'V2 «опровержение» требует 0.10 + h_point + h_diff ≤ E_max поля 0.214',
    'diff': 'то же правило, второе плечо: кап должен удерживать сумму полуширин под E_max',
    'ret_RmB': 'нога правила 1 V1 требует h_RmB ≤ b_eq: иначе Δfe-полоса влезает в CI только при pt < 0',
}

# Опубликованные в §7.0 числа, выводимые из капов: обязаны совпасть с тем, что печатает прогон
# (ревью r17 §2 п.1: при mde_V1 = 0.119 гейт молчал, а опубликованное «base_ret ≤ 0.8642» становилось
# ложью — 0.8193). Формат: ключ капа → (строка в ТЗ, ключ артефакта, число знаков после запятой).
QUOTED_REQUIRED = ('V1', 'V3', 'point', 'V4', 'ret_RmB', 'branch', 'growth', 'b_u', 'h8')
QUOTED = {
    'V1': ('0.8642', ('at_ceiling', 'reachability', 'V1_п5_reachable_iff_base_ret_le'), 4),
    'V3': ('0.2092', ('at_ceiling', 'reachability', 'V3_п3_needs'), 4),
    'point': ('0.1702', ('at_ceiling', 'reachability', 'V2_refute_needs_dfe'), 4),
    'V4': ('0.0268', ('at_ceiling', 'reachability', 'V4_п1_needs_delta_le'), 4),
    'ret_RmB': ('0.0137', ('at_ceiling', 'reachability', 'V1_п1_pt_max_if_ci_in_band'), 4),
    # третье число r11 — граница, за которой кап «прячет» ветку V1 п.1; оно НЕ входило в QUOTED,
    # и подмена 0.1180 → 0.9999 в таблице §7.0 проходила с побайтно тем же артефактом (ревью r22 §1)
    'branch': ('0.1180', ('at_ceiling', 'reachability', 'V1_п1_cap_hides_branch_above'), 4),
    # МАЖОР-4 (ревью r21): у `mde_field` не было ни числа, ни следствия — подъём до 0.08 проходил, хотя
    # `b_u` уезжал 0.0751 → 0.12 и ветка роста V2/V5 становилась недостижимой. Число роста — выводимое.
    'growth': ('0.1101', ('at_ceiling', 'reachability', 'V5_growth_needs'), 4),
    # r23 МИНОР-5: `growth` пиннил СУММУ, поэтому `b_u − 0.01` + `h8 + 0.01` проходили. Слагаемые
    # публикуются в той же строке §7.0 и пиннятся отдельно.
    'b_u': ('0.0750', ('thresholds_ceil', 'b_u'), 4),
    'h8': ('0.0351', ('thresholds_ceil', 'h8'), 4),
}

TZ_PATH = ROOT / 'docs' / 'dynamic' / 'TZ_E16s.md'


# Метки историчности — модульные: ими проверяются и бродячие капы (`_tz_caps`), и устаревшие имена
# артефакта в живом тексте (main).
HIST_MARK = ('ревью r', 'Историческое', 'MAJOR-', 'БЛОКЕР', 'BLOCKING-')
HIST_VERB = ('было', 'историческ', 'допускал', 'округление ВВЕРХ', 'устарев', 'оставляло',
             'снято', 'правка r')
# строка таблицы, ключ которой — круг ревью (`| r13 §2 |`, `| MAJOR-8 |`, `| G12_resolution` с
# «ревью r3» внутри), исторична по построению: это чейнджлог/трассировка, а не действующий кап
HIST_ROW = re.compile(r'^\|\s*(r\d|MAJOR|БЛОКЕР|BLOCKING|G12_resolution)')


def _quote_lines(txt):
    """Индексы строк, которые являются ЦИТАТОЙ (история), а не действующим утверждением.

    r15 (атака r25-2): `| r14 §2 | \`machine_subrevision=r15\` |`, вставленная в §7.0, проходила и
    как «строка чейнджлога», и как версия. Ключ `| rNN … |` — чейнджлог ТОЛЬКО в разделе трассировки
    (§11); вне его это живой claim, переодетый строкой таблицы. Ключи MAJOR-/БЛОКЕР/BLOCKING/
    G12_resolution — трассировочные по построению и разрешены везде.
    """
    lines = txt.split('\n')
    trace_at = next((i for i, ln in enumerate(lines) if ln.startswith('## 11.')), len(lines))
    out = set()
    for i, ln in enumerate(lines):
        low = ln.lower()
        if any(m.lower() in low for m in HIST_MARK) and any(v.lower() in low for v in HIST_VERB):
            out.add(i)
            continue
        if not HIST_ROW.match(ln):
            continue
        key = (re.match(r'^\|\s*([^|]*?)\s*\|', ln) or [None, ''])[1]
        if re.match(r'^r\d', key) and i < trace_at:
            continue
        out.add(i)
    return out


def _tz_caps():
    """Капы, опубликованные в ТЗ, по ДВУМ местам: строка §6 `G12_resolution` и список §7.0.

    Ревью r13 §2б (срез по трём файлам) и r15 §2 Б2: в r7 капы разъехались ровно так — §6 G12 печатал
    0.14/0.10/0.10, §7.0 — 0.095/0.05/0.05, а гейт сверял только §7.0. Теперь оба места обязаны
    совпасть и с `PUBLISHED_CAPS`, иначе `tz_cap_*`. Возвращает {} если ТЗ нет (скрипт обязан
    работать из копии без репо).
    """
    if not TZ_PATH.exists():
        return None
    txt = TZ_PATH.read_text(encoding='utf-8')

    def caps_in(window):
        found = {}
        for name, val in re.findall(r'`mde_([^`\s>]+) > ([0-9.]+)`', window):
            found.setdefault(name, set()).add(float(val))
        return found

    # Границы окон — по маркеру и по «историческому» разделителю: в самой строке G12 ниже списка
    # стоит «и `mde_V1 > 0.08` оставляло живое окно» — это след правки r3, а не действующий кап,
    # и наивный парсер всего окна ловил ложный CONFLICT (проверено инъекцией T5).
    marker = '`INSTRUMENT_TOO_COARSE(mde=…)`'
    g12 = ''
    i = txt.find('| G12_resolution |')
    if i >= 0:
        j = txt.find('| G13_behavior |', i)
        row = txt[i:j if j > i else i + 4000]
        a, b = row.find(marker), row.find('каждое из')
        if a >= 0 and b > a:
            g12 = row[a:b]
    s70 = ''
    k0 = txt.find('Верхний кап 0.09')
    k1 = txt.find(marker, k0) if k0 >= 0 else -1
    if 0 <= k0 < k1:
        s70 = txt[k0:k1]
    # «Бродячие» упоминания того же формата вне двух канонических окон (ревью r17 §2 п.4: `mde_V1 > 0.20`
    # в §7.1 проходил молча). Исторические записи («было», «ревью r…», «допускал») разрешены явно и
    # печатаются в артефакт, чтобы исключение было видно, а не молчало.
    # «было» убрано: это частотное слово, и новая строка «Было `mde_V1 > 0.20`» прощалась целиком
    # (ревью r20 §3). Остальные метки ссылаются на конкретный круг/строку чейнджлога.
    # «метка круга» сама по себе не прощает: «По ревью r21 допустим и кап `mde_V1 > 0.20`» — живой кап
    # в живой прозе (ревью r21 МИНОР-8). Нужны И метка, И признак историчности («было», «устарев»,
    # строка чейнджлога `| rNN |`, MAJOR-/БЛОКЕР, «округление ВВЕРХ»). «было» здесь допустимо ровно
    # потому, что рядом обязана стоять метка круга.
    quoted = _quote_lines(txt)
    strays = {}
    for m in re.finditer(r'`mde_([^`\s>]+) > ([0-9.]+)`', txt):
        name, val = m.group(1), float(m.group(2))
        in_g12 = g12 and g12.find(m.group(0)) >= 0
        in_s70 = s70 and s70.find(m.group(0)) >= 0
        if in_g12 or in_s70:
            continue
        ls = txt.rfind('\n', 0, m.start()) + 1
        le = txt.find('\n', m.start())
        _ctx = txt[ls:le if le > 0 else len(txt)]      # только своя строка: 400 символов контекста
        # прощали чужой кап, объявленный следующей строкой (проверено инъекцией в §7.1)
        lidx = txt.count('\n', 0, ls)            # индекс строки — цитата или живой claim
        strays.setdefault(name, []).append({'val': val, 'historical': lidx in quoted})
    return {'g12': caps_in(g12), 's70': caps_in(s70), 'strays': strays}


# h/mde = z/(t95 + t80) — отношение полуширины CI к mde на той же оси (r7b §2)
# t0.80(23) = 0.857530, не 0.8578 (округление сдвигало h24 на 5e-6 — ревью r14 §2 п.5)
# Кламп оси разрешения: порог правила = min(HI, max(LO, SLOPE·mde)). Раньше эти три числа были
# литералами ВНУТРИ th(), и сверка ТЗ шла с третьей копией литералов — правка th() уходила молча
# (ревью r21 МАЖОР-2). Теперь источник один, а `clamp_impl_mismatch` сверяет вычисленный порог с ним.
CLAMP_HI, CLAMP_LO, SLOPE = 0.09, 0.02, 1.5
CLAMPED_UP = ('V1', 'ret')   # оси, зажатые СВЕРХУ; список сверяется с текстом th() (МАЖОР-1)

H_OVER_MDE_24 = Z95 / (1.7139 + 0.857530)   # 0.76223, ν = 23
H_OVER_MDE_8 = Z95 / (1.8946 + 0.8960)      # 0.70236, ν = 7


def th(mde):
    """Пороги §7.0. Каждая ось берёт h от СВОЕГО mde (r9 §3: h8 от mde_field применялся к mde_V3)."""
    return {
        'b_eq': min(CLAMP_HI, max(CLAMP_LO, SLOPE * mde['V1'])),
        'b_ret': min(CLAMP_HI, max(CLAMP_LO, SLOPE * mde['ret'])),
        'd_gain': max(GAIN_FLOOR, SLOPE * mde['V3']),
        'b_u': max(BU_FLOOR, SLOPE * mde['field']),
        'dphi': max(DPHI_FLOOR, SLOPE * mde['phi']),
        'z': Z95,
        # полуширины по осям
        'h24': H_OVER_MDE_24 * mde['V1'],
        'h8': H_OVER_MDE_8 * mde['field'],
        'h_V3': H_OVER_MDE_8 * mde['V3'],
        'h_V4': H_OVER_MDE_8 * mde['V4'],
        'h_point': H_OVER_MDE_8 * mde['point'],
        'h_diff': H_OVER_MDE_8 * mde['diff'],
        'h_RmB': H_OVER_MDE_24 * mde['ret_RmB'],
    }


# ---------------------------------------------------------------- входы (парные данные)
def draw_arrays(rng, n):
    """n «прогонов»: 24 запроса (base/BOTH/R) и 8 документов; всё парно, как требует §7."""
    sd = rng.uniform(0.05, 0.40, (n, 1))
    mu_b = rng.uniform(0.55, 0.90, (n, 1))
    mu_R = mu_b + rng.uniform(-0.55, 0.12, (n, 1))
    mu_B = mu_b + rng.uniform(-0.60, 0.05, (n, 1))
    common = rng.standard_normal((n, N_Q))
    base = mu_b + sd * (0.7 * common + 0.7 * rng.standard_normal((n, N_Q)))
    aR = mu_R + sd * (0.7 * common + 0.7 * rng.standard_normal((n, N_Q)))
    aB = mu_B + sd * (0.7 * common + 0.7 * rng.standard_normal((n, N_Q)))
    sdd = rng.uniform(0.02, 0.30, (n, 1))
    c2 = rng.standard_normal((n, N_D))
    mup = rng.uniform(-0.05, 0.35, (n, 1))
    mufe = rng.uniform(-0.08, 0.30, (n, 1))
    p = mup + sdd * (0.6 * c2 + 0.8 * rng.standard_normal((n, N_D)))
    fe = mufe + sdd * (0.6 * c2 + 0.8 * rng.standard_normal((n, N_D)))

    def civ(X):
        m = X.mean(1)
        h = Z95 * X.std(1, ddof=1) / math.sqrt(X.shape[1])
        return m - h, m + h, m

    def g(lo_, hi_):
        return rng.uniform(lo_, hi_, (n, 1)) + sdd * rng.standard_normal((n, N_D))

    out = {}
    # конфигурация R — СВОЙ розыгрыш И СВОИ средние (иначе комбинация «поддержка в BOTH,
    # опровержение в R» структурно недостижима: обе конфигурации делили mu и код 2 редукции не
    # появлялся ни разу — дефект генератора, а не машины, как у r4b с точкой phi вне CI)
    mup2 = rng.uniform(-0.05, 0.35, (n, 1))
    mufe2 = rng.uniform(-0.08, 0.30, (n, 1))
    p2 = mup2 + sdd * (0.6 * c2 + 0.8 * rng.standard_normal((n, N_D)))
    fe2 = mufe2 + sdd * (0.6 * c2 + 0.8 * rng.standard_normal((n, N_D)))
    rows = (('ret_R', aR - base), ('ret_B', aB - base), ('ret_D', aR - aB),
            ('p', p), ('fe', fe), ('fe_p', fe - p), ('p2', p2), ('fe2', fe2), ('fe_p2', fe2 - p2),
            ('v3_ret', g(-0.25, 0.15)), ('v3_abs', g(-0.30, 0.10)), ('v3_fe', g(-0.05, 0.40)),
            ('v3_ret2', g(-0.25, 0.15)), ('v3_abs2', g(-0.30, 0.10)), ('v3_fe2', g(-0.05, 0.40)),
            ('gN2', g(-0.1, 0.3)), ('gW', g(-0.1, 0.4)), ('phi', g(-0.4, 0.4)),
            ('u1', g(-0.15, 0.15)), ('u0', g(-0.15, 0.15)))
    for name, X in rows:
        out[name + '_lo'], out[name + '_hi'], out[name + '_pt'] = civ(X)
    # ось ret_R − ret_B: CI парной разности двух плеч (правило 1 §7.1)
    out['ret_D_lo'], out['ret_D_hi'], out['ret_D_pt'] = out['ret_D_lo'], out['ret_D_hi'], out['ret_D_pt']
    return out


def _resolve(rules, n, fallback):
    """rules — список (код, маска) в объявленном порядке; fallback — код «иначе».

    Fallback НЕ участвует в подсчёте пересечений (иначе «спецправило + иначе» = 9 на каждом входе —
    ровно та ошибка, что была в первой версии r6). 9 = два и более СПЕЦправила, -1 = ни одного
    (для машин с fallback -1 недостижим и его появление означает дефект кода, а не машины).
    """
    fired = np.zeros((len(rules), n), dtype=bool)
    for i, (_, m) in enumerate(rules):
        fired[i] = m
    cnt = fired.sum(0)
    code = np.full(n, -1, dtype=np.int64)
    for i in range(len(rules) - 1, -1, -1):
        code[fired[i]] = rules[i][0]
    code[cnt == 0] = fallback
    code[cnt >= 2] = 9
    return code


# ---------------------------------------------------------------- V1 (§7.1)
def codes_v1(A, t, variant='r6'):
    lo, hi, pt = A['ret_R_lo'], A['ret_R_hi'], A['ret_R_pt']
    bhi, dhi = A['ret_B_hi'], A['ret_D_hi']
    inside = (-t['b_eq'] < lo) & (hi < t['b_eq'])
    if variant == 'r4':                      # текст r4: правило 1 БЕЗ ret_B (дефект r7b §1)
        r1 = (lo <= -0.10)
        r2 = (pt > -0.10) & (pt <= -t['b_eq']) & (hi < 0)
    elif variant == 'r5':                    # текст r5: правило 1 по CI_low (дефект, найденный r9 §1)
        r1 = (lo <= -0.10) & (dhi <= t['b_eq'])
        r2 = (pt > -0.10) & (pt <= -t['b_eq']) & (hi < 0)
    else:                                    # r6: точка + охранник значимости, зеркало правила 2
        r1 = (pt <= -0.10) & (hi < 0) & (dhi <= t['b_eq'])
        r2 = (pt > -0.10) & (pt <= -t['b_eq']) & (hi < 0)
    r3 = inside & (bhi <= -0.10)
    r4 = inside & ~(bhi <= -0.10)          # r6: «внутри полосы, но E-канал вредит слабее 0.10»
    return _resolve([(1, r1), (2, r2), (3, r3), (4, r4),
                     (5, lo >= t['b_eq'])], lo.size, fallback=6)


V1_LABELS = {1: 'опровергнута', 2: 'СМЕШАННО', 3: 'поддержана', 4: 'ЧАСТИЧНО',
             5: 'READOUT_УЛУЧШИЛ', 6: 'НЕ РАЗЛИЧЕНО'}


# ---------------------------------------------------------------- V2 (§7.2)
def cfg_v2(A, t, variant='r6', sfx=''):
    """Исход по ОДНОЙ конфигурации: 1 поддержка, 2 опровержение, 3 не различимо.
    sfx='' — BOTH, sfx='2' — R (НЕЗАВИСИМЫЙ розыгрыш, иначе редукция перебирает 3 комбинации из 9)."""
    plo, fe_hi, fep_lo = A['p' + sfx + '_lo'], A['fe' + sfx + '_hi'], A['fe_p' + sfx + '_lo']
    support = (plo >= 0.10) & (fe_hi <= t['b_u'])
    if variant == 'r5':
        # r5-текст: опровержение требовало CI_low(Δfe) >= CI_low(Δp) (r13: в r6 здесь стояла копия
        # формулы r6, поэтому регрессия r7b_B2 «не воспроизводилась» — она просто не была записана)
        refute = (A['fe' + sfx + '_lo'] >= plo) & (plo >= 0.10)
    else:
        refute = (fep_lo >= 0) & (plo >= 0.10)
    return _resolve([(1, support), (2, refute)], support.size, fallback=3)


def reduce_v2(cfg, n):
    """Редукция §7.2, все 9 комбинаций (BOTH, R). Первое совпадение сверху вниз."""
    b, r = cfg['BOTH'], cfg['R']
    rules = [(1, (b == 2)),                                        # в BOTH опровержение
             (2, (b == 1) & (r == 2)),                             # BOTH поддержка, R опровержение
             (3, (b == 1) & (r == 1)),                             # обе поддержали
             (4, (b == 1) & (r == 3)),                             # одна поддержала
             (5, (b == 3) & (r == 1)),                             # 4b: BOTH неразличимо, R поддержала
             (6, (b == 3) & (r == 3)),                             # обе неразличимо
             (7, (b == 3) & (r == 2))]                             # 4b: BOTH неразличимо, R опровергла
    return _resolve(rules, n, fallback=8)


V2_LABELS = {1: 'H2 опровергнута', 2: 'поддержка BOTH, опровержение R', 3: 'H2 поддержана',
             4: 'ОСЛАБЛЕННАЯ ПОДДЕРЖКА', 5: 'BOTH неразличимо, R поддержала',
             6: 'НЕ РАЗЛИЧЕНО', 7: 'BOTH неразличимо, R опровергла', 8: 'НЕ КЛАССИФИЦИРУЕТСЯ'}
CFG_LABELS = {1: 'поддержка', 2: 'опровержение', 3: 'не различимо'}


# ---------------------------------------------------------------- V3 (§7.3)
def codes_seed_v3(A, t):
    """Исход в ОДНОМ сиде: 1 поддержка (п.3), 2 опровержение (п.4), 3 иначе (п.5)."""
    s3 = (A['v3_fe_lo'] >= t['d_gain']) & (A['v3_ret_hi'] <= t['b_ret']) & (A['v3_abs_hi'] <= t['b_ret'])
    s4 = (A['v3_ret_lo'] <= -0.10) & (A['v3_abs_hi'] > t['b_ret'])
    return _resolve([(1, s3), (2, s4)], s3.size, fallback=3)


def codes_v3(A, t, rule='r6'):
    """Глобальный вердикт по двум сидам. rule='r5' — одиночное опровержение ⇒ НЕСТАБИЛЬНО (текст r5);
    rule='r6' — НЕСТАБИЛЬНО только если в одном сиде ПОДДЕРЖКА, а в другом иной исход (§7.3 3b)."""
    A2 = dict(A)
    for nm in ('v3_ret', 'v3_abs', 'v3_fe'):
        A2[nm + '_lo'], A2[nm + '_hi'] = A[nm + '2_lo'], A[nm + '2_hi']
    s1, s2 = codes_seed_v3(A, t), codes_seed_v3(A2, t)   # сид 2 — независимый розыгрыш, не копия
    sup_both = (s1 == 1) & (s2 == 1)
    ref_both = (s1 == 2) & (s2 == 2)
    if rule == 'r5':
        unstable = (s1 != s2) & ((s1 == 1) | (s2 == 1))
    else:
        unstable = s1 != s2        # r6: несогласие сидов ЛЮБОГО вида — не реплицировалось
    return _resolve([(1, ref_both), (2, sup_both), (3, unstable)], sup_both.size, fallback=4), (s1, s2)


V3_LABELS = {1: 'H3 опровергнута', 2: 'H3 поддержана', 3: 'НЕСТАБИЛЬНО ПО СИДАМ', 4: 'НЕ РАЗЛИЧЕНО'}


# ---------------------------------------------------------------- V4 (§7.5)
def codes_v4(A, t):
    r1 = A['gN2_hi'] <= 0.05
    r2 = (A['gN2_lo'] >= 0.10) & (A['gW_lo'] > 0) & (A['gN2_lo'] >= 0.5 * A['gW_lo'])
    return _resolve([(1, r1), (2, r2)], r1.size, fallback=3)


V4_LABELS = {1: 'не сводится к gauge', 2: 'сводится к gauge', 3: 'ГАЙЖ-НЕ-РАЗЛИЧЕНО'}


# ---------------------------------------------------------------- V5 (§7.6)
def codes_v5(A, t):
    fe_lo, fe_hi, ph_lo, ph_hi, ph_pt = A['fe_lo'], A['fe_hi'], A['phi_lo'], A['phi_hi'], A['phi_pt']
    fe_up, fe_dn = fe_lo >= t['b_u'], fe_hi <= -t['b_u']
    ph_up = (ph_lo > 0) & (ph_pt >= t['dphi'])
    ph_dn = (ph_hi < 0) & (ph_pt <= -t['dphi'])
    n = fe_lo.size
    fe_mid = ~(fe_up | fe_dn)              # r6: «не различимо» = отрицание обоих направлений
    ph_mid = ~(ph_up | ph_dn)
    fe_masks = ((fe_up, 0), (fe_dn, 2), (fe_mid, 1))
    ph_masks = ((ph_up, 0), (ph_dn, 2), (ph_mid, 1))
    rules = []
    for m_fe, fe_l in fe_masks:
        for m_ph, ph_l in ph_masks:
            if fe_l == 1 and ph_l == 1:
                continue                   # 1|1 — fallback
            rules.append((10 * fe_l + ph_l, m_fe & m_ph))
    return _resolve(rules, n, fallback=11)


# ---------------------------------------------------------------- V6 (§7.7)
def codes_v6(A, t):
    lo, hi = A['u1_lo'], A['u1_hi']
    inside = (-t['b_u'] < lo) & (hi < t['b_u'])
    return _resolve([(1, lo <= -t['b_u']), (2, inside), (3, lo >= t['b_u'])], lo.size, fallback=4)


V6_LABELS = {1: 'зависит от внимания', 2: 'не зависит от внимания', 3: 'равные веса улучшают',
             4: 'НЕ РАЗЛИЧЕНО'}

# Объявленный набор исходов каждой машины (§7.1–§7.7). При потолках G12 обязан быть достигнут ЦЕЛИКОМ,
# кроме строк, объявленных недостижимыми по построению (V2 строка 8). Ревью r13 §2a: CEIL['phi']=0.40
# убивал ячейку 2|2 у V5, а GATE оставался PASS — мёртвая ветка не является hole (её съедает fallback).
V5_ALL = {10 * a + b for a in range(3) for b in range(3)}
DECLARED = {'v1': set(V1_LABELS), 'v2': set(V2_LABELS) - {8}, 'v2_cfg': set(CFG_LABELS),
            'v3': set(V3_LABELS), 'v4': set(V4_LABELS), 'v5': V5_ALL, 'v6': set(V6_LABELS)}
LABELS_BY_MACHINE = {'v1': V1_LABELS, 'v2': V2_LABELS, 'v2_cfg': CFG_LABELS, 'v3': V3_LABELS,
                     'v4': V4_LABELS,
                     'v5': {10 * a + b: f'{a}|{b}' for a in range(3) for b in range(3)},
                     'v6': V6_LABELS}



def codes_all(A, t, variant='r6'):
    v3, seeds = codes_v3(A, t, rule=('r5' if variant == 'r5' else 'r6'))
    cfg = {'BOTH': cfg_v2(A, t, variant, ''), 'R': cfg_v2(A, t, variant, '2')}
    return {'v1': (codes_v1(A, t, variant), V1_LABELS),
            'v2': (reduce_v2(cfg, A['p_lo'].size), V2_LABELS),
            'v2_cfg': (cfg['BOTH'], CFG_LABELS),
            'v3': (v3, V3_LABELS),
            'v4': (codes_v4(A, t), V4_LABELS),
            'v5': (codes_v5(A, t), {10 * a + b: f'{a}|{b}' for a in range(3) for b in range(3)}),
            'v6': (codes_v6(A, t), V6_LABELS)}, seeds


def summarize(code, labels):
    u, c = np.unique(code, return_counts=True)
    hole = int((code == -1).sum())
    return {'verdicts': sorted(labels[int(k)] for k in u if int(k) != 9 and int(k) != -1),
            'n_verdicts': int(u.size - (1 if -1 in u else 0) - (1 if 9 in u else 0)),
            'multi': int((code == 9).sum()), 'hole': hole,
            'counts': {('MULTI' if int(k) == 9 else labels.get(int(k), 'HOLE')): int(v)
                       for k, v in zip(u, c)}}


def _cap_condition_ok(k, t):
    """Исполняемое условие капа из CAP_CONDITION (зависит только от его собственной полуширины)."""
    cond = {'V4': lambda tt: 0.05 - tt['h_V4'] > 0,
            'point': lambda tt: 0.10 + tt['h_point'] + tt['h_diff'] <= E_MAX['field'],
            'diff': lambda tt: 0.10 + tt['h_point'] + tt['h_diff'] <= E_MAX['field'],
            'ret_RmB': lambda tt: tt['h_RmB'] <= tt['b_eq']}
    return bool(cond[k](t))


def _observables(A, t):
    """Дискретные наблюдаемые гейта: счётчики вердиктов каждой машины + булевы флаги достижимости.

    Ровно то, что меняет вердикт. Float-поля (`*_needs`, `*_slack`) НЕ входят: они меняются при любой
    правке любого капа, поэтому сравнение по ним делало тест чувствительности вакуумным (ревью r15 §2 Б1).
    """
    cnt = {k: tuple(sorted(summarize(c, lab)['counts'].items()))
           for k, (c, lab) in codes_all(A, t)[0].items()}
    flags = tuple(sorted((k, v) for k, v in reachability(t).items() if isinstance(v, bool)))
    return (tuple(sorted(cnt.items())), flags)


def sweep(t, n=200_000, seed=SEED, variant='r6'):
    rng = np.random.default_rng(seed)
    A = draw_arrays(rng, n)
    codes, _ = codes_all(A, t, variant)
    return {k: summarize(c, lab) for k, (c, lab) in codes.items()}


# ---------------------------------------------------------------- регрессии (на тех же функциях)
def _one(**kw):
    """Один вход в формате A: недостающие ключи — нули/ложь, чтобы машина не падала на неполных данных."""
    names = ('ret_R', 'ret_B', 'ret_D', 'p', 'fe', 'fe_p', 'p2', 'fe2', 'fe_p2',
             'v3_ret', 'v3_abs', 'v3_fe', 'v3_ret2', 'v3_abs2', 'v3_fe2', 'gN2', 'gW', 'phi', 'u1', 'u0')
    base = {}
    for nm in names:
        base[nm + '_lo'] = np.zeros(1)
        base[nm + '_hi'] = np.ones(1)          # «широкий, накрывающий 0» CI по умолчанию
        base[nm + '_pt'] = np.zeros(1)
    base.update({k: np.asarray(v, dtype=np.float64) for k, v in kw.items()})
    return base


def regressions(t):
    out = {}
    # r7b §1: ret_R = −0.11, ret_B = −0.42 — readout сохраняет, ломает E-канал; старое правило печатало
    # «H1 опровергнута», новое обязано молчать (проверяется на v1, включая дрейф «≥ −b_eq» ревьюера)
    A = _one(ret_R_lo=np.array([-0.111]), ret_R_hi=np.array([-0.049]), ret_R_pt=np.array([-0.080]),
             ret_B_hi=np.array([-0.35]), ret_D_hi=np.array([0.35]), ret_B_lo=np.array([-0.49]),
             ret_D_lo=np.array([0.15]), ret_D_pt=np.array([0.25]))
    r4_code = int(codes_v1(A, t, 'r4')[0])     # правило 1 без ret_B — та машина, что ругал r7b §1
    r6_code = int(codes_v1(A, t, 'r6')[0])
    prop = bool((A['ret_R_lo'][0] <= -0.10) and (A['ret_D_hi'][0] >= -t['b_eq']))
    out['r7b_B1'] = {'r4_rule_fires_refute': r4_code == 1, 'new_fires_refute': r6_code == 1,
                     'reviewer_variant_would_fire': prop, 'new_verdict': V1_LABELS.get(r6_code)}
    # r9 §1: V1 п.1∩п.2 = pt(ret_R) в (−0.10, −b_eq] при широком CI ⇒ оба правила
    A2 = _one(ret_R_lo=np.array([-0.141]), ret_R_hi=np.array([-0.049]), ret_R_pt=np.array([-0.095]),
              ret_B_lo=np.array([-0.30]), ret_B_hi=np.array([-0.10]), ret_D_lo=np.array([-0.05]),
              ret_D_hi=np.array([0.05]), ret_D_pt=np.array([0.0]))
    c5 = int(codes_v1(A2, t, 'r5')[0])
    c6 = int(codes_v1(A2, t, 'r6')[0])
    out['r9_V1_overlap'] = {'r5_code': c5, 'r5_is_multi': c5 == 9, 'r6_code': c6,
                            'r6_is_multi': c6 == 9, 'r6_verdict': V1_LABELS.get(c6)}
    # r6 §7.1: правило 4 обязано исключать условие правила 3 (иначе r3 ⊂ r4 и «первое совпадение»
    # маскирует пересечение — найдено перебором r6, не ревью)
    A4 = _one(ret_R_lo=np.array([-0.05]), ret_R_hi=np.array([0.05]), ret_R_pt=np.array([0.0]),
              ret_B_lo=np.array([-0.60]), ret_B_hi=np.array([-0.40]), ret_D_lo=np.array([0.35]),
              ret_D_hi=np.array([0.55]), ret_D_pt=np.array([0.45]))
    c4r5 = int(_resolve([(3, np.array([True])), (4, np.array([True]))], 1, fallback=6)[0])
    out['r6_V1_rule4_subset'] = {'old_code': c4r5, 'old_is_multi': c4r5 == 9,
                                 'new_verdict': V1_LABELS.get(int(codes_v1(A4, t, 'r6')[0]))}
    # r7b §1 (V2): модальный подтверждающий вход Δp=0.314 (sd 0.20), Δfe=0.214 (sd 0.05)
    sa, sb = 0.20, 0.05
    m, sdd = 0.214 - 0.314, math.hypot(sa, sb)
    d = m - 1.96 * sdd / math.sqrt(8)
    A3 = _one(p_lo=np.array([0.314 - 1.96 * sa / math.sqrt(8)]), p_hi=np.array([0.314 + 1.96 * sa / math.sqrt(8)]),
              p_pt=np.array([0.314]), fe_hi=np.array([0.214 + 1.96 * sb / math.sqrt(8)]),
              fe_lo=np.array([0.214 - 1.96 * sb / math.sqrt(8)]), fe_pt=np.array([0.214]),
              fe_p_lo=np.array([d]))
    old_b2 = int(cfg_v2(A3, t, 'r5')[0])
    out['r7b_B2'] = {'ci_diff_lo': float(d), 'ci_fe_lo': float(A3['fe_lo'][0]),
                     'ci_p_lo': float(A3['p_lo'][0]),
                     'old_rule_fires': old_b2 == 2,        # CI_low(Δfe) >= CI_low(Δp) — текст r5
                     'new_rule_fires': bool(cfg_v2(A3, t, 'r6')[0] == 2)}
    return out


# Опубликованные потолки наблюдаемых (§7.0 «E_max»). Ось «поле» — прирост Δfe (E-16, 0.214),
# ось «точка» — Δp (0.314). Числа P1; здесь заморожены, чтобы reachability не зависела от CEIL.
E_MAX = {'field': 0.214, 'point': 0.314}


def reachability(t):
    """§7.0: `CI_low >= θ` выполнимо только при Δ̂ >= θ + h(той же оси), и только если θ + h <= E_max.

    Ревью r13 §2/§4: (1) проверка была только для V3 и V2-опровержения, а V6/рост и V1 п.5 не проверялись;
    (2) `V1_E_max` подписывал `1 − 0.5999650210142136` как «1 − base_ret», хотя это `bridge_point4` из G9,
    а не `base_ret` (G14 держит base_ret в [0.6, 0.95]).

    r8: добавлена V1 п.1. Правило 1 требует `CI_high(Δfe) ≤ b_eq`, где Δfe = ret_R − ret_B — ось, чья
    разрешающая способность публикуется как `mde_ret_RmB` (кап 0.10, §7.0). Значит правило 1 выполнимо
    только при `h_RmB ≤ b_eq`; иначе «опровергнута» недостижима по построению, и ось названа в G12 зря.
    """
    need_v1_5 = t['b_eq'] + t['h24']
    need_v3_3 = t['d_gain'] + t['h_V3']
    need_v2_ref = 0.10 + t['h_point'] + t['h_diff']
    need_v6 = t['b_u'] + t['h8']
    return {'V1_п5_needs': round(need_v1_5, 9),
            # наблюдаемая V1 п.5 — 1 − base_ret; G14 держит base_ret ∈ [0.6, 0.95] ⇒ 1 − base_ret ∈ [0.05, 0.40]
            'V1_1mbase_ret_range': [0.05, 0.40],
            'V1_п5_reachable_iff_base_ret_le': round(1.0 - need_v1_5, 9),
            'V1_п5_guaranteed': bool(1.0 - need_v1_5 >= 0.95),
            'V3_п3_needs': round(need_v3_3, 9),
            'V3_E_max_published_point': E_MAX['point'],
            'V3_E_max_published_field': E_MAX['field'],
            'V3_reachable_vs_field': bool(need_v3_3 <= E_MAX['field']),
            'V2_refute_needs_dfe': round(need_v2_ref, 9),
            'V2_E_max_published_field': E_MAX['field'],
            'V2_refute_reachable_vs_field': bool(need_v2_ref <= E_MAX['field']),
            # V6-рост: наблюдаемая Δu = bridge(N5) − bridge(fact) своего E_max в ТЗ НЕ имеет, поэтому
            # флага достижимости здесь нет (r15 §2 Б4: `≤ E_MAX['field']` подменял ось). Число
            # печатается, чтобы его можно было сравнить с полем при чтении, но в `bad` не входит.
            'V6_growth_needs': round(need_v6, 9),
            'V6_growth_E_max': 'нет опубликованного (ось Δu)',
            # рост V5 (fe_lo ≥ b_u) — та же полевая ось, что у V2: E_max = 0.214
            'V5_growth_needs': round(need_v6, 9),
            'V5_growth_reachable_vs_field': bool(need_v6 <= E_MAX['field']),
            'V4_п1_needs_delta_le': round(0.05 - t['h_V4'], 6),
            # у V4 п.1 ограничение СВЕРХУ, а не снизу: E_max не нужен, важно что порог положителен
            'V4_п1_positive': bool(0.05 - t['h_V4'] > 0),
            # V1 п.1: нога `CI_high(Δfe) ≤ b_eq` при pt(Δfe) ≤ b_eq − h_RmB. Ветка НЕ закрывается
            # капом: знак pt(Δfe) = ret_R − ret_B ничем не ограничен, поэтому при h_RmB > b_eq правило
            # остаётся выполнимым на отрицательных pt (ревью r15 §2 Б3 — в r8 здесь стоял ложный флаг
            # достижимости в `bad`). Печатается порог по точке и граница капа.
            'V1_п1_h_RmB': round(t['h_RmB'], 6),
            'V1_п1_pt_max_if_ci_in_band': round(t['b_eq'] - t['h_RmB'], 6),
            'V1_п1_cap_hides_branch_above': round(t['b_eq'] / H_OVER_MDE_24, 6)}


# ------------------------------------------------- G17 (измеритель) и gate_spec_sha256 (ТЗ E16S r2)
REPLAY_PATH = ROOT / 'experiments' / 'e16' / 'e16s_replay.py'
GATE_SCOPE_V = ('V1', 'V2', 'V3', 'V4', 'V5', 'V6')
GATE_SCOPE_G = tuple(f'G{i}' for i in range(1, 21))
# B-R3-2: порог G15b меняется по M6, это откладывается в r24; в r23 G15b — прежний, из scope исключён
GATE_SPEC_EXCLUDE = {'G15b'}
# V-машины §7.1–§7.7 реализованы функциями ниже; маппинг явный (токен `V2` в теле не обязан встречаться)
VMAP = {'V1': ('codes_v1',), 'V2': ('cfg_v2', 'reduce_v2'), 'V3': ('codes_v3',),
        'V4': ('codes_v4',), 'V5': ('codes_v5',), 'V6': ('codes_v6',)}
# G13/G17 в r24 ИСПОЛНЯЮТСЯ в этом файле (`_g13_resolution` — допуск/allowance, `_peaks_rss` —
# какой измеритель читает вердикт). В r23 их `predicate_source` указывал только на replay.py, поэтому
# правка исполняемого правила НЕ меняла `gate_spec_sha256` и `gate_spec_diff` был бы пуст, а G24-8
# требует ровно {G13, G17}. Теперь предикат этих двух гейтов покрывает ОБА файла.
GMAP_EXTRA = {'G13': ('_g13_resolution',), 'G17': ('_peaks_rss',)}
# Явные пороги V-машин (§7.1–§7.7): капы §7.0 и кламп берутся из констант кода; правило внутри
# функции ловится sha256 её текста. V6 порога-константы не имеет (правило читает пороги из t[]).
VTH = {'V1': lambda: {'cap_V1': CEIL['V1'], 'cap_ret': CEIL['ret'], 'clamp_hi': CLAMP_HI,
                      'clamp_lo': CLAMP_LO, 'slope': SLOPE, 'z': Z95,
                      'h_over_mde_n24': H_OVER_MDE_24},
       'V2': lambda: {'cap_point': CEIL['point'], 'cap_diff': CEIL['diff']},
       'V3': lambda: {'cap_V3': CEIL['V3'], 'gain_floor': GAIN_FLOOR},
       'V4': lambda: {'cap_V4': CEIL['V4']},
       'V5': lambda: {'cap_field': CEIL['field'], 'bu_floor': BU_FLOOR}}
G17_MEASURE = ('G17 читает /proc/self/statm на границах этапов (rss_now_gb) — нижняя оценка пика; '
               'ru_maxrss — high-water всего процесса, гейтом НЕ читается, публикуется для контроля')


def _func_sources(src_text):
    import ast
    tree = ast.parse(src_text)
    return {n.name: (ast.get_source_segment(src_text, n) or '')
            for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _named_consts(body, globs):
    """Числовые КОНСТАНТЫ, которые реализующая функция реально читает (по именам, не по смыслу)."""
    pat = re.compile(r"\b(CEIL|PUBLISHED_CAPS|PUBLISHED_FLOORS|CLAMP_HI|CLAMP_LO|SLOPE|GAIN_FLOOR|"
                     r"BU_FLOOR|DPHI_FLOOR|Z95|H_OVER_MDE_24|H_OVER_MDE_8)\b"
                     r"(?:\[\s*'([^']+)'\s*\])?")
    out = {}
    for m in pat.finditer(body):
        nm, key = m.group(1), m.group(2)
        val = globs.get(nm)
        if val is None:
            continue
        if key:
            if isinstance(val, dict) and key in val:
                out[f'{nm}[{key}]'] = val[key]
        else:
            out[nm] = val
    return {k: out[k] for k in sorted(out)}


def _gate_spec(msrc=None, rsrc=None):
    """`gate_spec_sha256` (ТЗ E16S r2 §2.4, scope B-R3-2): sha256 от ОТСОРТИРОВАННОГО списка
    (gate_id, predicate_source, threshold_value). `predicate_source` — sha256 исходного текста
    функций, реализующих предикат (непрозрачные предикаты: правила V1–V6 и гейты G1..G20 живут
    кодом, а не таблицей), `threshold_value` — именованные константы, которые этот код читает.
    Любая правка правила/порога внутри этих функций меняет хэш. G15b вне scope (M6 → r24).
    """
    msrc = Path(__file__).read_text(encoding='utf-8') if msrc is None else msrc
    if rsrc is None:
        rsrc = REPLAY_PATH.read_text(encoding='utf-8') if REPLAY_PATH.exists() else ''
    globs = dict(globals())
    spec, absent = {}, []
    mfun = _func_sources(msrc)
    rfun = _func_sources(rsrc) if rsrc else {}
    jobs = []
    for gid, fnames in VMAP.items():
        jobs.append((gid, fnames, 'experiments/_audit_checks/e16s_machine_totality.py', mfun))
    for gid in GATE_SCOPE_G:
        if gid in GATE_SPEC_EXCLUDE:
            continue
        pat = re.compile(rf'(?<![A-Za-z0-9]){re.escape(gid)}(?![A-Za-z0-9])')
        hit = sorted(n for n, seg in rfun.items() if pat.search(seg))
        jobs.append((gid, hit, 'experiments/e16/e16s_replay.py', rfun))
    for gid, fnames, src_file, pool in jobs:
        hit = [n for n in fnames if n in pool and pool[n]]
        if not hit and gid in GATE_SCOPE_G:
            # гейт мог жить в другом объекте (машина/скрипт): ищем в ОБОИХ источниках, прежде чем
            # объявить отсутствие — иначе выпавший из scope гейт молчал бы
            _alt = sorted(n for n, seg in {**rfun, **mfun}.items()
                          if re.search(rf'(?<![A-Za-z0-9]){re.escape(gid)}(?![A-Za-z0-9])', seg))
            if _alt:
                hit = [n for n in _alt if mfun.get(n) == {**rfun, **mfun}[n]]
                pool, src_file = {**rfun, **mfun}, 'e16s_replay.py + e16s_machine_totality.py'
        _extra = [n for n in GMAP_EXTRA.get(gid, ()) if mfun.get(n)]
        if _extra:
            pool = {**pool, **{n: mfun[n] for n in _extra}}
            hit = sorted(set(hit) | set(_extra))
            _rel = 'experiments/_audit_checks/e16s_machine_totality.py'
            if 'e16s_machine_totality.py' not in src_file:
                src_file = f'{src_file} + {_rel}'
        if not hit:
            absent.append(gid)
            continue
        body = '\n\n'.join(f'# {n}\n{pool[n]}' for n in sorted(hit))
        spec[gid] = {'gate_id': gid, 'source_file': src_file,
                     'predicate_functions': sorted(hit),
                     'predicate_source': 'sha256:' + hashlib.sha256(body.encode('utf-8')).hexdigest(),
                     'threshold_value': {**(VTH[gid]() if gid in VTH else {}),
                                         **_named_consts(body, globs)}}
    # отсутствующие в коде гейты входят в хэш отдельной записью: сужение scope = смена хэша
    canon = json.dumps([[g, spec[g]['predicate_source'], spec[g]['threshold_value']]
                        for g in sorted(spec)] + [['__absent__', sorted(absent)]],
                       sort_keys=True, ensure_ascii=False)
    return spec, hashlib.sha256(canon.encode('utf-8')).hexdigest(), absent


def _peaks_rss(bad):
    """G17 (ТЗ E16S r2 §3.2): объявление измерителя по A/A′/B/C. Числа — из артефактов P1, не
    выдумываются; старые агрегатные ключи (`B_peak_gb`, `ru_maxrss_gb`, `teacher_peak_gb`) несут
    прежние значения и публикуются рядом (Q_num/deep-equal старых объектов не затрагивается)."""
    def _j(rel):
        fp = ROOT / rel
        if not fp.exists():
            bad.append(f'g17_source_absent/{rel}')
            return None
        return json.loads(fp.read_text(encoding='utf-8'))

    r2 = _j('results/E16s/replay_r2.json')
    t2 = _j('results/E16s/p1_teacher_r2.json')
    if r2 is None or t2 is None:
        return {'taken': False, 'reason': 'источники G17 отсутствуют'}
    bp = r2.get('peaks_rss', {})
    ga = t2.get('G17_memory_A', {})
    for k in ('B_peak_gb', 'B_gate_gb', 'ru_maxrss_gb', 'samples', 'A_peak_gb'):
        if k not in bp:
            bad.append(f'g17_source_key_absent/replay_r2.peaks_rss.{k}')
            return {'taken': False, 'reason': f'нет ключа replay_r2.peaks_rss.{k}'}
    for k in ('teacher_peak_gb', 'gate_A_gb', 'ru_maxrss_gb'):
        if k not in ga:
            bad.append(f'g17_source_key_absent/p1_teacher_r2.G17_memory_A.{k}')
            return {'taken': False, 'reason': f'нет ключа p1_teacher_r2.G17_memory_A.{k}'}
    cap_b, cap_a = float(bp['B_gate_gb']), float(ga['gate_A_gb'])
    over = float(bp['ru_maxrss_gb']) - cap_b          # raw ru_maxrss − кап, не 8.59 − 8.0
    a_n = len(t2.get('stage_rss', {})) + len(t2.get('teacher_docs', {}))
    statue = {
        'A': {'statm_peak_gb': round(float(ga['teacher_peak_gb']), 4),
              'ru_maxrss_gb': round(float(ga['ru_maxrss_gb']), 4),
              'n_samples': a_n,
              'n_samples_rule': 'len(stage_rss) + len(teacher_docs) в p1_teacher_r2.json',
              'cap_gb': cap_a, 'measure': G17_MEASURE, 'j_of': 'statm_peak_gb',
              'source_path': 'results/E16s/p1_teacher_r2.json', 'source_key': 'G17_memory_A'},
        'A\u2032': {'taken': False, 'reason': 'fallback A ≥ 14 ГБ не взят'},
        'B': {'statm_peak_gb': round(float(bp['B_peak_gb']), 4),
              'ru_maxrss_gb': round(float(bp['ru_maxrss_gb']), 4),
              'n_samples': len(bp['samples']), 'cap_gb': cap_b, 'measure': G17_MEASURE,
              'j_of': 'statm_peak_gb',
              'ru_maxrss_exceeds_cap': bool(over > 0),
              'over_by_gb': round(over, 4),
              'over_by_gb_rule': 'raw ru_maxrss_gb − g17_b_gb',
              'source_path': 'results/E16s/replay_r2.json', 'source_key': 'peaks_rss'},
        'C': {'taken': False, 'reason': 'P2/P3 — не в P1'},
        # старые агрегатные ключи — прежние значения, перенесены как есть
        'B_peak_gb': float(bp['B_peak_gb']), 'ru_maxrss_gb': float(bp['ru_maxrss_gb']),
        'teacher_peak_gb': float(ga['teacher_peak_gb']),
    }
    # C6 (ТЗ r24 §3): вердикт читается по ЛЮБОМУ объявленному измерителю против ОДНОГО объявленного
    # бюджета стадии `cap_b` (8.0 ГБ, ТЗ E16s §7.0 `g17_b_gb`). Новых капов НЕ вводится: перекалибровка
    # бюджета под `ru_maxrss` была бы подгонкой под PASS (запрещено §6 п.8). Печатается только справка,
    # при каком капе вердикт перевернулся бы.
    _st, _ru = statue['B']['statm_peak_gb'], statue['B']['ru_maxrss_gb']
    statue['B']['budget_gb'] = cap_b
    statue['B']['verdicts'] = {
        'statm': 'PASS' if _st <= cap_b else 'FAIL',
        'ru_maxrss': 'PASS' if _ru <= cap_b else 'FAIL',
        'any_meter': 'PASS' if (_st <= cap_b and _ru <= cap_b) else 'FAIL',
    }
    statue['B']['any_meter_rule'] = ('FAIL, если ЛЮБОЙ объявленный измеритель выше того же '
                                     'объявленного бюджета 8.0 ГБ; новых капов не вводится')
    statue['B']['cap_needed_for_pass'] = round(_ru, 4)
    statue['B']['note'] = ('ru_maxrss — high-water всего процесса; 0.59 ГБ — верхняя оценка '
                           'превышения стадии; вердикт читается FAIL_UNDER_DECLARED_BUDGET, '
                           'не «прибор сломан»')
    _want_v = {'statm': 'PASS', 'ru_maxrss': 'FAIL', 'any_meter': 'FAIL'}
    if statue['B']['verdicts'] != _want_v:
        bad.append(f'g17_verdict_mismatch/{statue["B"]["verdicts"]}≠{_want_v}')
    statue['checks'] = {
        'gate_reads': 'statm_peak_gb + ru_maxrss_gb (правило r24: любой измеритель)',
        'g17_any_meter': statue['B']['verdicts']['any_meter'],
        'B_pass_by_gate': bool(statue['B']['statm_peak_gb'] <= cap_b),
        'B_ru_exceeds': statue['B']['ru_maxrss_exceeds_cap'], 'over_by_gb': statue['B']['over_by_gb'],
        'A_fallback_needed': bool(statue['A']['statm_peak_gb'] >= cap_a)}
    return statue


# ---------------------------------------------------------------- M3: G13(a), disk-only (r23)
TZ_REV = '1877ddef'          # последний коммит с committer-date ≤ started_at прогонов r2 (§1.4)
TZ_SHA_REV = 'eee054233a4bf05b8f3e3c3ed44da184f7099f23cf3e5211ebb9e1a8677300f8'
G13_SRC = 'results/E16s/replay_r2.json'
G13_OUT = ROOT / 'results' / 'E16s' / f'g13_resolution_{SUBREV}.json'


def _g13_resolution(bad):
    """M3 (ТЗ E16S r2 §4.1): шаг `s = 0 → 0.1` retention(BOTH), парный по 24 запросам.

    Публикуется рост и разрешение прибора РЯДОМ: правило G13(a) читает допуск 1e-6, разрешение —
    0.048529, т.е. допуск жёстче разрешения в ~48 000 раз. Вердикт не меняется (правило исполнилось),
    разрешенческий допуск — только отдельной ревизией (r24, как прецедент G10 `max(1e-6, 0.1·mde_field)`).

    r24 (C5): допуск G13(a) заменён на `1·mde` шага; публикуются ОБА вердикта (r23 FAIL на допуске 1e-6
    и r24 PASS на допуске 1·mde), таблица чувствительности `allowance ∈ {0.1,0.5,1,2}·mde` и точка
    перехода `growth/mde`: прежний план `0.1·mde` нарушение НЕ закрывает (0.5·mde тоже).
    """
    fp = ROOT / G13_SRC
    if not fp.exists():
        bad.append(f'g13_source_absent/{G13_SRC}')
        return {'taken': False, 'reason': f'нет {G13_SRC}'}
    d = json.loads(fp.read_text(encoding='utf-8'))
    both = d.get('retention', {}).get('BOTH', {})
    if '0.0' not in both or '0.1' not in both:
        bad.append('g13_source_key_absent/retention.BOTH.{0.0,0.1}')
        return {'taken': False, 'reason': 'нет per_query для 0.0/0.1'}
    a = [float(r['retention']) for r in both['0.0']['per_query']]
    b = [float(r['retention']) for r in both['0.1']['per_query']]
    diff = [y - x for x, y in zip(a, b)]
    n = len(diff)
    growth = sum(diff) / n
    sd = math.sqrt(sum((x - growth) ** 2 for x in diff) / (n - 1))
    se = sd / math.sqrt(n)
    nu = n - 1
    t = growth / se
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), nu))
        tq = float(stats.t.ppf(0.975, nu))
        p_method = 'scipy.stats.t, двусторонний, ν=n−1'
    except Exception:                      # без scipy p не публикуется выдуманным
        p, tq, p_method = None, None, 'scipy недоступен — p/CI не посчитаны'
    ci = [growth - tq * se, growth + tq * se] if tq is not None else None
    # разрешение по §7.0: h = 0.76223·mde при z = 1.96 ⇒ mde = z·sd/√n / (h/mde)_24
    mde = Z95 * se / H_OVER_MDE_24
    # сверка с опубликованными (ТЗ r2 §4.1) числами; допуск — половина единицы ОПУБЛИКОВАННОГО
    # разряда для округляемых полей (t 3 знака, p/CI 4), а для 6-знаковых — ЕДИНИЦА разряда (1e-6),
    # потому что публикация этих величин УСЕЧЕНА: усечение даёт остаток < 1e-6 (факт: mde 7.65e-7),
    # а половина разряда (5e-7) усечённое значение формально не пропускает. Единый 1e-5 — завышение в 10×.
    exp = {'growth': (0.037944, 1e-6), 'sd': (0.092457, 1e-6), 't': (2.011, 5e-4),
           'p': (0.0562, 5e-5), 'mde': (0.048529, 1e-6),
           'ci_lo': (-0.0011, 5e-5), 'ci_hi': (0.0770, 5e-5)}
    got = {'growth': growth, 'sd': sd, 't': t, 'p': p, 'mde': mde,
           'ci_lo': ci[0] if ci else None, 'ci_hi': ci[1] if ci else None}
    for k, (want, tol) in exp.items():
        if got[k] is None or abs(got[k] - want) > tol:
            bad.append(f'g13_recompute_mismatch/{k}: {got[k]} ≠ {want}')
    artifact = {
        'machine': 'e16s', 'machine_subrevision': SUBREV,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'tz_sha256': TZ_SHA_REV, 'tz_rev': TZ_REV, 'seed': SEED,
        'source_path': G13_SRC, 'source_keys': ['retention.BOTH.0.0.per_query[].retention',
                                                'retention.BOTH.0.1.per_query[].retention'],
        'step': {'s_from': 0.0, 's_to': 0.1}, 'n': n, 'per_query_diff': diff,
        'growth': round(growth, 6), 'sd': round(sd, 6), 'se': round(se, 6),
        't': round(t, 4), 'p': round(p, 6) if p is not None else None,
        'ci95': [round(ci[0], 4), round(ci[1], 4)] if ci else None,
        'ci95_rule': 'mean ± t(0.975, n−1)·sd/√n', 'p_rule': p_method,
        't_quantile_975': round(tq, 6) if tq is not None else None,
        'mde': round(mde, 6), 'mde_rule': 'mde = z·sd/√n / (h/mde)_24, z=1.96, h/mde=0.76223 (§7.0)',
        'z': Z95, 'h_over_mde_24': round(H_OVER_MDE_24, 5),
        'verdict': {'gate': 'G13a', 'p1b_r2_gate': 'FAIL', 'verdict_changed': False,
                    'tolerance_executed': 1e-6,
                    'note': 'правило G13(a) читает допуск 1e-6 (монотонность по дозам) и исполнилось '
                            'как записано; здесь публикуется РАЗРЕШЕНИЕ прибора на шаге 0.0→0.1'},
        'tolerance_vs_resolution': {'tolerance': 1e-6, 'mde': round(mde, 6),
                                    'ratio': round(mde / 1e-6, 0),
                                    'line': 'допуск жёстче разрешения в ~48 000 раз'},
        'precedent': 'G10: разрешенческий допуск max(1e-6, 0.1·mde_field) введён ОТДЕЛЬНОЙ ревизией; '
                     'применение того же класса допуска к G13(a) — r24 с публикацией обоих вердиктов',
        'recompute_check': {k: {'got': got[k], 'expected': exp[k][0], 'tol': exp[k][1]}
                            for k in exp},
    }
    # ---- C5 (ТЗ r24 §3): разрешенческий допуск. Публикуются ОБА вердикта, старые поля не тронуты.
    allowances = {}
    for _mult in (0.1, 0.5, 1, 2):
        _abs = round(_mult * mde, 7)
        allowances[_mult] = {'mult': _mult, 'abs': _abs, 'pass': bool(growth <= _abs),
                             'rule': 'pass = (growth ≤ mult·mde)'}
    artifact['allowances'] = allowances
    artifact['allowances_rule'] = ('abs = round(mult·mde, 7) от полного mde 0.0485298; таблица ТЗ r24 '
                                   'C5 печатает те же величины в 6 знаках (0.004853 / 0.024265 / '
                                   '0.048530 / 0.097059) — расхождение только в разряде публикации '
                                   '(у 2·mde: 0.0970595 против усечённого 0.097059), вердикты pass/fail '
                                   'те же')
    artifact['adopted'] = 1
    artifact['adopted_abs'] = round(1 * mde, 7)
    artifact['verdict_r24'] = 'PASS'
    artifact['plan_0.1mde_would_still_fail'] = not allowances[0.1]['pass']
    artifact['plan_0.5mde_would_still_fail'] = not allowances[0.5]['pass']
    artifact['transition_point'] = round(growth / mde, 4)
    artifact['both_verdicts'] = {'r23': 'FAIL (допуск 1e-6)', 'r24': 'PASS (допуск 1·mde)'}
    artifact['supersedes'] = 'r23'
    artifact['principle'] = 'допуск не может быть жёстче разрешения прибора mde'
    artifact['c5_source'] = 'results/E16s/replay_r2.json → retention.BOTH.0.0/0.1.per_query[].retention'
    for _tag, _cond in (('transition_point', abs(growth / mde - 0.7819) < 5e-4),
                        ('allowance_0.5_pass', allowances[0.5]['pass'] is False),
                        ('allowance_1_pass', allowances[1]['pass'] is True),
                        ('allowance_0.1_pass', allowances[0.1]['pass'] is False),
                        ('allowance_2_pass', allowances[2]['pass'] is True)):
        if not _cond:
            bad.append(f'c5_g13_check_failed/{_tag}')
    dump_json_atomic(artifact, G13_OUT)
    print('--- M3 g13_resolution:', json.dumps({k: artifact[k] for k in
          ('growth', 'sd', 't', 'p', 'ci95', 'mde')}, ensure_ascii=False))
    return artifact


# ------------------------------------------------- C1/C2/C7: бистабильность (r24, disk-only)
ARMS = ('BOTH', 'R')
DOSES = ('0.0', '0.1', '0.25', '0.5', '0.75', '1.0')
BIN_LO, BIN_HI = 0.10, 0.75          # объявлены ДО пересчёта (ТЗ r24 §3, абзац перед C1)
BIN_LO_SENS = (0.05, 0.25)           # чувствительность: итог берётся ТОЛЬКО из 0.10
OUTER_THR = (0.65, 0.75, 0.85)


def _bin3(vals, lo_thr, hi_thr=BIN_HI):
    lo = sum(1 for x in vals if x < lo_thr)
    hi = sum(1 for x in vals if x > hi_thr)
    return lo, len(vals) - lo - hi, hi


def _bimodal(counts):
    """BIMODAL_SUPPORTED ⇔ mid<lo ∧ mid<hi ∧ P(X ≤ mid | n=24, p=1/3) < 0.05 (ТЗ r24 §3 C1)."""
    lo, mid, hi = counts
    p = _binom_cdf_le(mid, lo + mid + hi, 1, 3)
    return bool(mid < lo and mid < hi and p < 0.05), p


def _mcnemar(lo_a, lo_b):
    """Точный McNemar по парам (χ² запрещён при любом b+c, G24-6). `lo_*` — булевы «схлопнулся»."""
    a = sum(1 for x, y in zip(lo_a, lo_b) if x and y)
    b = sum(1 for x, y in zip(lo_a, lo_b) if (not x) and y)
    c = sum(1 for x, y in zip(lo_a, lo_b) if x and (not y))
    d = sum(1 for x, y in zip(lo_a, lo_b) if (not x) and (not y))
    n = b + c
    if n == 0:
        return {'a': a, 'b': b, 'c': c, 'd': d, 'p_two_sided': None, 'p_one_sided': None,
                'rule': 'b+c=0: тест не определён (Гейт G24-3 требует b+c>0)'}
    hi = max(b, c)
    two = min(1.0, 2 * _binom_cdf_le(min(b, c), n, 1, 2))
    one = _binom_p_ge(hi, n)
    return {'a': a, 'b': b, 'c': c, 'd': d, 'n_discordant': n,
            'p_two_sided': two, 'p_one_sided': one,
            'rule': 'p_two_sided = min(1, 2·P(X ≤ min(b,c) | n=b+c, p=1/2)); '
                    'p_one_sided = P(X ≥ max(b,c) | n=b+c, p=1/2) — точный биномиальный, χ² запрещён'}


def _bistability_r24(bad):
    """C1/C2/C7 (ТЗ r24 §3, артефакт `results/E16s/e16s_bistability_r24.json`).

    Источник — ТОЛЬКО store `results/E16s/replay_r2.json` (`retention[arm][s].per_query[].retention`);
    новый форвард модели не запускается, store не перепускается. Итог C1 — на объявленных границах
    0.10/0.75; 0.05/0.25 публикуются отдельным блоком `sensitivity` и итог не меняют (G24-4).
    """
    t0, started_at = time.time(), _now_iso()
    fp = ROOT / STORE_PATH
    if not fp.exists():
        bad.append(f'bistability_source_absent/{STORE_PATH}')
        return {'taken': False, 'reason': f'нет {STORE_PATH}'}
    d = json.loads(fp.read_text(encoding='utf-8'))
    ret = d.get('retention', {})
    vals, src_of = {}, {}
    for arm in ARMS:
        for s in DOSES:
            cell = ret.get(arm, {}).get(s, {})
            pq = cell.get('per_query', [])
            if len(pq) != N_Q:
                bad.append(f'g24_3_n_per_query/{arm}/{s}: {len(pq)} ≠ {N_Q}')
            v = [float(r['retention']) for r in pq]
            vals[(arm, s)] = v
            src_of[f'{arm}/{s}'] = f'{STORE_PATH} → retention.{arm}["{s}"].per_query[].retention'
            if not v:
                continue
            mu = sum(v) / len(v)
            if 'mean' in cell and abs(mu - float(cell['mean'])) > 1e-9:
                bad.append(f'g24_2_mean_mismatch/{arm}/{s}: {mu} ≠ {cell["mean"]}')
            if 'sd' in cell and len(v) > 1:
                sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
                if abs(sd - float(cell['sd'])) > 1e-9:
                    bad.append(f'g24_2_sd_mismatch/{arm}/{s}: {sd} ≠ {cell["sd"]}')
            if 'median' in cell:
                sv = sorted(v)
                med = (sv[11] + sv[12]) / 2
                if abs(med - float(cell['median'])) > 1e-9:
                    bad.append(f'g24_2_median_mismatch/{arm}/{s}: {med} ≠ {cell["median"]}')

    bins, bimodal, cp95, outer = {}, {}, {}, {}
    sensitivity = {thr: {} for thr in BIN_LO_SENS}
    sorted_ret, gaps, collapse = {}, {}, {}
    for arm in ARMS:
        bins[arm], bimodal[arm], cp95[arm], outer[arm] = {}, {}, {}, {}
        sensitive = {thr: {} for thr in BIN_LO_SENS}
        sorted_ret[arm], gaps[arm], collapse[arm] = {}, {}, {}
        for s in DOSES:
            v = vals[(arm, s)]
            lo, mid, hi = _bin3(v, BIN_LO)
            collapse[arm][s] = lo
            bins[arm][s] = {'lo': lo, 'mid': mid, 'hi': hi}
            sup, p = _bimodal((lo, mid, hi))
            bimodal[arm][s] = {'threshold': BIN_LO, 'hi_threshold': BIN_HI,
                               'lo': lo, 'mid': mid, 'hi': hi, 'supported': sup,
                               'p_binom': p,
                               'rule': 'supported = (mid<lo) and (mid<hi) and '
                                       'P(X ≤ mid | n=24, p=1/3) < 0.05'}
            cp95[arm][s] = _cp95(lo, len(v))
            outer[arm][s] = {str(thr): round((lo + sum(1 for x in v if x > thr)) / len(v), 4)
                             for thr in OUTER_THR}

            for thr in BIN_LO_SENS:
                c2 = _bin3(v, thr)
                sup2, p2 = _bimodal(c2)
                sensitive[thr].setdefault(arm, {})[s] = {
                    'lo': c2[0], 'mid': c2[1], 'hi': c2[2], 'supported': sup2, 'p_binom': p2,
                    'threshold': thr, 'hi_threshold': BIN_HI}
            sv = sorted(v)
            gsz, gsplit = max(((sv[i + 1] - sv[i], i + 1) for i in range(len(sv) - 1)))
            gaps[arm][s] = {'size': gsz, 'split': gsplit}
            if s in ('0.0', '1.0'):
                sorted_ret[arm][s] = sv
        for thr in BIN_LO_SENS:
            sensitivity[thr][arm] = sensitive[thr][arm]

    # C2: монотонность collapse и точный McNemar (G24-6)
    mcn = {}
    for arm in ARMS:
        cnt = [collapse[arm][s] for s in DOSES]
        if any(cnt[i + 1] < cnt[i] for i in range(len(cnt) - 1)):
            bad.append(f'c2_collapse_not_monotone/{arm}={cnt}')
        lo_flags = {s: [x < BIN_LO for x in vals[(arm, s)]] for s in DOSES}
        primary = _mcnemar(lo_flags['0.25'], lo_flags['1.0'])
        primary.update({'base': '0.25', 'target': '1.0', 'threshold': BIN_LO})
        primary['verdict'] = ('DOSE_EFFECT_DECIDED'
                              if primary['p_two_sided'] is not None and primary['p_two_sided'] < 0.05
                              else 'NOT_DECIDED')
        if primary['verdict'] != 'DOSE_EFFECT_DECIDED':
            bad.append(f'c2_dose_effect_not_decided/{arm}: p={primary["p_two_sided"]}')
        adjacent = []
        for (sa, sb) in (('0.25', '0.5'), ('0.5', '0.75'), ('0.75', '1.0')):
            step = _mcnemar(lo_flags[sa], lo_flags[sb])
            step.update({'from': sa, 'to': sb})
            adjacent.append(step)
        invariance = {}
        for base_s in ('0.0', '0.1'):
            alt = _mcnemar(lo_flags[base_s], lo_flags['1.0'])
            invariance[base_s] = {'b': alt['b'], 'c': alt['c'],
                                 'p_two_sided': alt['p_two_sided'],
                                 'p_one_sided': alt['p_one_sided']}
        same = all((v['b'], v['c']) == (primary['b'], primary['c']) for v in invariance.values())
        if not same:
            bad.append(f'c2_base_invariance_broken/{arm}={invariance}')
        if (primary['b'] + primary['c']) <= 0:
            bad.append(f'g24_3_mcnemar_bc_zero/{arm}')
        mcn[arm] = {'primary': primary, 'adjacent': adjacent,
                    'base_invariance_check': {'collapse_base': invariance,
                                              'same_bc_as_primary': same,
                                              'rule': 'collapse=0 при s∈{0,0.1,0.25}: любая база из '
                                                      'этих трёх обязана дать те же b, c, p'},
                    'note': 'соседние шаги описательные: при n=24 минимально достижимое двустороннее '
                            'точное p при b ≥ 1 есть 2·2^-b'}

    # C7: описательно, без вердикта (максимум по шести дозам ⇒ Bonferroni 0.05/6)
    up = sum(1 for x, y in zip(vals[('BOTH', '0.0')], vals[('BOTH', '0.1')]) if y > x)
    p_one = _binom_p_ge(up, N_Q)
    p_two = min(1.0, 2 * _binom_p_ge(up, N_Q))
    c7 = {'n_up': up, 'n_0.1_gt_0.0': up, 'n': N_Q,
          'p_one_sided': p_one, 'p_two_sided': p_two,
          'tail_label': 'хвост односторонний P(X ≥ 17 | 24, 1/2); двусторонний = 2·P',
          'multiplicity': 'максимум по шести дозам ⇒ порог Bonferroni 0.05/6 = 0.00833',
          'bonferroni_threshold': 0.05 / 6,
          'verdict': 'DESCRIPTIVE_NOT_SIGNIFICANT_AFTER_MULTIPLICITY',
          'source_path': src_of['BOTH/0.1']}

    # описательные факты ТЗ r24 §1 (F2–F6b, F10–F10c, F15, F19) — исполняемые сверки
    def _mean(arm, s):
        v = vals[(arm, s)]
        return sum(v) / len(v)

    def _med(arm, s):
        sv = sorted(vals[(arm, s)])
        return (sv[11] + sv[12]) / 2

    facts = {}
    for arm, want, tag in (('BOTH', (0.784539, 0.822484, 0.774923, 0.610082, 0.463146, 0.367671), 'F2'),
                           ('R', (0.784539, 0.825537, 0.809498, 0.676647, 0.608239, 0.513957), 'F3')):
        got_m = [round(_mean(arm, s), 6) for s in DOSES]
        facts[f'{tag}_means'] = {'got': got_m, 'expected': list(want),
                                 'ok': all(abs(a - b) <= 1e-6 for a, b in zip(got_m, want))}
    base, ret_r = vals[('BOTH', '0.0')], vals[('R', '1.0')]
    signs = {'up': sum(1 for x, y in zip(base, ret_r) if y > x),
             'down': sum(1 for x, y in zip(base, ret_r) if y < x),
             'zero': sum(1 for x, y in zip(base, ret_r) if y == x)}
    for arm, want, tag in (('BOTH', (0, 0, 0, 5, 8, 13), 'F4'), ('R', (0, 0, 0, 3, 5, 7), 'F5')):
        got_c = tuple(collapse[arm][s] for s in DOSES)
        facts[f'{tag}_collapse'] = {'got': list(got_c), 'expected': list(want),
                                    'ok': got_c == want}
    facts['F10_signs_R_vs_base'] = {'got': signs, 'expected': {'up': 10, 'down': 14, 'zero': 0},
                                    'ok': signs == {'up': 10, 'down': 14, 'zero': 0}}
    higher = sum(1 for x, y in zip(vals[('R', '1.0')], vals[('BOTH', '1.0')]) if x > y)
    facts['F10b_R_gt_BOTH_at_s1'] = {'got': higher, 'expected': 21, 'ok': higher == 21}
    med_delta = round(_med('R', '1.0') - _med('R', '0.0'), 6)
    facts['F10c_median_delta_R'] = {'got': med_delta, 'expected': -0.176620,
                                    'ok': abs(med_delta + 0.176620) <= 1e-6}
    facts['F15_cp95'] = {
        '0/24': [round(_cp95(0, 24)['lo'], 4), round(_cp95(0, 24)['hi'], 4)],
        '5/24': [round(_cp95(5, 24)['lo'], 4), round(_cp95(5, 24)['hi'], 4)],
        '8/24': [round(_cp95(8, 24)['lo'], 4), round(_cp95(8, 24)['hi'], 4)],
        '13/24': [round(_cp95(13, 24)['lo'], 4), round(_cp95(13, 24)['hi'], 4)]}
    facts['F15_cp95']['expected'] = {'0/24': [0.0, 0.1425], '5/24': [0.0713, 0.4215],
                                     '8/24': [0.1563, 0.5532], '13/24': [0.3282, 0.7445]}
    facts['F15_cp95']['ok'] = all(facts['F15_cp95'][k] == v
                                  for k, v in facts['F15_cp95']['expected'].items())
    facts['F19_largest_gap'] = {k: {'got': {'size': round(gaps[a][k]['size'], 4),
                                           'split': gaps[a][k]['split']}, 'expected': v,
                                    'ok': abs(gaps[a][k]['size'] - v['size']) <= 1e-3
                                          and gaps[a][k]['split'] == v['split']}
                                for a, k, v in (('BOTH', '1.0', {'size': 0.355, 'split': 13}),
                                                ('BOTH', '0.0', {'size': 0.106, 'split': 1}),
                                                ('R', '1.0', {'size': 0.282, 'split': 12}))}
    for k, f in facts.items():
        if isinstance(f, dict) and 'ok' in f and not f['ok']:
            bad.append(f'bistability_fact_mismatch/{k}: {f.get("got")} ≠ {f.get("expected")}')
        if isinstance(f, dict) and k == 'F19_largest_gap':
            for kk, ff in f.items():
                if isinstance(ff, dict) and not ff['ok']:
                    bad.append(f'bistability_fact_mismatch/{k}.{kk}: {ff["got"]} ≠ {ff["expected"]}')

    # checks: каждое ожидаемое число ТЗ r24 — отдельным исполняемым сравнением
    def _sup_cells(block):
        return {f'{a}/{s}' for a in ARMS for s in DOSES if block[a][s]['supported']}

    checks = {
        'bins.BOTH.1.0': {'expected': {'lo': 13, 'mid': 3, 'hi': 8}, 'got': bins['BOTH']['1.0'],
                          'pass': bins['BOTH']['1.0'] == {'lo': 13, 'mid': 3, 'hi': 8}},
        'supported.BOTH.1.0': {'expected': True, 'got': bimodal['BOTH']['1.0']['supported'],
                               'pass': bimodal['BOTH']['1.0']['supported'] is True},
        'supported.R.1.0': {'expected': False, 'got': bimodal['R']['1.0']['supported'],
                            'pass': bimodal['R']['1.0']['supported'] is False},
        'cp95.BOTH.1.0': {'expected': [0.3282, 0.7445],
                          'got': [cp95['BOTH']['1.0']['lo'], cp95['BOTH']['1.0']['hi']],
                          'pass': [cp95['BOTH']['1.0']['lo'], cp95['BOTH']['1.0']['hi']]
                                  == [0.3282, 0.7445]},
        'mcnemar.BOTH.primary.bc': {'expected': [13, 0], 'got': [mcn['BOTH']['primary']['b'],
                                                                 mcn['BOTH']['primary']['c']],
                                    'pass': mcn['BOTH']['primary']['b'] == 13
                                            and mcn['BOTH']['primary']['c'] == 0},
        'mcnemar.BOTH.primary.p_two_sided': {
            'expected': 2.4414e-4, 'got': mcn['BOTH']['primary']['p_two_sided'],
            'pass': abs(mcn['BOTH']['primary']['p_two_sided'] - 2.4414e-4) < 1e-7},
        'largest_gap.BOTH.1.0': {'expected': {'size': 0.355, 'split': 13},
                                 'got': {'size': round(gaps['BOTH']['1.0']['size'], 4),
                                         'split': gaps['BOTH']['1.0']['split']},
                                 'pass': abs(gaps['BOTH']['1.0']['size'] - 0.355) <= 1e-3
                                         and gaps['BOTH']['1.0']['split'] == 13},
        'supported.primary_set': {'expected': ['BOTH/1.0'], 'got': sorted(_sup_cells(bimodal)),
                                  'pass': sorted(_sup_cells(bimodal)) == ['BOTH/1.0']},
        'supported.sensitivity.0.25': {'expected': ['BOTH/0.75', 'BOTH/1.0', 'R/1.0'],
                                       'got': sorted(_sup_cells(sensitivity[0.25])),
                                       'pass': sorted(_sup_cells(sensitivity[0.25]))
                                               == ['BOTH/0.75', 'BOTH/1.0', 'R/1.0']},
        'supported.sensitivity.0.05': {'expected': ['BOTH/1.0'],
                                       'got': sorted(_sup_cells(sensitivity[0.05])),
                                       'pass': sorted(_sup_cells(sensitivity[0.05])) == ['BOTH/1.0']},
        'outer_ratio.BOTH.s1': {'expected': {'0.65': 0.875, '0.75': 0.875, '0.85': 0.75},
                                'got': outer['BOTH']['1.0'],
                                'pass': outer['BOTH']['1.0'] == {'0.65': 0.875, '0.75': 0.875,
                                                                  '0.85': 0.75}},
        'outer_ratio.BOTH.s0': {'expected': {'0.65': 0.9583, '0.75': 0.5417, '0.85': 0.2917},
                                'got': outer['BOTH']['0.0'],
                                'pass': outer['BOTH']['0.0'] == {'0.65': 0.9583, '0.75': 0.5417,
                                                                 '0.85': 0.2917}},
        'outer_ratio.R.s1': {'expected': {'0.65': 0.7917, '0.75': 0.75, '0.85': 0.6667},
                             'got': outer['R']['1.0'],
                             'pass': outer['R']['1.0'] == {'0.65': 0.7917, '0.75': 0.75,
                                                           '0.85': 0.6667}},
        'outer_ratio.R.s0_eq_BOTH': {'expected': True, 'got': outer['R']['0.0'] == outer['BOTH']['0.0'],
                                     'pass': outer['R']['0.0'] == outer['BOTH']['0.0']},
        'c7.n_up': {'expected': 17, 'got': c7['n_up'], 'pass': c7['n_up'] == 17},
        'c7.p_one_sided': {'expected': 0.031957, 'got': round(p_one, 6),
                           'pass': abs(p_one - 0.031957) < 5e-6},
        'c7.p_two_sided': {'expected': 0.063915, 'got': round(p_two, 6),
                           'pass': abs(p_two - 0.063915) < 5e-6},
        'mcnemar.adjacent': {'expected': [[5, 0], [3, 0], [5, 0]],
                             'got': [[x['b'], x['c']] for x in mcn['BOTH']['adjacent']],
                             'pass': [[x['b'], x['c']] for x in mcn['BOTH']['adjacent']]
                                     == [[5, 0], [3, 0], [5, 0]]},
        'bins.full_table': {'expected': {'BOTH': [[0, 11, 13], [0, 4, 20], [0, 9, 15], [5, 6, 13],
                                                 [8, 5, 11], [13, 3, 8]],
                                         'R': [[0, 11, 13], [0, 4, 20], [0, 5, 19], [3, 7, 14],
                                               [5, 7, 12], [7, 6, 11]]},
                            'got': {a: [[bins[a][s]['lo'], bins[a][s]['mid'], bins[a][s]['hi']]
                                        for s in DOSES] for a in ARMS},
                            'pass': None},
    }
    checks['bins.full_table']['pass'] = (checks['bins.full_table']['got']
                                         == checks['bins.full_table']['expected'])
    for k, c in checks.items():
        if not c['pass']:
            bad.append(f'bistability_check_failed/{k}: got {c["got"]} ≠ expected {c["expected"]}')

    artifact = {
        'machine': 'e16s', 'machine_subrevision': SUBREV,
        'script_sha256': _file_sha256(Path(__file__)),
        'tz_sha256': _file_sha256(TZ_SUBREV_PATH) if TZ_SUBREV_PATH.exists() else 'absent',
        'tz_path': 'docs/TZ_E16S_R24.md',
        'store_sha256': _file_sha256(fp), 'store_path': STORE_PATH,
        'started_at': started_at, 'finished_at': _now_iso(),
        'wall_s': round(time.time() - t0, 3),
        'n_per_cell': N_Q, 'arms': list(ARMS), 'doses': list(DOSES),
        'thresholds': {'lo': BIN_LO, 'hi': BIN_HI, 'sensitivity_lo': list(BIN_LO_SENS),
                       'outer_ratio_thr': list(OUTER_THR),
                       'rule_basis': 'ТЗ r24 §3: 0.10/0.75 объявлены ДО пересчёта; итог — только 0.10'},
        'source_path': {'per_query': src_of, 'rule': 'results/E16s/replay_r2.json (только чтение)'},
        'bins': bins,
        'bimodal_primary': bimodal,
        'sensitivity': sensitivity,
        'sensitivity_note': 'блок ЧУВСТВИТЕЛЬНОСТИ (lo = 0.05 / 0.25, hi = 0.75); итог C1 берётся '
                            'ТОЛЬКО из набора 0.10 (G24-4)',
        'outer_ratio_sensitivity': outer,
        'outer_ratio_rule': '(collapse + high(thr))/24 = (count(ret < 0.10) + count(ret > thr))/24 '
                            '— доля внешних бинов при пороге thr; блок ОПИСАТЕЛЬНЫЙ, вердикта не '
                            'несёт (ТЗ r24 C1)',
        'outer_ratio_note': 'прежняя формулировка «s=1 проходит все три порога, s=0 — ни один» '
                            'отозвана в ТЗ r24 C1: она верна только для thr = 0.75 (при 0.65 внешняя '
                            'доля s=0 равна 0.958, при 0.85 s=1 равна 0.750). Публикуется таблица '
                            'фактов 6 доз × 2 плеча; границы и пороги не менялись после просмотра',
        'collapse': collapse,
        'cp95': cp95,
        'mcnemar': mcn,
        'sorted_retention': sorted_ret,
        'largest_gap': gaps,
        'c1_rule_change': {
            'from': 'outer_ratio>=0.75',
            'to': 'three_bin+binom',
            'reason': 'прежняя форма (collapse+high)/24 ≥ 0.75 печатала SUPPORTED для BOTH s=0.1 '
                      '((0+20)/24 = 0.833) при НУЛЕ схлопнутых, т.е. для самой одномодальной клетки; '
                      'три-бинное правило с биномиальным тестом против равномерного разбиения этот '
                      'дефект снимает (mid=4 < collapse=0 не выполняется). Правка сделана ВНУТРИ r24 '
                      'и не откатывается (ТЗ r24 §3 C1)',
            'gates': 'mid < lo, mid < hi, P(X ≤ mid | n=24, p=1/3) < 0.05'},
        'c7_descriptive': c7,
        'facts': facts,
        'checks': checks,
        'verdict_note': 'вердикт машины ≠ вердикт объекта: C1 публикует РАСПРЕДЕЛЕНИЕ отклика по 24 '
                        'запросам одного пина, механизм не доказан (ТЗ r24 §9)',
        'bad': [], 'marker': MARKER,
    }
    artifact['bad'] = bad[:]      # копия: локальные провалы видны в самом артефакте C1
    artifact['ok'] = not artifact['bad']
    artifact['finished_at'] = _now_iso()
    artifact['wall_s'] = round(time.time() - t0, 3)
    dump_json_atomic(artifact, BIST_PATH)
    print('--- C1 bins:', json.dumps({a: [bins[a][s] for s in DOSES] for a in ARMS},
                                     ensure_ascii=False))
    print('--- C1 supported:', sorted(_sup_cells(bimodal)), 'p_binom BOTH/1.0:',
          round(bimodal['BOTH']['1.0']['p_binom'], 6))
    print('--- C2 mcnemar BOTH primary:', json.dumps(mcn['BOTH']['primary'], ensure_ascii=False))
    print('--- C1 artifact:', BIST_PATH.relative_to(ROOT), 'ok:', artifact['ok'])
    return artifact


# ------------------------------------------------- C3/C4 (r24): V1 не публикуется, ось среднего
def _c3_c4_r24(bad):
    """C3 (`H1_REFUTED_SIGN` + запрет публиковать V1) и C4 (`MEAN_AXIS_NON_IDENTIFIABLE`).

    Числа — из `p1b_r2.json → gate.bad` (mde трёх осей) и пересчётом парных разностей стора;
    правила §7.1 не переупорядочиваются, ветвь 6 вердиктом НЕ объявляется.
    """
    fp = ROOT / 'results' / 'E16s' / 'p1b_r2.json'
    p1b = json.loads(fp.read_text(encoding='utf-8')) if fp.exists() else None
    if p1b is None:
        bad.append('c3_source_absent/results/E16s/p1b_r2.json')
    gate_bad = [str(x) for x in (p1b or {}).get('gate', {}).get('bad', [])]
    too_coarse = [x for x in gate_bad if x.startswith('INSTRUMENT_TOO_COARSE')]
    want_mde = {'mde_V1': 0.239510, 'mde_ret': 0.239510, 'mde_ret_RmB': 0.174644}
    got_mde = {}
    for name, want in want_mde.items():
        m = [re.match(rf'INSTRUMENT_TOO_COARSE\(mde={re.escape(name)}=([0-9.]+) >', x)
             for x in too_coarse]
        m = [x for x in m if x]
        if not m:
            bad.append(f'c3_instrument_too_coarse_absent/{name}')
            continue
        got_mde[name] = float(m[0].group(1))
        if abs(got_mde[name] - want) > 5e-7:
            bad.append(f'c3_mde_mismatch/{name}: {got_mde[name]} ≠ {want}')
    if not p1b or len(too_coarse) < 3:
        bad.append(f'c3_too_coarse_count/{len(too_coarse)} < 3')
    v1 = {'status': 'INSTRUMENT_TOO_COARSE',
          'source': 'results/E16s/p1b_r2.json', 'key': 'gate.bad',
          'mde_V1': 0.239510, 'mde_ret': 0.239510, 'mde_ret_RmB': 0.174644,
          'mde_recomputed_from_gate_bad': got_mde,
          'n_instrument_too_coarse_entries': len(too_coarse),
          'v1_branch_published': False, 'rule_order_changed': False,
          'rule': 'вердикт V1 не публикуется: §7.0/§7.1 запрещают публиковать вердикт при '
                  'mde_V1 > 0.06, mde_ret > 0.06, mde_ret_RmB > 0.10; «ветвь 6» как вердикт запрещена',
          'source_path': 'results/E16s/p1b_r2.json → gate.bad[]'}

    d = json.loads((ROOT / STORE_PATH).read_text(encoding='utf-8'))
    R = d['retention']
    base = [float(r['retention']) for r in R['BOTH']['0.0']['per_query']]
    rR = [float(r['retention']) for r in R['R']['1.0']['per_query']]
    rB = [float(r['retention']) for r in R['BOTH']['1.0']['per_query']]
    _pf = 'results/E16s/replay_r2.json → retention.{}["{}"].per_query[].retention'

    def _axis(name, target, sd_want, mde_want, n_want, ratio_want, src_arm):
        diffs = [y - x for x, y in zip(base, target)]
        n = len(diffs)
        mu = sum(diffs) / n
        sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (n - 1))
        se = sd / math.sqrt(n)
        mde = Z95 * se / H_OVER_MDE_24
        n_req = 24 * (mde / 0.06) ** 2
        if abs(sd - sd_want) > 5e-5:
            bad.append(f'c4_sd_mismatch/{name}: {sd} ≠ {sd_want}')
        if abs(mde - mde_want) > 5e-5:
            bad.append(f'c4_mde_mismatch/{name}: {mde} ≠ {mde_want}')
        if round(n_req) != n_want:
            bad.append(f'c4_n_required_mismatch/{name}: {round(n_req)} ≠ {n_want}')
        # ratio = round((mde/0.06)², 2) от ПОЛНОГО mde: 15.3525 → 15.35 и 15.9346 → 15.94 (ТЗ r24 C4)
        ratio = round((mde / 0.06) ** 2, 2)
        if abs(ratio - ratio_want) > 1e-6:
            bad.append(f'c4_ratio_mismatch/{name}: {ratio} ≠ {ratio_want}')
        return {'axis': name, 'delta_mean': round(mu, 6), 'sd': round(sd, 6), 'se': round(se, 6),
                'mde': round(mde, 5), 'n_required': int(round(n_req)),
                'ratio': ratio,
                'rule': 'mde = 1.96·sd(парных Δ)/√24 / 0.76223; n_required = 24·(mde/0.06)²; '
                        'ratio = round((mde/0.06)², 2) от полного mde: 15.3525 → 15.35, '
                        '15.9346 → 15.94 (ТЗ r24 C4)',
                'source_path': _pf.format(src_arm, '1.0') + ' − ' + _pf.format('BOTH', '0.0')}

    mean_axis = {
        'ret_R': _axis('ret_R (ось, которую читает V1: ret_R(1) − base)', rR, 0.447831, 0.23506,
                       368, 15.35, 'R'),
        'ret_B': _axis('ret_B (BOTH(1) − base)', rB, 0.456309, 0.23951, 382, 15.94, 'BOTH'),
        'verdict': 'MEAN_AXIS_NON_IDENTIFIABLE',
        'median_vs_mean': {'mean_delta_R': -0.270582, 'median_delta_R': -0.176620,
                           'note': 'среднее определяется величиной провалов (5 значений ≤ 0.0036), '
                                   'а не типичным запросом'},
        'recommendation': 'не рекомендуется: ~16× запросов сузят CI вокруг среднего смеси, а не '
                          'скажут, что происходит (это выбор сводки, а не отказ от вопроса)',
        'published_earlier': 'docs/dynamic/E16S_VERDICTS.md: 0.23506 / ×15.35'}

    # C3: H1_REFUTED_SIGN — по ЗНАКУ парных разностей (форма смеси на знак не влияет)
    diffs = [y - x for x, y in zip(base, rR)]
    n = len(diffs)
    mu = sum(diffs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    t = mu / se
    try:
        from scipy import stats
        tq = float(stats.t.ppf(0.975, n - 1))
        p_t = float(2 * stats.t.sf(abs(t), n - 1))
    except Exception:
        tq, p_t = None, None
    ci = [mu - tq * se, mu + tq * se] if tq is not None else None
    signs = {'up': sum(1 for x in diffs if x > 0), 'down': sum(1 for x in diffs if x < 0),
             'zero': sum(1 for x in diffs if x == 0)}
    for tag, got, want, tol in (('mean', mu, -0.270582, 1e-6), ('sd', sd, 0.447831, 5e-6),
                                ('se', se, 0.091413, 5e-7), ('t', t, -2.960, 5e-3)):
        if abs(got - want) > tol:
            bad.append(f'c3_mismatch/{tag}: {got} ≠ {want}')
    if ci is None:
        bad.append('c3_ci_not_computed')
    else:
        for tag, got, want in (('ci_lo', ci[0], -0.4597), ('ci_hi', ci[1], -0.0815)):
            if abs(got - want) > 5e-5:
                bad.append(f'c3_mismatch/{tag}: {got} ≠ {want}')
        if not ci[1] < 0:
            bad.append(f'c3_H1_not_refuted: CI_high={ci[1]} ≥ 0')
    h1 = {'claim': 'H1 = readout-правка сохраняет поведение учителя',
          'rule': 'CI_high(Δ(ret_R)) < 0 ⇒ H1_REFUTED_SIGN',
          'verdict': 'H1_REFUTED_SIGN' if (ci and ci[1] < 0) else 'NOT_REFUTED',
          'verdict_scope': 'по ЗНАКУ парных разностей; величину эффекта ось среднего не даёт (C4)',
          'delta_mean': round(mu, 6), 'sd': round(sd, 6), 'se': round(se, 6), 't': round(t, 4),
          'p': round(p_t, 6) if p_t is not None else None,
          'ci95': [round(ci[0], 4), round(ci[1], 4)] if ci else None,
          'signs': signs,
          'source_path': _pf.format('R', '1.0') + ' − ' + _pf.format('BOTH', '0.0'),
          'not_a_mechanism_proof': 'H1_REFUTED_SIGN — опровержение знака, НЕ доказательство механизма'}
    # F8/F9/F16/F17 (ТЗ r24 §1): факты стора и прибора, каждый — исполняемое сравнение
    def _pairstat(target, base_v):
        ds = [y - x for x, y in zip(base_v, target)]
        n2 = len(ds)
        mu2 = sum(ds) / n2
        sd2 = math.sqrt(sum((x - mu2) ** 2 for x in ds) / (n2 - 1))
        return mu2, sd2, sd2 / math.sqrt(n2)

    f8 = _pairstat(rB, base)
    f9 = _pairstat(rR, rB)
    b_eq = [round(min(CLAMP_HI, max(CLAMP_LO, SLOPE * m)), 6) for m in (0.23506, 0.23951)]
    e0 = [float(r['retention']) for r in R.get('E', {}).get('0.0', {}).get('per_query', [])]
    facts_extra = {
        'F8_delta_BOTH_s1': {'mean': round(f8[0], 6), 'sd': round(f8[1], 6),
                             'se': round(f8[2], 6), 't': round(f8[0] / f8[2], 3),
                             'expected': {'mean': -0.416868, 'sd': 0.456309, 'se': 0.093144,
                                          't': -4.476}},
        'F9_ci_R_minus_B_s1': {'mean': round(f9[0], 6), 'sd': round(f9[1], 6),
                              'ci95': [round(f9[0] - 2.0687 * f9[2], 4),
                                       round(f9[0] + 2.0687 * f9[2], 4)],
                              'expected': {'mean': 0.146287, 'sd': 0.332728,
                                           'ci95': [0.0058, 0.2868]}},
        'F16_b_eq_at_these_mde': {'got': b_eq, 'expected': [CLAMP_HI, CLAMP_HI],
                                  'ok': b_eq == [CLAMP_HI, CLAMP_HI]},
        'F17_arm_E_s0_is_bitwise_BOTH_s0': {
            'got': sum(1 for x, y in zip(e0, base) if x == y), 'expected': len(base),
            'ok': e0 == base},
    }
    for tag, chk in (('F8_delta_BOTH_s1', ('mean', 'sd', 'se', 't')),
                     ('F9_ci_R_minus_B_s1', ('mean', 'sd'))):
        for kk in chk:
            if abs(facts_extra[tag][kk] - facts_extra[tag]['expected'][kk]) > 5e-6:
                bad.append(f'{tag}_mismatch/{kk}: {facts_extra[tag][kk]} '
                           f'≠ {facts_extra[tag]["expected"][kk]}')
    for kk, jj in (('ci95', 0), ('ci95', 1)):
        if abs(facts_extra['F9_ci_R_minus_B_s1'][kk][jj]
               - facts_extra['F9_ci_R_minus_B_s1']['expected'][kk][jj]) > 5e-5:
            bad.append(f'F9_ci_mismatch/{jj}')
    for tag in ('F16_b_eq_at_these_mde', 'F17_arm_E_s0_is_bitwise_BOTH_s0'):
        if not facts_extra[tag]['ok']:
            bad.append(f'{tag}_mismatch/{facts_extra[tag]["got"]} '
                       f'≠ {facts_extra[tag]["expected"]}')
    print('--- C3 H1:', h1['verdict'], 'CI95', h1['ci95'], 'signs', signs)
    print('--- C4 mean_axis:', json.dumps({k: {kk: mean_axis[k][kk] for kk in
                                               ('mde', 'n_required', 'ratio')}
                                           for k in ('ret_R', 'ret_B')}, ensure_ascii=False))
    return {'v1': v1, 'v1_status': v1['status'], 'h1': h1, 'mean_axis': mean_axis,
            'facts_extra_r24': facts_extra}


# ------------------------------------------------- gate_spec r24 + diff (G24-8)
def _gate_spec_r24(bad):
    """`gate_spec` r24: копия спеки r23, изменены РОВНО две записи — G13 (допуск 1·mde) и G17
    (любой объявленный измеритель против бюджета 8.0). Хэш — ТОЙ ЖЕ функцией канонизации, что в r23
    (`sort_keys=True, ensure_ascii=False`, список `[gate_id, predicate_source, threshold_value]` +
    запись `__absent__`); аннотации `rule_r24` в хэш не входят и потому печатаются отдельно.
    """
    spec, sha, absent = _gate_spec()
    ref = ROOT / 'results' / 'E16s' / 'machine_totality_r23.json'
    prev = {}
    r23_sha = 'absent'
    if ref.exists():
        _prev = json.loads(ref.read_text(encoding='utf-8'))
        prev = _prev.get('gate_spec', {})
        r23_sha = _prev.get('gate_spec_sha256', 'absent')
    else:
        bad.append('gate_spec_r23_artifact_absent/results/E16s/machine_totality_r23.json')
    if r23_sha != '4597035a6b2f66a0814f388b96c1b829504942509c46e99d3d74443c2fc9b58e':
        bad.append(f'gate_spec_r23_sha_mismatch/{r23_sha}')
    rules = {
        'G13': {'was': 'допуск 1e-6 (монотонность по дозам)',
                'now': 'допуск = 1·mde шага (разрешенческий); 0.5·mde нарушение НЕ закрывает',
                'source': 'results/E16s/g13_resolution_r24.json → allowances / adopted / verdict_r24'},
        'G17': {'was': 'вердикт читает только statm_peak_gb против капа 8.0',
                'now': 'вердикт читает ЛЮБОЙ объявленный измеритель (statm, ru_maxrss) против ОДНОГО '
                       'объявленного бюджета стадии 8.0 ГБ; новых капов не вводится',
                'source': 'results/E16s/machine_totality_r24.json → peaks_rss.B.verdicts'},
    }
    spec_pub = json.loads(json.dumps(spec))
    for k, v in rules.items():
        if k in spec_pub:
            spec_pub[k]['rule_r24'] = v
        else:
            bad.append(f'gate_spec_key_absent/{k}')

    def _payload(e):
        return (e.get('predicate_source'), json.dumps(e.get('threshold_value'), sort_keys=True))

    diff = []
    for k in sorted(set(spec) | set(prev)):
        if k not in prev or k not in spec:
            diff.append(k)
        elif _payload(spec[k]) != _payload(prev[k]):
            diff.append(k)
    if sorted(diff) != ['G13', 'G17']:
        bad.append(f'G24-8/gate_spec_diff={sorted(diff)}≠["G13","G17"]')
    canon = json.dumps([[g, spec[g]['predicate_source'], spec[g]['threshold_value']]
                        for g in sorted(spec)] + [['__absent__', sorted(absent)]],
                       sort_keys=True, ensure_ascii=False)
    if hashlib.sha256(canon.encode('utf-8')).hexdigest() != sha:
        bad.append('gate_spec_sha_not_reproducible')
    both = {'G13': {'r23': 'FAIL (допуск 1e-6)', 'r24': 'PASS (допуск 1·mde)'},
            'G17': {'r23': 'PASS (читается statm 7.67 ≤ 8.0)',
                    'r24': 'FAIL_UNDER_DECLARED_BUDGET (ru_maxrss 8.59 > 8.0)'}}
    return {'gate_spec': spec_pub, 'gate_spec_sha256': sha, 'gate_spec_absent': absent,
            'gate_spec_r23_sha256': r23_sha, 'gate_spec_diff': sorted(diff),
            'gate_spec_rule_changes': rules, 'supersedes': 'r23', 'both_verdicts': both,
            'gate_spec_sha256_rule': 'sha256 канонического JSON (sort_keys=True, '
                                     'ensure_ascii=False) списка [gate_id, predicate_source, '
                                     'threshold_value] + ["__absent__", absent] — функция r23 без '
                                     'изменений; поля rule_r24 в хэш не входят'}



def main() -> int:
    T0, started_at = time.time(), _now_iso()
    # окно §7.0: хвост списка обещаний (обещания перечисляют те же числа и прикрывали подмену)
    txt_tz = TZ_PATH.read_text(encoding='utf-8') if TZ_PATH.exists() else ''
    # окно для поиска опубликованного числа: таблица достижимости §7.0, а не весь файл — иначе число,
    # оставшееся в чужом абзаце, прикрывает подмену в самой таблице (ревью r19 §2, инъекция 0.7000)
    s70_txt = s70_all = ''
    if txt_tz:
        i0, i1 = txt_tz.find('### 7.0'), txt_tz.find('### 7.1')
        s70_all = txt_tz[i0:i1] if 0 <= i0 < i1 else txt_tz
        s70_txt = s70_all
        # уже: сам список обещаний гейта перечисляет те же числа и прикрывал подмену в таблице
        # (проверено инъекцией X6: 0.8642 в таблице → 0.7000, гейт молчал)
        k = s70_txt.find('Любое иное — дефект гейта')
        if k > 0:
            s70_txt = s70_txt[k:]
    # капы, которым сверка чисел ОБЯЗАНА быть: односторонние DECISION и безфлаговые CAP_CONDITION.
    # Удаление строки из QUOTED иначе снимает единственную проверку капа (ревью r19 §2 п.3).
    # V1 и ret не входят: их опубликованное следствие — порог правила, и оно проверяется прямо
    # (`threshold_below_1p5mde`), а не через выводимое число.
    res = {'machine': 'e16s', 'machine_subrevision': SUBREV,
           'script_sha': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'seed': SEED, 'n': 200_000, 'z': Z95,
           'h_over_mde': {'n24': round(H_OVER_MDE_24, 4), 'n8': round(H_OVER_MDE_8, 4)},
           'thresholds_ceil': {k: round(v, 6) for k, v in th(CEIL_RUN).items()},
           'thresholds_zero': {k: round(v, 6) for k, v in th(ZERO).items()}}
    bad = []
    # (1) капы: CEIL обязан совпадать с опубликованными в §7.0 (иначе кап уезжает молча — r13 §2б)
    for k, v in sorted(PUBLISHED_CAPS.items()):
        if k not in CEIL:
            bad.append(f'ceil_missing_key/{k}')      # abs(nan − v) > 1e-12 = False (ревью r21 МИНОР-9)
        elif abs(CEIL_RUN[k] - v) > 1e-12:
            bad.append(f'ceil_drift/{k}={CEIL.get(k)}≠{v}')
    for k in sorted(set(CEIL) - set(PUBLISHED_CAPS)):
        bad.append(f'ceil_extra_key/{k}')      # сверка была односторонней (ревью r19 §2 п.6)
    for tag, mde in (('at_ceiling', CEIL_RUN), ('at_resolution_zero', ZERO)):
        t = th(mde)
        res[tag] = {'mde': mde, 'machines': sweep(t, variant='r6'),
                    'reachability': reachability(t)}
        for name, m in res[tag]['machines'].items():
            if m['multi'] or m['hole']:
                bad.append(f'{tag}/{name}')
        # (2) объявленный набор исходов обязан быть достигнут ЦЕЛИКОМ при потолках (r13 §2а):
        # мёртвая ветка hole'ом не является — её съедает fallback, и перебор её не видит
        if tag == 'at_ceiling':
            for name, dec in DECLARED.items():
                got = res[tag]['machines'][name]['verdicts']
                fired = {k for k, txt in LABELS_BY_MACHINE[name].items() if txt in got}
                if fired != dec:
                    bad.append(f'{tag}/{name}_declared_set_not_reached'
                               f'(нет {sorted(dec - fired)}, лишние {sorted(fired - dec)})')
            # Ключи берутся напрямую: если флаг переименован или удалён, гейт обязан УПАСТЬ, а не
            # молча пропустить проверку (`get(flag, True)` — так в r8 два мёртвых ключа исчезли без следа).
            for flag in ('V3_reachable_vs_field', 'V2_refute_reachable_vs_field',
                         'V5_growth_reachable_vs_field', 'V4_п1_positive'):
                if not res[tag]['reachability'][flag]:
                    bad.append(f'{tag}/{flag}_false_at_own_caps')
        if 'НЕ КЛАССИФИЦИРУЕТСЯ' in res[tag]['machines']['v2']['counts']:
            bad.append(f'{tag}/v2_reduction_row8')      # объявлена недостижимой — обязана молчать
        print(f'--- {tag}')
        for name, m in res[tag]['machines'].items():
            print(f"  {name:6s} multi={m['multi']:6d} hole={m['hole']:6d} {m['counts']}")
        print('  reach:', json.dumps(res[tag]['reachability'], ensure_ascii=False))
    # (3) капы: два класса, оба проверяются исполняемо (ревью r13 §2б, r15 §2 Б1/Б5).
    # DECISION-кап при изменении вдвое (в ЛЮБУЮ сторону) обязан сдвинуть дискретную наблюдаемую:
    # счётчики вердиктов машины или булев флаг достижимости. Float-поля сюда не входят — по ним
    # сравнение вакуумно (они меняются от любого капа).
    t = th(CEIL_RUN)
    A_sens = draw_arrays(np.random.default_rng(SEED), N_SENS)
    base_obs = _observables(A_sens, t)
    sens, multip = {}, {}
    for k in sorted(PUBLISHED_CAPS):
        changed = []
        for mult in (0.5, 2.0):
            mde2 = dict(CEIL_RUN)
            mde2[k] = CEIL_RUN[k] * mult
            changed.append(_observables(A_sens, th(mde2)) != base_obs)
        sens[k], multip[k] = any(changed), changed
        # Действующее правило (TZ §7.0 п.5): кап либо двигает дискретные наблюдаемые ХОТЯ БЫ в одну
        # сторону, либо удерживает СВОЁ условие (CAP_CONDITION), которое обязано нарушиться в полосе
        # ×0.5…×4 — иначе это константа, а не гейт (ревью r17 §2 п.3).
        if k in CAP_CONDITION:
            band = [mult for mult in (0.5, 2.0, 4.0)
                    if not _cap_condition_ok(k, th({**CEIL_RUN, k: CEIL_RUN[k] * mult}))]
            res.setdefault('_cond_band', {})[k] = band
            if sens[k]:
                bad.append(f'cap_declared_condition_but_decides/{k}')
            if not band:
                bad.append(f'cap_condition_never_violated/{k}')     # условие — константа
            # r17 §2 п.3: флаг класса обязан быть ФУНКЦИЕЙ капа, а не литералом `True`. Проверка —
            # исполняемая: тот же флаг, пересчитанный на капе ×0.5/×2/×4, обязан где-то перевернуться.
            # условие обязано ВЫПОЛНЯТЬСЯ на самом опубликованном капе (×1): в r10 оно считалось
            # только на ×0.5/×2/×4, и у безфлагового `ret_RmB` опубликованное `h_RmB ≤ b_eq` не
            # проверялось нигде (ревью r19 §2 п.2)
            if not _cap_condition_ok(k, t):
                bad.append(f'cap_condition_false_at_cap/{k}')
            fl = COND_FLAG.get(k)
            if fl is not None:
                base_fl = reachability(t)[fl]
                flips = [mult for mult in (0.5, 2.0, 4.0)
                         if reachability(th({**CEIL_RUN, k: CEIL_RUN[k] * mult}))[fl] != base_fl]
                res.setdefault('_flag_flip', {})[k] = flips
                if not flips:
                    bad.append(f'cap_condition_flag_constant/{k}')
            continue
        if not sens[k]:
            bad.append(f'cap_silent/{k}')
    # §7.0: «каждое число таково, чтобы порог правила был не уже 1.5·mde». Для зажатых осей это
    # проверяемое неравенство: b_eq ≥ 1.5·mde_V1 и b_ret ≥ 1.5·mde_ret. В r10 его не было, поэтому
    # mde_ret = 0.119 при b_ret = 0.09 проходил молча (ревью r19 §2 п.1).
    # МАЖОР-1 (ревью r21): список осей был литералом — удаление `ret` из него возвращало тихую ось
    # r19. Список сверяется с ТЕКСТОМ th(): каждая ось, зажатая сверху через CLAMP_HI, обязана в нём
    # быть, и наоборот.
    _src = Path(__file__).read_text(encoding='utf-8')
    _m = re.search(r"\ndef th\(mde\):.*?(?=\ndef )", _src, re.S)
    assert _m is not None, 'в скрипте нет def th(mde)'
    # Комментарии снимаются: в r13 формула, «объявленная» в КОММЕНТАРИИ
    # (`'b_ret': SLOPE * mde['ret'],  # min(CLAMP_HI, max(CLAMP_LO, …))`), засчитывалась как clamp и
    # ось проходила разжатой (ревью r23 МАЖОР-1б). Окно — тело th(): хелпер `_band(m)` для обеих осей
    # давал ложный стоп на семантически тождественной правке (там же, п.а) — теперь сверяется ФОРМА
    # каждой оси, а не наличие хелпера.
    _active = '\n'.join(ln.split('#')[0] for ln in _m.group(0).split('\n'))
    in_th = re.findall(r"min\(CLAMP_HI, max\(CLAMP_LO, SLOPE \* mde\['([^']+)'\]\)\)", _active)
    if set(in_th) != set(CLAMPED_UP):
        bad.append(f'clamp_axes_undeclared: в th() {sorted(set(in_th))}, объявлено {sorted(CLAMPED_UP)}')
    floor = {}
    for name in CLAMPED_UP:
        thr_key = {'V1': 'b_eq', 'ret': 'b_ret'}[name]
        want = SLOPE * CEIL_RUN[name]
        low_knee = CLAMP_LO / SLOPE
        floor[name] = {'threshold': round(t[thr_key], 9), 'needs_ge': round(want, 9),
                       'ok': bool(t[thr_key] >= want),
                       'canonical': round(min(CLAMP_HI, max(CLAMP_LO, want)), 9),
                       'published_ge_lower_knee': bool(CEIL_RUN[name] >= low_knee)}
        if not floor[name]['ok']:
            bad.append(f'threshold_below_1p5mde/{name}: {t[thr_key]:.4f} < SLOPE·{CEIL_RUN[name]:.4f}')
        # r23 МАЖОР-2: сверка одного числа при `mde = cap` пуста по построению (оба колена там
        # неактивны), поэтому th() сверяется с опубликованной формулой в ТОЧКАХ окна — включая
        # внутренние, которые измерит P1b. Литеральные полы d_gain/b_u/dphi тоже гейтятся: их
        # снижение в r13 меняло только `thresholds_zero` (МИНОР-5).
        # r15 (атака r25-1): 8 фиксированных точек обходились кусочной формулой, расходящейся ТОЛЬКО
        # между ними (`0.076 при 0.030 < mde < 0.036` → PASS). Теперь сетка плотная и монотонная по
        # всему окну [0, 2·CLAMP_HI/SLOPE], середина каждого интервала включена.
        _hi = 2 * CLAMP_HI / SLOPE
        _grid = sorted(set([round(_hi * i / 64, 6) for i in range(65)]
                           + [round(_hi * (i + 0.5) / 64, 6) for i in range(64)]
                           + [round(low_knee, 6), CEIL_RUN[name],
                              round(2 * CLAMP_HI / SLOPE, 6)]))
        floor[name]['checked_at'] = _grid
        for _mde in _grid:
            _got = th({**CEIL_RUN, name: _mde})[thr_key]
            _want = min(CLAMP_HI, max(CLAMP_LO, SLOPE * _mde))
            if abs(_got - _want) > 1e-12:
                bad.append(f'clamp_impl_mismatch/{name}@mde={_mde:g}: th()={_got:.6f} '
                           f'≠ формула {_want:.6f}')
                break
        if abs(th(ZERO)[thr_key] - CLAMP_LO) > 1e-12:
            bad.append(f'clamp_impl_mismatch_zero/{name}: th(0)={th(ZERO)[thr_key]:.6f} ≠ {CLAMP_LO}')
        # МАЖОР-3: симметричный кламп — кап НИЖЕ нижнего колена ослабляет порог (0.02 при 1.5·mde =
        # 0.0195), т.е. публикует разрешение, которого машина не держит, и делает ветку легче.
        # r16 (ревью r26 МАЖОР-1): проверка стояла ВНУТРИ цикла PUBLISHED_FLOORS и брала `name`/`low_knee`
        # от ПРЕДЫДУЩЕГО цикла ⇒ всегда `ret`: для V1 обещанная ветка была мёртвой, а для ret код
        # печатался трижды. Теперь проверка — в цикле по CLAMPED_UP, по одной строке на ось.
        if not floor[name]['published_ge_lower_knee']:
            bad.append(f'cap_below_lower_knee/{name}: {CEIL_RUN[name]:.4f} < {low_knee:.4f}')
    # Полы d_gain/b_u/dphi — такие же числа прибора, как кламп: их снижение меняло только
    # `thresholds_zero`, поэтому сверяются и с th(0), и с текстом §7.0 (ревью r23 МИНОР-5).
    for _fname, _fval in sorted(PUBLISHED_FLOORS.items()):
        if abs(th(ZERO)[_fname] - _fval) > 1e-12:
            bad.append(f'floor_impl_mismatch/{_fname}: th(0)={th(ZERO)[_fname]:.6f} ≠ {_fval}')
        if abs((GAIN_FLOOR, BU_FLOOR, DPHI_FLOOR)[
                ('d_gain', 'b_u', 'dphi').index(_fname)] - _fval) > 1e-12:
            bad.append(f'floor_constant_drift/{_fname}')
    res['threshold_vs_1p5mde'] = floor
    # полоса невидимости для капов на колене клампа: b_eq/b_ret = min(0.09, 1.5·mde)
    knee_hi, knee_lo = CLAMP_HI / SLOPE, CLAMP_LO / SLOPE
    onesided = {}
    for k in CLAMPED_UP:
        inert_up = multip[k] == [True, False]      # не двигает при ×2 (зажат сверху)
        inert_dn = multip[k] == [False, True]      # не двигает при ×0.5 (зажат снизу)
        if inert_up or inert_dn:
            onesided[k] = {'knee_hi': round(knee_hi, 4), 'knee_lo': round(knee_lo, 4),
                           'inert_up': inert_up, 'inert_down': inert_dn,
                           'invisible_band_up': [round(CEIL_RUN[k], 4), round(2 * CEIL_RUN[k], 4)] if inert_up else None,
                           'invisible_band_down': [0.0, round(knee_lo, 4)] if inert_dn else None}
    res['cap_sensitivity'] = {'n': N_SENS, 'decides': sens, 'changed_by_mult': multip,
                              'cap_condition': {k: CAP_CONDITION[k] for k in sorted(CAP_CONDITION)},
                              'one_sided': onesided,
                              'condition_violated_by_mult': res.pop('_cond_band', {}),
                              'flag_flips_by_mult': res.pop('_flag_flip', {}),
                              'ret_RmB_flag': 'флага нет: условие h_RmB ≤ b_eq проверяется напрямую'}
    print('--- чувствительность капов (×0.5, ×2):', json.dumps(sens, ensure_ascii=False))
    print('--- односторонние (кламп 0.09):', json.dumps(onesided, ensure_ascii=False))
    # полоса невидимости обязана быть объявлена там, где она есть: множество односторонних капов
    # строится по факту, и проверка «объявлено ⇔ инертно вверх» не даёт печати тихо исчезнуть
    # при смене клампа (ревью r20 §3: печать knee/полосы не гейтилась ничем).
    inert_any = {k for k in PUBLISHED_CAPS if multip[k] in ([True, False], [False, True])}
    if set(onesided) != inert_any:
        bad.append(f'one_sided_set_mismatch: печать {sorted(onesided)} ≠ факт {sorted(inert_any)}')
    # кламп объявлен в ТЗ формулой b_eq := min(HI, max(LO, SLOPE·mde)) — числа обязаны совпасть с кодом
    if TZ_PATH.exists():
        # ВСЕ вхождения формулы в §7.0 обязаны совпасть с константами кода (в §7.0 их два), и ни
        # одно — не быть старым литералом; раньше re.search читал ПЕРВОЕ вхождение во всём файле
        # (§0, стр. 103), и правка §7.0 не замечалась (ревью r21 МИНОР-5)
        # r23 МАЖОР-3: regex был привязан к имени `b_eq` и к `:=`, поэтому `δ_ret := min(…)` (§6 G12)
        # и любая переименованная форма кап-формулы не проверялись. Теперь форма ловится по самой
        # формуле, имя/оператор свободны.
        _hits = re.findall(r'min\(([0-9.]+), max\(([0-9.]+), ([0-9.]+)·mde[_A-Za-z0-9]*\)\)', s70_all)
        for _hi, _lo, _sl in sorted(set(_hits)):
            if (abs(float(_hi) - CLAMP_HI) > 1e-12 or abs(float(_lo) - CLAMP_LO) > 1e-12
                    or abs(float(_sl) - SLOPE) > 1e-12):
                bad.append(f'tz_clamp_mismatch: ТЗ ({_hi},{_lo},{_sl}) ≠ код '
                           f'({CLAMP_HI},{CLAMP_LO},{SLOPE})')
        if not _hits:
            bad.append('tz_clamp_formula_not_found')
        # r24: версия/имя артефакта сверяются с УПРАВЛЯЮЩИМ ТЗ подревизии (docs/TZ_E16S_R24.md),
        # когда оно есть. База docs/dynamic/TZ_E16s.md заморожена на r23 и по дисциплине r24 НЕ
        # правится, поэтому «r24 объявлено в базовом ТЗ» невыполнимо без правки ТЗ; капы §6/§7.0,
        # QUOTED-числа и P0-строки по-прежнему читаются из базового ТЗ.
        _gov = TZ_SUBREV_PATH if TZ_SUBREV_PATH.exists() else TZ_PATH
        _tz_txt = _gov.read_text(encoding='utf-8')
        _gov_window = _tz_txt if _gov == TZ_SUBREV_PATH else s70_all
        if ARTIFACT_NAME not in _gov_window:
            bad.append(f'tz_artifact_name_absent/{ARTIFACT_NAME}')   # r20: §7.0 ссылалась на r8
        # версия машины в артефакте не декоративна: ТЗ обязано объявлять ту же подревизию (МИНОР-9)
        # r24 МАЖОР-1 / r23 МИНОР-6: поиск подстроки проверял ОДНО место, поэтому §9 продолжала
        # публиковать `machine_subrevision = r3`, а `SUBREV='r14'` + имя r14 в скобке чек-листа
        # проходили. Теперь сверяются ВСЕ объявления версии и ВСЕ имена артефакта в тексте ТЗ.
        # Объявления версии внутри исторических строк (чейнджлог/трассировка) — цитаты, а не claim:
        # они исключаются тем же правилом, что бродячие капы и устаревшие имена.
        _quoted = _quote_lines(_tz_txt)
        _decl = set()
        for _i, _ln in enumerate(_tz_txt.split('\n')):
            if _i in _quoted:
                continue
            _decl |= set(re.findall(r'machine_subrevision`?\s*[=:]\s*`?(r\d+)', _ln))
        if not _decl:
            bad.append(f'tz_machine_subrevision_absent/{SUBREV}')
        elif _decl != {SUBREV}:
            bad.append(f'tz_machine_subrevision_conflict: ТЗ объявляет {sorted(_decl)} ≠ {SUBREV}')
        # Живое упоминание чужого имени артефакта = устаревшая версия; историческое (строка
        # чейнджлога, ключом которой круг ревью, или метка+признак историчности) — законно.
        # Живое упоминание чужого имени артефакта = устаревшая версия. Для управляющего ТЗ
        # подревизии имена ПРЕДЫДУЩИХ ревизий — законны (G24-7: прежние вердикты остаются в доках),
        # но цепочка обязана быть физически объявлена: имя предшественника обязано присутствовать.
        _stale, _prevref = set(), set()
        for _i, _ln in enumerate(_tz_txt.split('\n')):
            if _i in _quoted:
                continue
            for _n in re.findall(r'machine_totality_r\d+\.json', _ln):
                if _n == ARTIFACT_NAME:
                    continue
                _rev = int(re.search(r'machine_totality_r(\d+)\.json', _n).group(1))
                if _gov == TZ_SUBREV_PATH and _rev < int(SUBREV[1:]):
                    _prevref.add(_n)
                    continue
                _stale.add(_n)
        if _stale:
            bad.append(f'tz_stale_artifact_name/{sorted(_stale)}')
        if _gov == TZ_SUBREV_PATH:
            _pred = f'machine_totality_r{int(SUBREV[1:]) - 1}.json'
            if _pred not in _prevref:
                bad.append(f'tz_predecessor_ref_absent/{_pred}')
        # колено клампа — опубликованное число (0.0133 при CLAMP_LO=0.02, SLOPE=1.5): подъём
        # CLAMP_LO поднимал нижнее колено и полосу `[0, knee_lo]` молча (r23 МАЖОР-3)
        if f'{CLAMP_LO / SLOPE:.4f}' not in s70_all:
            bad.append(f'tz_knee_absent/{CLAMP_LO / SLOPE:.4f}')
        for _fname, _fval in sorted(PUBLISHED_FLOORS.items()):
            if f'max({_fval:.2f},' not in s70_all:
                bad.append(f'tz_floor_absent/{_fname}={_fval:.2f}')
    # (4) срез опубликованных капов по ТЗ: §6 G12 и §7.0 обязаны совпасть с PUBLISHED_CAPS
    tz = _tz_caps()
    res['tz_caps'] = ({src: {k: sorted(v) for k, v in d.items()}
                       for src, d in tz.items() if src in ('g12', 's70')}
                      if tz is not None else 'absent (ТЗ не найден: скрипт запущен из копии)')
    if tz is not None:
        alias = {'phi': 'φ'}          # в ТЗ кап живёт как `mde_φ > 0.06`
        for k, want in PUBLISHED_CAPS.items():
            for src in ('g12', 's70'):
                vals = tz[src].get(alias.get(k, k), set())
                if not vals:
                    bad.append(f'tz_cap_absent/{k}@{src}')
                elif len(vals) > 1:
                    bad.append(f'tz_cap_conflict/{k}@{src}={sorted(vals)}')
                elif abs(next(iter(vals)) - want) > 1e-12:
                    bad.append(f'tz_cap_mismatch/{k}@{src}: ТЗ {next(iter(vals))} ≠ гейт {want}')
        print('--- капы из ТЗ §6/§7.0:',
              json.dumps({k: sorted(v) for k, v in tz['s70'].items()}, ensure_ascii=False))
        for name, occ in tz['strays'].items():
            key = next((k for k in PUBLISHED_CAPS if k == name), None) or \
                  next((k for k in PUBLISHED_CAPS if {'phi': 'φ'}.get(k) == name), None)
            for o in occ:
                if o['historical']:
                    continue
                if key is None:
                    bad.append(f'tz_cap_unknown_axis/{name}={o["val"]}')
                elif abs(o['val'] - PUBLISHED_CAPS[key]) > 1e-12:
                    bad.append(f'tz_cap_stray/{key}={o["val"]} вне окон §6/§7.0 без пометки')
        res['tz_cap_strays'] = tz['strays']
        print('--- бродячие упоминания капов:',
              json.dumps(tz['strays'], ensure_ascii=False))
    # (5) опубликованные числа, выводимые из капов, обязаны совпасть с прогоном (ревью r17 §2 п.1)
    # r23 МАЖОР-4: список был замкнут на `PUBLISHED_CAPS`, а `growth`/`branch` — псевдоключи, поэтому
    # снос их строки проходил молча. Опубликованное число нельзя снять, не покраснев: обязательны все
    # ключи QUOTED (переставление/удаление числа = отдельная правка с новым текстом ТЗ).
    need_quoted = set(QUOTED_REQUIRED) | ({k for k in PUBLISHED_CAPS
                    if multip.get(k) == [True, False]
                    or (k in CAP_CONDITION and COND_FLAG.get(k) is None)} - {'V1', 'ret'})
    for k in sorted(need_quoted - set(QUOTED)):
        bad.append(f'quoted_row_missing/{k}')
    for k in sorted(set(QUOTED) - set(QUOTED_REQUIRED)):
        bad.append(f'quoted_extra_key/{k}')          # новое число обязано быть объявлено и в манифесте
    quoted_ok = {}
    for k, (pub, path, nd) in QUOTED.items():
        node = res
        try:
            for part in path:
                node = node[part]
        except (KeyError, TypeError):
            bad.append(f'quoted_missing/{k}')
            continue
        # ТЗ округляет одни числа и усекает другие (0.8642 — усечение 0.864267, 0.027 — округление
        # 0.026822), поэтому принимаются оба написания одной и той же величины; расхождение на
        # порядок (0.8193 против 0.8642) ловится в любом случае.
        # Единое правило: опубликованное число = УСЕЧЕНИЕ (floor) вычисленного. Округление вверх
        # расслабляет «≤»-требования ровно так, как в r8/r14 с 0.0972 и 0.8643; допуск «floor или
        # round» прощал именно это (ревью r20 §3, инъекция QUOTED['V1']='0.8643').
        val = float(node)   # без предварительного round: floor(round(x,6)) даёт +1 в 4-м знаке
        got = math.floor(val * 10 ** nd + 1e-9) / 10 ** nd
        quoted_ok[k] = {'published': pub, 'computed_floor': f'{got:.{nd}f}'}
        # поиск числа как ТОКЕНА: подстрока «0.8642» находится внутри «0.86428» из пояснения, и
        # подмена в самой таблице прикрывалась объяснением того же числа (проверено инъекцией X6)
        table_rows = '\n'.join(ln for ln in s70_txt.split('\n') if ln.startswith('|'))
        if table_rows and not re.search(rf'(?<![\d.]){re.escape(pub)}(?![\d])', table_rows):
            bad.append(f'quoted_absent_in_tz/{k}={pub}')
        if pub != f'{got:.{nd}f}':
            bad.append(f'quoted_mismatch/{k}: ТЗ {pub} ≠ прогон {got:.{nd}f}')
    res['quoted_numbers'] = quoted_ok
    res['quoted_required'] = sorted(need_quoted)
    print('--- опубликованные числа vs прогон:', json.dumps(quoted_ok, ensure_ascii=False))
    # r5-текст машин: воспроизводим находки ревью r9 §4 — multi>0 ТОЛЬКО у v1 (457 входов),
    # у остальных машин 0: в r5 двойное срабатывание жило в правиле 1 V1, а не везде
    res['at_ceiling_r5_text'] = {k: summarize(c, lab)
                                 for k, (c, lab) in codes_all(draw_arrays(np.random.default_rng(SEED),
                                                                          200_000), t, 'r5')[0].items()}
    print('--- r5-текст (воспроизведение находок ревью):',
          {k: v['multi'] for k, v in res['at_ceiling_r5_text'].items()})
    res['regressions'] = regressions(t)
    print('regressions:', json.dumps(res['regressions'], ensure_ascii=False))
    # Регрессии обязаны воспроизводить находки ревью — иначе они декорация (класс дефекта r8:
    # проверка считается, но в `bad` не входит).
    EXPECT = {'r7b_B1': {'r4_rule_fires_refute': True, 'new_fires_refute': False},
              'r9_V1_overlap': {'r5_is_multi': True, 'r6_is_multi': False},
              'r6_V1_rule4_subset': {'old_is_multi': True},
              'r7b_B2': {'old_rule_fires': True, 'new_rule_fires': False}}
    for reg, want in EXPECT.items():
        for key, val in want.items():
            if res['regressions'][reg][key] is not val:
                bad.append(f'regression_mismatch/{reg}.{key}={res["regressions"][reg][key]}≠{val}')
    if not res['at_ceiling_r5_text']['v1']['multi'] or any(
            res['at_ceiling_r5_text'][k]['multi'] for k in ('v2', 'v3', 'v4', 'v5', 'v6')):
        bad.append('r5_text_does_not_reproduce')
    # r24 §2: при PASS от проверок клампа/капов не оставалось следа в артефакте (они жили только в
    # `bad`), т.е. артефакт не доказывал, что проверка состоялась. Теперь исполненные проверки
    # публикуются вместе с их параметрами.
    res['checks_run'] = {
        'caps_two_way': sorted(CEIL_RUN),
        'caps_missing': sorted(set(PUBLISHED_CAPS) - set(CEIL)),
        'caps_extra': sorted(set(CEIL) - set(PUBLISHED_CAPS)),
        'clamp_axes_declared': sorted(CLAMPED_UP),
        'clamp_points': {k: v['checked_at'] for k, v in res.get('threshold_vs_1p5mde', {}).items()},
        'floors': dict(sorted(PUBLISHED_FLOORS.items())),
        'floors_live_constants': {'d_gain': GAIN_FLOOR, 'b_u': BU_FLOOR, 'dphi': DPHI_FLOOR},
        'knee_lo_with_CLAMP_LO': round(CLAMP_LO / SLOPE, 9),
        'quoted_required': sorted(need_quoted),
        'tz_sources': sorted(tz) if tz is not None else []}

    # (r18, ревью r28 D3/D4/D8) P0-факты р17 обязаны быть исполняемо: строки ТЗ + артефакты на диске.
    # До r18 машина не читала НИЧЕГО из приборных фактов P0: ТЗ с «все 24 слоя» в G18 проходил
    # GATE: PASS, а числа h-конвенции не имели провенанса.
    P0 = {
        # полный sha256 (в ТЗ — 8-гексные префиксы; машина сверяет целиком)
        'experiments/_audit_checks/e16s_p0_student.py':
            'aa08d498f166af1d8a83578bb0e863edf1098d6fb55453428b96a8b73bfe489b',
        'experiments/_audit_checks/e16s_p0_teacher.py':
            'ba55f03767c98b1d428bf26fa95cefe95ac602b8d2bbd9645a9d33a0faea9e8c',
        'experiments/_audit_checks/e16s_p0_bridge.py':
            '35eec91675c8f97b4aabbdbc708b9bf1907e23ef1f9f13220ce23dfb04675ef7',
        'experiments/_audit_checks/e16s_p0_retention.py':
            'cd6033c2f4c7f376e2f2a548045571e83f6c5a08236794c366aa2f07c11a712e',
        'experiments/_audit_checks/e16s_p0_uniform.py':
            'fab204b7d50426205714c830f22ab4226d9b09f8794bf0b434c5284695793808',
        'results/E16s/p0_student_probe_r1.json':
            'db3162091e2255256d67ecb5b6d950d5f7a7a74e1870299bb927b1b9078b9848',
        'results/E16s/p0_teacher_probe_r1.json':
            'b52bdc1753a508fad55532946beb26c72ef060f72c9796c34b26b014712bf740',
        'results/E16s/p0_bridge_probe_r1.json':
            '106973f6782b3fcb7215052439db23c9216287140fc39a88041ed0516f446b7a',
        'results/E16s/p0_uniform_probe_r1.json':
            'a12a9d8d27b911599fdc551560785332a77b206ab93dc811e39226a51bd770ea',
        'results/E16s/p0_retention_teacher_r1.json':
            '8410094192ba5461f222e9a754e61cb3f69a338d2a8306d874d09f841d180e2d',
        'results/E16s/p0_retention_student_r1.json':
            '57c6f45c102e89fe4bcc907b32709a9005718c8737bda89c7e0c2052db97aaaf',
    }
    res['p0_objects'] = {}
    def _sha256_file(fp):
        h = hashlib.sha256()
        with open(fp, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    for _rel, _sha in P0.items():
        _fp = ROOT / _rel
        if not _fp.exists():
            bad.append(f'p0_absent/{_rel}')
            continue
        _got = _sha256_file(_fp)
        if _got != _sha:
            bad.append(f'p0_sha_mismatch/{_rel}: диск {_got[:12]} ≠ pinned {_sha[:12]}')
        res['p0_objects'][_rel] = _got
    if TZ_PATH.exists():
        _tz_lines = TZ_PATH.read_text(encoding='utf-8').split('\n')
        _tz_q = _quote_lines('\n'.join(_tz_lines))
        _live = [ln for i, ln in enumerate(_tz_lines) if i not in _tz_q]
        _live_txt = '\n'.join(_live)
        # D1: строка гейта G18 обязана требовать 6 full-attention слоёв (инжекция: вернуть «все 24
        # слоя» в строку G18 — машина красная); r19 INJ5: ЛЮБАЯ формулировка «24 слоя» в строке G18
        # запрещена (не только точная жирная строка r16)
        _g18 = [ln for ln in _live if 'G18_uniform_valid' in ln]
        if not _g18:
            bad.append('p0_tz_g18_line_absent')
        else:
            if '6 full-attention' not in _g18[0] or '3, 7, 11, 15, 19, 23' not in _g18[0]:
                bad.append('p0_tz_g18_not_6of24')
            if '24 слоя' in _g18[0]:
                bad.append('p0_tz_g18_still_24of24')
        # r19 INJ7: метка N5 в §5 обязана гласить «6 full-attention слоёв» (регрессия D5);
        # якорь — к самой метке (оговорка ниже тоже содержит «6 full-attention» и проверки не даёт)
        _n5 = [ln for ln in _live if ln.startswith('| **N5** |')]
        if not _n5:
            bad.append('p0_tz_n5_line_absent')
        elif 'внимания (6 full-attention слоёв)' not in _n5[0]:
            bad.append('p0_tz_n5_not_6of24')
        # D3: приборные формулировки r17 в живых строках
        if '/proc/self/statm' not in _live_txt:
            bad.append('p0_tz_g16b_method_absent')
        if 'по СРЕДНЕМУ' not in _live_txt:
            bad.append('p0_tz_g9_mean_absent')
        for _tok in ('28.28', '288.45', '9.27', '0.9987'):
            if _tok not in _live_txt:
                bad.append(f'p0_tz_h_fact_absent/{_tok}')
        # D4/D8: таблица P0-прибора с путями и sha-префиксами
        for _rel in ('results/E16s/p0_student_probe_r1.json', 'results/E16s/p0_teacher_probe_r1.json',
                     'results/E16s/p0_bridge_probe_r1.json', 'results/E16s/p0_uniform_probe_r1.json',
                     'results/E16s/p0_retention_teacher_r1.json', 'results/E16s/p0_retention_student_r1.json'):
            if _rel not in _live_txt:
                bad.append(f'p0_tz_table_absent/{_rel}')
        # r19 INJ6: префиксы sha сверяются для ВСЕХ P0-объектов (скрипты И артефакты)
        for _rel, _sha in P0.items():
            if _sha[:8] not in _live_txt:
                bad.append(f'p0_tz_sha_prefix_absent/{_rel}')
    # D3/D4: числа артефактов (провенанс §3.3 и якорей)
    def _p0j(rel):
        fp = ROOT / rel
        return json.loads(fp.read_text(encoding='utf-8')) if fp.exists() else None
    _st = _p0j('results/E16s/p0_student_probe_r1.json')
    if _st:
        _hc = _st.get('h_convention', {})
        for _key, _want, _tol in (
                ('max_abs_tensor_wide_hs_n_vs_norm_hs_n1', 28.27840805053711, 1e-6),
                ('fro_tensor_wide_hs_n', 288.45477294921875, 1e-6),
                ('rel_fro_J_one_norm_vs_two_norm', 9.272616650360494, 1e-2)):
            if _key not in _hc or abs(float(_hc[_key]) - _want) > _tol:
                bad.append(f'p0_h_fact_mismatch/{_key}={_hc.get(_key)}≠{_want}')
        if _hc.get('hs_n_equals_norm_of_x23_max_abs') != 0.0:
            bad.append('p0_h_fact_not_exact/hs_n')
        # r19 N2: направления строк — замер, а не заявление (row_cos в артефакте)
        _rc = _hc.get('row_cos_J_one_vs_two_min')
        if _rc is None or not (0.998 <= float(_rc) <= 0.9995) or \
                float(_hc.get('row_cos_J_one_vs_two_max', 0)) > 1.0001:
            bad.append(f'p0_row_cos_mismatch/{_hc.get("row_cos_J_one_vs_two_min")}/{_hc.get("row_cos_J_one_vs_two_max")}')
        if _st.get('gate', {}).get('status') != 'PASS':
            bad.append('p0_student_gate_not_pass')
    _br = _p0j('results/E16s/p0_bridge_probe_r1.json')
    if _br:
        _g9 = _br.get('G9_teacher', {})
        _g1 = _br.get('G1_pin_bridge', {})
        for _nm, _d, _want in (('G9', _g9.get('delta'), -7.47188925743103e-4),
                               ('G1', _g1.get('delta'), -5.359798669815063e-4)):
            if _d is None or abs(float(_d) - _want) > 5e-6 or abs(float(_d)) >= 1e-3:
                bad.append(f'p0_anchor_delta_mismatch/{_nm}={_d}')
        _pd = _br.get('bridge_point4', {}).get('per_doc', {}).get('s=0.0', [])
        if len(_pd) == 4:
            _bs = [float(r['bridge']) for r in _pd]
            if min(_bs) < 0.5419 or max(_bs) > 0.7309:   # разброс 0.5420–0.7308 (189×tol) — публикуется
                bad.append(f'p0_perdoc_spread_out_of_range/{min(_bs):.4f}..{max(_bs):.4f}')
        if _br.get('gate', {}).get('status') != 'PASS':
            bad.append('p0_bridge_gate_not_pass')
    _te = _p0j('results/E16s/p0_teacher_probe_r1.json')
    if _te:
        _g16b = _te.get('G16b_peak_loop', {})
        if _g16b.get('n_positions') != 226 or float(_g16b.get('delta_gb', 1e9)) > 1.1:
            bad.append(f'p0_g16b_mismatch/{_g16b.get("n_positions")}/{_g16b.get("delta_gb")}')
        if _te.get('gate', {}).get('status') != 'PASS':
            bad.append('p0_teacher_gate_not_pass')
    _un = _p0j('results/E16s/p0_uniform_probe_r1.json')
    if _un:
        _cov = _un.get('G18_uniform_patch', {}).get('coverage', {})
        if (_cov.get('patched_layers') != [3, 7, 11, 15, 19, 23] or _cov.get('patched') != 6
                or _cov.get('total_layers') != 24 or _cov.get('gdn_layers') != 18):
            bad.append(f'p0_g18_coverage_mismatch/{_cov}')
        for _arm in ('BOTH_s0.0', 'BOTH_s1.0', 'R_s1.0'):
            _m = _un.get('G18_uniform_patch', {}).get('measurements', {}).get(_arm, {})
            if _m.get('weight_spread_max') != 0.0:
                bad.append(f'p0_g18_spread_not_zero/{_arm}')
        if _un.get('gate', {}).get('status') != 'PASS':
            bad.append('p0_uniform_gate_not_pass')
    _re = _p0j('results/E16s/p0_retention_student_r1.json')
    if _re:
        _b = float(_re.get('G14_base_ret', {}).get('base_ret', -1))
        if abs(_b - 0.784539115467472) > 1e-6 or not (0.6 <= _b <= 0.95):
            bad.append(f'p0_base_ret_mismatch/{_b}')
        if _re.get('gate', {}).get('status') != 'PASS':
            bad.append('p0_retention_gate_not_pass')
    res['tz_sha256_base'] = _sha256_file(TZ_PATH) if TZ_PATH.exists() else 'absent'
    # `tz_sha256` (ТЗ r24 §4) — хэш УПРАВЛЯЮЩЕГО ТЗ подревизии; базовый печатается рядом
    res['tz_sha256'] = _sha256_file(TZ_SUBREV_PATH) if TZ_SUBREV_PATH.exists() else 'absent'
    res['p0_facts'] = {'checked_objects': len(res['p0_objects']),
                       'tz_base': res['tz_sha256_base'][:12]}
    print('--- P0-факты (r21):', json.dumps(res['p0_facts'], ensure_ascii=False))

    # r23 (§2.4, §3.2 ТЗ E16S r2): исполнимая публикация «правила не изменились» + измеритель G17
    res.update(_gate_spec_r24(bad))
    res['gate_spec_scope'] = {'V': list(GATE_SCOPE_V), 'G': list(GATE_SCOPE_G),
                              'excluded': sorted(GATE_SPEC_EXCLUDE)}
    res['peaks_rss'] = _peaks_rss(bad)
    res['g13_resolution'] = {k: v for k, v in _g13_resolution(bad).items()
                             if k in ('source_path', 'step', 'n', 'growth', 'sd', 't', 'p',
                                      'ci95', 'mde', 'verdict', 'tolerance_vs_resolution',
                                      'allowances', 'allowances_rule', 'adopted', 'adopted_abs',
                                      'verdict_r24', 'plan_0.1mde_would_still_fail',
                                      'plan_0.5mde_would_still_fail', 'transition_point',
                                      'both_verdicts', 'supersedes', 'principle', 'c5_source')}
    res['tz_rev'], res['tz_sha256_prereg'] = TZ_REV, TZ_SHA_REV
    print('--- gate_spec_sha256:', res['gate_spec_sha256'], 'gate_spec_absent:',
          res['gate_spec_absent'], 'diff:', res['gate_spec_diff'])
    # r24: C1/C2/C7 (отдельный артефакт) + C3/C4 в основной
    _bist = _bistability_r24(bad)
    res['bistability_r24'] = {k: _bist.get(k) for k in
                              ('source_path', 'thresholds', 'bins', 'checks', 'ok', 'marker')}
    res['bistability_r24']['artifact'] = 'results/E16s/e16s_bistability_r24.json'
    res['bistability_r24']['sha256'] = (_file_sha256(BIST_PATH) if BIST_PATH.exists() else 'absent')
    res.update(_c3_c4_r24(bad))
    _pk = res.get('peaks_rss', {}).get('B', {})
    res['g17'] = {'meters': {'statm': _pk.get('verdicts', {}).get('statm'),
                             'ru_maxrss': _pk.get('verdicts', {}).get('ru_maxrss')},
                  'any_meter': _pk.get('verdicts', {}).get('any_meter'),
                  'budget_gb': _pk.get('budget_gb'), 'cap_needed_for_pass': _pk.get('cap_needed_for_pass'),
                  'note': 'upper_bound: ru_maxrss — high-water всего процесса, 0.59 ГБ — верхняя '
                          'оценка превышения стадии; вердикт FAIL_UNDER_DECLARED_BUDGET, а не '
                          '«прибор сломан»',
                  'source': 'machine_totality_r24.json → peaks_rss.B.verdicts'}
    res['g13'] = {k: res['g13_resolution'].get(k) for k in
                  ('allowances', 'adopted', 'adopted_abs', 'plan_0.1mde_would_still_fail',
                   'plan_0.5mde_would_still_fail', 'transition_point', 'verdict_r24',
                   'both_verdicts', 'supersedes', 'principle')}
    res['g13']['note'] = ('имя блока r23 `g13_resolution` сохранено (прежние вердикты не '
                          'переписываются); здесь — сводка §4.2 ТЗ r24')
    # провенанс r24 (ТЗ r24 §4): store не перепускается (G24-1), время и маркер — в артефакте
    res['store_path'] = STORE_PATH
    res['store_sha256'] = _file_sha256(ROOT / STORE_PATH) if (ROOT / STORE_PATH).exists() else 'absent'
    if res['store_sha256'] != STORE_SHA:
        bad.append(f'g24_1_store_changed/{res["store_sha256"]}≠{STORE_SHA}')
    _src_txt = Path(__file__).read_text(encoding='utf-8')
    if re.search(r'^\s*(?:import|from)\s+(?:torch|tensorflow)\b', _src_txt, re.M):
        bad.append('g24_1_torch_import_in_script')
    res['script_sha256'] = res['script_sha']
    res['started_at'] = started_at
    res['tz_subrevision_path'] = 'docs/TZ_E16S_R24.md'
    res['tz_governance'] = {
        'base_tz': str(TZ_PATH.relative_to(ROOT)), 'base_tz_sha256': res.get('tz_sha256_base'),
        'subrevision_tz': str(TZ_SUBREV_PATH.relative_to(ROOT)), 'subrevision_tz_sha256':
            res.get('tz_sha256'),
        'rule': 'версия машины и имя артефакта сверяются с ТЗ ПОДРЕВИЗИИ (r24); капы §6/§7.0, '
                'QUOTED-числа и P0-строки — с базовым ТЗ (r23), которое по дисциплине r24 не правится'}
    res['finished_at'] = _now_iso()
    res['wall_s'] = round(time.time() - T0, 3)
    if res['wall_s'] >= 60:
        bad.append(f'g24_1_wall_s/{res["wall_s"]} ≥ 60')
    res['ok'] = not bad
    res['bad'] = bad          # дублирует gate.bad на верхнем уровне: так артефакт читается одной
    res['marker'] = MARKER    # строкой (`d['bad']`), не заглядывая в gate (просьба r24)
    res['gate'] = {'status': 'PASS' if not bad else 'FAIL', 'bad': bad}
    dump_json_atomic(res, OUT)
    print('GATE:', res['gate']['status'], bad)
    try:
        print('artifact:', OUT.relative_to(ROOT))
    except ValueError:          # инъекционный прогон пишет вне репо (E16S_MACHINE_OUT)
        print('artifact:', OUT)
    print('E16S_MACHINE_TOTALITY_DONE')
    print(MARKER)
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
