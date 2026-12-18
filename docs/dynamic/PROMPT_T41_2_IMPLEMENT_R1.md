
## РАБОЧАЯ ДИСЦИПЛИНА (обязательна, иначе ты умрёшь от output-token limit)
Твой provider имеет жёсткий бюджет выхода ~16K токенов на ответ, и длинные
мысленные блоки съедают его. Поэтому:
1. **ПЕРВЫЙ ответ = сразу tool call** (read `docs/TZ_T4_1_2_arch.md`). Никакого
   плана в тексте ответа.
2. **Ни один tool call > 80 строк нового содержимого.** Больший файл = несколько
   последовательных вызовов: `write` на заголовок + first часть, затем
   `bash: cat >> file << 'EOF' ... EOF` кусками <=60 строк.
3. **Один модуль за раз**, порядок: (1) `prism/field.py` (добавить smooth_ma +
   loopy_flag), (2) `prism/surrogates.py`, (3) `prism/masplit.py`,
   (4) `prism/invariants.py` (добавить записи), (5) строки в `prism/review.md` §А,
   (6) `experiments/t4/t4_1_filter_null.py`. После каждого модуля —
   `bash: .venv/bin/python -m py_compile <файл>` и строка `CHECKPOINT <N> OK`.
4. В тексте ответов — <=100 слов. Всё решение — в коде, не в прозе.
5. **ОПОРНЫЙ РЕФЕРЕНС**: в `/tmp/t412_draft/` лежат `masplit.py` и
   `surrogates.py` (черновики по тому же TZ r2). Используй их как БАЗУ:
   сверь с TZ (TZ главный), исправь расхождения, потом устанавливай в `prism/`.
   Слепо не копировать — формулы проверять (особенно: cos zero-row guard,
   seed-расписание, DC/Nyquist bins в fourier_surrogate).

# PROMPT_T41_2_IMPLEMENT_R1 — реализация T4.1-2 по архитектурному ТЗ r2

Твоя задача — написать КОД по архитектурному ТЗ `docs/TZ_T4_1_2_arch.md` (ревизия r2,
прочитай его ПОЛНОСТЬЮ, это главный документ задачи). Рабочая директория — корень репо
`/home/survivor/work/prism`. Python для проверки: `.venv/bin/python` (numpy есть; torch
для чистых numpy-модулей не нужен).

## Границы (НЕ трогать)
- `experiments/t4/t4_1_cross.py` — НЕ правится (артефакт T4.1-1 опубликован, RULES_CORE §3).
  Из него БЕРЁШЬ `pair_stats` (исходник ниже) как поведенческий якорь D3.
- `results/e64/T4_1_CROSS.json`, `/data/prism_kernels/exp62/gen_layers_qwen.npz` (+ `_meta.json`),
  `results/e63/t25_ekurve.json`, `experiments/e61_70/exp64_A5_thread.py` — только чтение.
- Числовые пре-реги `docs/TZ_add_4-8.md` v1.6 §4.3/§4.5 — не переривать.
- НЕ коммитить ничего (коммит делает ревьюер). НЕ запускать полный прогон эксперимента
  (запуск после коммита, G7). Сам self-test и unit-test ГОНЯТЬ.
- Файлы параллельной сессии не трогать.

## Что писать (порядок)

### 1. `prism/field.py` — ДВА новых имени (D1 + loopy_flag)

**`smooth_ma(u, W)`** (D1) — точная MA репо, формула ДОСЛОВНО из `exp64_A5_thread.py`
(строки 33-35, пин sha `c9ecd4e6c6e5a44239777c26552f9baab652db3b848f89ca72d02106568f94f4`):

```python
def smooth_ma(X, w=16):
    c = np.cumsum(np.pad(X, ((w // 2, w // 2), (0, 0)), mode="edge"), axis=0)
    return (c[w:] - c[:-w]) / w
```

Важно (erratum TZ v1.6-1.4): эффективные тапы = −(w//2−1)..+(w//2) — НЕ центрированные.
W=16 ⇒ −7..+8; W=4 ⇒ −1..+2.
Known-answer (из erratum, зафиксирован ДО данных): X = 0..9 (1-D → преведи в [10,1] или
проверяй на (10,D)), w=4 ⇒ out[1] = 1.5, out[8] = 8.25; w=16 ⇒ out[0] = 2.25;
постоянный ряд ⇒ сам себя (тождественно).
Docstring — по §В `prism/review.md`: источник (TZ §4.5 T4.1-2, D1), known-answer.
**Behavioral-якорь** (в self-test скрипта, не в модуле): core `smooth_ma` ≡ AST-splined
`smooth_ma` из `exp64_A5_thread.py` (AST-сплайн — см. `splin_smooth_ma()` в
`t4_1_cross.py:94-105`) на тех же входах, max|Δ| < 1e-13.

**`loopy_flag(vcurve, name)`** — рядом с `degen` (field.py:149). Формула ДОСЛОВНО из
A5 (`exp64_A5_thread.py:28`):

```python
def loopy(n): return bool(max(t25["curves_k1_96"]["real"][n][1:])>0.95) or n in("wiki_0","wiki_4")
```

ядро-версия: `def loopy_flag(vcurve: np.ndarray, name: str) -> bool:` =
`bool(np.max(vcurve[1:]) > 0.95) or name in ("wiki_0", "wiki_4")`.
Grep по `prism/`: других определений `loopy` НЕТ (проверь). known-answer: граница 0.95
(как у `degen`, field.py:149 — прочитай её формат).

### 2. `prism/surrogates.py` — НОВЫЙ модуль (D2 + secondary-генераторы)

Чистые numpy-функции, без путей/модели. Torch НЕ импортировать (лёгкий бандл).

**`fourier_surrogate(u, seed) -> np.ndarray`** — фазовая рандомизация, сохраняющая
периодограмму `S_x` исходного ряда `u [T, D]` (по временной оси, ось 0).
Требования (TZ §2.1 D2):
- real-valued выход; точное сохранение `S_x`: max относительное отклонение
  `|U(ω)|²` между исходным и суррогатом < 1e-12 (known-answer, ДО данных).
- DC-компонента обрабатывается явно (не рандомизируется фаза DC — фаза DC = знак;
  фиксация: DC сохраняется как есть, мутационная пара §3.1 п.7 проверяет это).
- Фазы перемешаны: суррогат ≠ исходный (max|Δ| > 0 по большинству позиций).
- Детерминизм: сид-расписание по прецеденту `prism/permutation.py::generate_null`
  (прочитай его — коммит a6ee079): суррогат b дока d тянется из СВОЕЙ ленты
  `np.random.default_rng(BASE + d * N_SURR + b)`, без глобального сида. BASE и N_SURR
  — параметры функции с зафиксированными default (в TЗ: `fourier_surrogate(u, seed)` —
  имя `seed` = полный сид ленты; документируй семантику в docstring).
- Метод: rfft по оси 0; амплитуды исходных, фазы — uniform [0, 2π) из ленты;
  сопряжённость Hermitian сохрани rfftpath-семантикой (numpy.rfft/irfft).

**`block_bootstrap(u, block_len, seed) -> np.ndarray`** — block-bootstrap ряда [T,D]:
куски длины block_len из собственной ленты `default_rng(seed)`, цикл с замыканием на
T (или обрезка — выбери и задокументируй; known-answer: детерминизм по сиду).
**`ar_surrogate(u, p_order, seed) -> np.ndarray`** — AR(p)-процесс, подогнанный к ряду
(метод моментов / Yule-Walker на автокорреляциях по временной оси), генерация T новых
значений на шумовом входе из ленты `default_rng(seed)`. known-answer: для AR(1) с
известным φ на синтетическом входе — параметры восстанавливаются в пределах MC.
(Эти два — secondary-нули, TZ §1 пункт 2. Качество «достаточно для null», не для
публикации формул.)

Каждая функция: docstring с источником (TZ §2.1/§2.3), known-answer, без print.

### 3. `prism/masplit.py` — НОВЫЙ модуль (D3)

**`ma_cross_term(u, W, kmax) -> dict`** — машина `C(k,W)` + G8′. ВХОД — `u [T,D]`
(уже unit-norm строки, как в T4.1-1: row-renorm делает скрипт, НЕ функция — как в
T4.1-1). Функция сама считает `s = smooth_ma(u, W)` (импорт из `prism.field`),
`r = u − s`, и возвращает per-k `{R, R_s, R_r, C, C_dot, C_cos}` + G8′-остаток.

Математика = `pair_stats` из T4.1-1 (исходник ниже) + одно изменение по ТЗ r2:
**cos-знаменатель через explicit zero-row guard** (ревью R1 Q4):
`cos(a,b) = ⟨a,b⟩/(‖a‖·‖b‖)` при `‖a‖·‖b‖ > 0`, иначе `0.0` — БЕЗ `max(·, 1e-12)`
(обход G12 AP1; на данных T4.1-1 кланп не срабатывал ⇒ guard численно эквивалентен).

Исходник `pair_stats` T4.1-1 (якорь; `experiments/t4/t4_1_cross.py:118-140`):

```python
def pair_stats(u, s, r, kmax=KMAX):
    import numpy as np
    T = len(u)
    out = {}
    for k in range(1, kmax + 1):
        R = float(np.sum(u[:-k] * u[k:]))
        Rs = float(np.sum(s[:-k] * s[k:]))
        Rr = float(np.sum(r[:-k] * r[k:]))
        C = float(np.sum(s[:-k] * r[k:]) + np.sum(r[:-k] * s[k:]))
        a1 = s[:-k] * r[k:]
        a2 = r[:-k] * s[k:]
        dot1 = a1.sum(axis=1)
        dot2 = a2.sum(axis=1)
        n1 = np.maximum(
            np.linalg.norm(s[:-k], axis=1) * np.linalg.norm(r[k:], axis=1), 1e-12)
        n2 = np.maximum(
            np.linalg.norm(r[:-k], axis=1) * np.linalg.norm(s[k:], axis=1), 1e-12)
        ccos = float((dot1 / n1).sum() + (dot2 / n2).sum()) / (T - k)
        out[k] = dict(R=R, R_s=Rs, R_r=Rr, C=C, C_dot=C / (T - k), C_cos=ccos)
    return out
```

G8′ (тождество `R = R_s + R_r + C`): относительная невязка
`|R − R_s − R_r − C| / max(|R|,|R_s|,|R_r|,|C|,R(0))`, R(0) = Σ(u*u) — как в
`t4_1_cross.py::g8_prime` (строки 143-157). Возвращать worst + per-k.

**Behavioral-якорь** (ревью R1 F4 — ОБЯЗАТЕЛЬНО): core `ma_cross_term` ≡
`pair_stats` T4.1-1 на одном фиксированном входе (строка wiki_0 из NPZ, L23_u,
row-renorm, W=16, k=1..24) — max|Δ| < 1e-13 по всем 6 полям. Якорь живёт в
self-test Скрипта (п.5), не в модуле.

### 4. `prism/invariants.py` — known-answer + мутационные пары (TZ §3.1 п.5/п.7)

Формат записи (существующий, пример):

```python
INVARIANTS: dict[str, Invariant] = {
    "O2_eq_O3": Invariant("g_uni(J) == gauge_share(G=ΣJJᵀ)", ("p_algebra",),
                          _chk_O2_eq_O3),
    ...
}
```

Добавь (функции-проверки в стиле `_chk_*`, получают `rng: np.random.Generator`):
1. `smooth_ma_known`: X=0..9, w=4 ⇒ out[1]=1.5, out[8]=8.25; w=16 ⇒ out[0]=2.25;
   постоянный ряд ⇒ тождественно (все сравнения abs tol 1e-12).
2. `ma_cross_term_G8p`: G8′ на случайном входе (rng) < 1e-12; постоянный ряд ⇒ C≡0;
   нулевой ряд ⇒ все статистики = 0, без NaN/inf.
3. `fourier_surrogate_Sx`: max относительное отклонение |U(ω)|² < 1e-12; суррогат
   ≠ исходный; DC сохраняется.
4. Мутационные пары (TZ §3.1 п.7, review.md §Б п.2): для каждого переносимого имени
   проверка, что подмена константы МЕНЯЕТ результат (assert на разность):
   - `smooth_ma_mut`: окно w → w+1 меняет out (на неровном входе);
   - `ma_cross_term_mut`: нормировка (T−k) → T меняет C_dot (на входе где k>0);
   - `fourier_surrogate_mut`: отбрасывание DC-бина (рандомизация DC) меняет результат.
5. `loopy_flag_known`: 0.95-граница (vcurve с max=0.95 ⇒ False; max=0.9501 ⇒ True;
   name="wiki_0" с плоским vcurve ⇒ True).

### 5. `prism/review.md` — строки в §А (карта ядра)

Добавь строки в таблицу §А в существующем формате (колонки: Хочу | Куда | Зовут | Зависит):
- `smooth_ma` + `loopy_flag` → `field.py` (Зовут: 0 на момент коммита — честно), pure.
- `surrogates.py` (Fourier/block/AR null-генераторы) — чистые функции, pure, Зовут: 0.
- `masplit.py` (машина C(k,W) + G8′) — pure, Зовут: 0.
Строка в §Д (если есть журнал добавлений — прочитай хвост review.md и следуй его формату).

### 6. `experiments/t4/t4_1_filter_null.py` — скрипт эксперимента

По образцу `experiments/t4/t4_1_cross.py` (прочитай его ПОЛНОСТЬЮ — паттерн пинов,
self-test, trackio, артефакта). Структура:
- Шапка-докстринг: TZ-источник, определения «из TZ, не из вывода».
- Пины G1′ (ДОСЛОВНО из t4_1_cross.py: NPZ_SHA `f142f297…`, T25_SHA `b7f865bc…`,
  A5_SCRIPT_SHA `c9ecd4e6…`, A5_ARTIFACT_SHA `c5a50dd5…`) + проверять `sha256_file`
  перед работой (`prism.field.sha256_file`).
- `MACHINE = "t4_1-filter-null-r1"`, `MACHINE_SUBREVISION = "1.0"`.
- Данные: те же 64 дока из NPZ (shape (384,1024), row-renorm — как в T4.1-1).
  Пул = все 64 (T4.1-1 мерял на всех; loopy-пул не нужен для null-сравнения —
  проверь в TZ §1: сравнение per-doc real vs свой null).
- Self-test (ПЕРЕД числами, падает до SystemExit — как в T4.1-1):
  (a) unit-test TZ §1: белый вход (iid noise, T=20000 ≫ W=16 — TZ verified при T=200k),
      `smooth_ma` + `ma_cross_term` → `C(k)/σ²` vs closed form W=16:
      `C(k)/σ² = 2[1{k≤7}/16 − (16−k)/256] + 1{k=8}/16` (k=1..15), 0 при k≥16;
      цветные числа TZ: k=1 +0.0078, k=7 +0.0547, k=8 0, k=9 −0.0547, k=15 −0.0078.
      Сравнение ДОПУСКАЕТ 3-й знак (TZ: «совпадение до 3-го знака») — tol на уровне
      3-го значащего, не абсолютный 1e-3 (задокументируй tol в логе).
      σ² = variance белого входа (зафиксируй в логе).
  (b) behavioral-якорь D1: core `smooth_ma` ≡ AST-splined A5 `smooth_ma` (max|Δ|<1e-13).
  (c) behavioral-якорь D3: core `ma_cross_term(wiki_0, W=16, kmax=24)` ≡
      `pair_stats` из t4_1_cross.py (AST-загрузка pair_stats через ast-модуль как в
      splin_smooth_ma, или прямой импорт — прямой импорт НЕЛЬЗЯ, т4_1_cross.py
      записывает артефакт при импорте? проверь: он исполняемый; загрузи функцию
      AST-сплайном, как splin_smooth_ma).
  (d) known-answer D2 (S_x сохранение + перемешивание + DC).
  (e) G8′ на случайном входе.
  (f) ΣC-инвариантность (TZ §4.3): ΣC инвариантна к совместной перестановке пар
      (s_t,r_t) — воспроизвести на 3 перестановках (одна и та же перестановка индексов
      для s и r); НЕзависимые перестановки меняют ΣC (отрицательный контроль).
- Основной цикл: per-doc real-профиль (W∈{4,16}, k=1..24, k≠W) через
  `prism.masplit.ma_cross_term` + per-doc distribution Фурье-нуля: B=200 суррогатов
  (`fourier_surrogate`, сид-расписание BASE + d*200 + b, d = индекс дока в
  зафиксированном порядке), на каждом суррогате тот же сплит (W из того же цикла)
  через тот же `ma_cross_term`. secondary blk/AR: включи в артефакт как
  supplementary (AR порядок = 2, block_len = 16 — зафиксируй в скрипте константами
  с комментарием «выбор эксперимента, TZ §2.3»).
- Сравнение (TZ §1 «профиль при фиксированной ΣC»): per-k профиль real vs
  null-распределение → percentile (5/95) + z-score = (obs − mean(null)) / std(null)
  per-k per-doc. Агрегат по докам — медиана per-k + `paired_bootstrap`
  (`prism.nulls_and_stats.paired_bootstrap`) для CI агрегированной по докам
  статистики. В артефакте: ΣC(real) per-doc vs ΣC(null-дистрибуция) — как CHECK
  (TZ §3.4), не как условие.
- Гейты в main: G1′ (пины), G8′ worst < 1e-12 на каждом доке, finiteness всех
  записанных чисел, shape (384,1024) на каждом доке, B==200 на каждом доке.
- trackio (обязателен, AGENTS.md; формат — как в T4.1-1, прочитай его trackio-блок):
  run name `expT4_1filternull_r1`, group CPU, t=0 config-точка (device=cpu,
  model=none(disk-only), log path, md5 log, revision, script_sha256, seed, machine,
  started_at), stage-точки, финальная finished_at + status; crash-handler atexit
  (status=crash, не молча). `TRACKIO_DIR` не задавать в скрипте (run_one.sh экспортирует).
- Лог: `ExpLog` из `prism.explog`, путь `logs/e64/t4_1_filter_null.log`
  (создай каталог если нет).
- Артефакт: `results/e64/T4_1_FILTER_NULL.json` через `dump_json_atomic`
  (`prism.artifact_io`): meta (machine, machine_subrevision, script_sha256, script
  path, git_commit через `git rev-parse HEAD`, started_at, finished_at, pins, B,
  W_set, k_range, seeds schedule BASE/N_SURR), per-doc real-профили (W=4, W=16,
  k=1..24), per-doc null-дистрибуции (B=200: per-k mean/std/percentile5/percentile95
  + z-score real vs null), ΣC real vs null per-doc, secondary blk/AR профили,
  self-test-результаты (все подпункты + tol), gates (все true + worst G8′),
  `ΣC` инвариантности (3 перестановки + отрицательный контроль).
  Запрещено: писать в артефакт интерпретацию исходов (i)-(iv) — только статус
  `NOT_INTERPRETED` (интерпретация — после ревью).
- НЕ запускать полный прогон (только self-test + `--smoke` режим: 2 дока × W=16 ×
  B=20 — проверить цикл на малом; smoke пишет в /tmp, не в results/).

## Формат результата
В конце напечатай: список созданных/изменённых файлов с строками, статусы self-test
и smoke (PASS/FAIL + ключевые числа: max|Δ| якоря D1/D3, G8′ worst, closed-form
расхождение), `git status --short` (чтобы я видел ровно твои файлы).
НЕ коммитить. НЕ запускать полный прогон.

## Стиль
- Python-комментарии — как в существующих модулях prism/ (читай field.py /
  nulls_and_stats.py для тона: docstring с источником, математика в формулах).
- Mixed-script запрет (G10): ни CJK/хангыль, ни латиница внутри кириллических слов.
  После написания прогони: grep -nP "[а-я][a-zA-Z]{2,}|[\x{4e00}-\x{9fff}]" по
  своим файлам.
- py_compile на каждом новом файле до само-проверки.
