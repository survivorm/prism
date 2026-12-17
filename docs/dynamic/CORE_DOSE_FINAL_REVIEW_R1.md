VERDICT: (пока UNKNOWN)

## Шаг 2 — проверка ТЗ §7

- (а) `prism/dose.py` существует (4.5K); имена на месте: Bias:32, Diag:43,
  RankK:57, solve_spd:88, fit_dense:94, dense_apply:110, DenseRidge:114.
- (б) `tests/test_dose.py`: `.venv/bin/python -m pytest tests/test_dose.py -q`
  → **8 passed in 2.58s**. Факт подтверждён.
- (в) «все 5 копий побайтово идентичны» — ПРОВЕРЯЛ СЕБЯ. sha256 сегментов
  (ast-вырезка class/def, включая docstring, без комментариев):
  - Bias: cb04ed36f26b — идентичны во ВСЕХ 5 файлах.
  - Diag: 09d205cf57fb — идентичны во ВСЕХ 5 файлах.
  - RankK: ДВА кластера — {e16s_econ2, e16s_sb8_econ2, e16s_universal_metrics}
    = 2d6e4c31a8bf; {e16s_sb9_trajrepair_gen, e16s_sb9rf_gen} = 077b6ec8ee89.
    Разница: в econ2-кластере есть class-docstring RankK + однострочный
    `self.A = torch.linalg.solve(...)`, в sb9-кластере без docstring и
    перенос на 2 строки. ТЕЛА семантически одинаковы; побайтово — НЕТ.
  - solve_spd: 3 разных docstring («Быстрое решение…», «Копия cand1 L133…»,
    «Копия cand1/SB9…»), тела идентичны. universal_metrics.py solve_spd не
    содержит вообще.
  - fit_dense: только в sb9_trajrepair_gen (docstring «cand1 L375-419») и
    sb9rf_gen (docstring «cand1/SB9»); тела идентичны.
  - dense_apply: только в sb9_trajrepair_gen.py.
  Итог: утверждение §7 «все 5 копий … побайтово идентичны» — перебор:
  побайтово идентичны только Bias и Diag; RankK/solve_spd/fit_dense
  различаются docstring'ами и переносами строк. См. P2-1.
  Портирование в ядро сверено с эталоном (L172–240 r1-скрипта): тела Bias/Diag/RankK/
  solve_spd/fit_dense/dense_apply в `prism/dose.py` побайтово совпадают с
  r1-блоком (fit_dense 29d8e1255934 = 29d8e1255934, dense_apply
  a0451210418f = a0451210418f); отличия — только добавленные/переставленные
  class-docstring (совпадает с пометкой §7 «правки после PASS — только
  docstring-опечатки P3»).
- (г) sha `docs/dynamic/CORE_DOSE_LOOP_R1.md` =
  7400c255dc5b6ada1ab4295a154e3bc9ff114164aa9fac7c1d96b38558a040b4 — СОВПАДАЕТ
  со строкой ТЗ L157. P2 по sha не требуется.
- §7 «Машина»: `experiments/e16/e16s_sb9_trajrepair_gen_r2.py` существует
  (39.8K). TRACK_NAME/OUT/REVISION — проверить в шаге 3.

## Шаг 3 — машина r2

Diff r1 vs r2: ровно 6 hunks (diff -u, 192 строки):
1. Header docstring: r1→r2 + блок «Разница r2 против r1» — допустимо (кат. 1).
2. Docstring-хвост: артефакт r1.json→r2.json, маркер SB9_DONE→SB9_R2_DONE,
   пометка I1 — допустимо (кат. 1+4).
3. OUT→…_r2.json, +OUT_R1, TRACK_NAME→exp16s_sb9_trajrepair_r2, REVISION=r2
   — допустимо (кат. 2+7). SEED=20261216 не тронут.
4. Блок локальных Bias/Diag/RankK/solve_spd/fit_dense/dense_apply (L172–240 r1)
   заменён на `from prism.dose import Bias, Diag, RankK, solve_spd, fit_dense,
   dense_apply` (+ 3 комментария) — допустимо (кат. 3). Имена те же.
5. meta.estimators_source добавлен — допустимо (кат. 5).
6. I1-гейт + gates.I1_identity_vs_r1 + print("SB9_R2_DONE") — допустимо
   (кат. 4+6).

ПРОВЕРЕН: ни одного изменения BITS/GROUP/PREFIX_LEN/MAX_NEW/N_PROMPTS/
LAMS_DENSE/PUB_NORMS/K3_PPL_DENSE_01, rich_pass/gen_greedy/RepairHook/
load_prefixes, G0–G5/K3-логики, decision-логики. P1 нет.

Determinism: torch.manual_seed(SEED) — r2 L323 (в main, как в r1);
do_sample=False — L301 (gen_greedy); .double() — L210 (nll) и L398 (fit).
Ничего не изменилось относительно r1 (diff пуст по этим строкам).

I1-гейт:
- (б) УПАСТЬ может: `raise AssertionError(f"I1 identity: …")` (L803) — явный
  raise, не лог-строка. До него — _log("I1 ПРОВАЛЕН…").
- (в) Отсутствие r1-артефакта = FATAL: `assert OUT_R1.exists()` (L786).
  Нюанс: это assert (не действует при python -O), но при -O следующий
  `json.load(open(OUT_R1))` упал бы с FileNotFoundError — FATAL в любом режиме.
- (а) I1_FIELDS (10): fp_reference_tokens, variants, metrics_vs_fp, nll_table,
  axis_c_split_half, decision, gates.G2_fix_verification,
  gates.G5_liveness_median_unique_tokens_per_doc, gates.K3_static_anchor_dense_01,
  fit_summary. Числовые поля артефакта r1 НЕ покрытые I1 (проверил по
  results/E16s/sb9_trajrepair_gen_r1.json):
  * meta.* (revision, script, script_sha, git_commit, wall_s=1195.5,
    started_at, peak_rss_gb=11.003, debts…) — ПРАВИЛЬНО не покрыты:
    run-зависимые/окружающие величины, обязаны различаться между r1 и r2.
  * gates.G0_fake_quant_known (max_dev=0.0, zeros_max=0.0) — константы
    known-answer, не зависят от оценщиков. Допустимо.
  * gates.G3_M0_identity.n_token_diff=0, gates.G4_fp_determinism.
    n_token_diff=0 — hook-пайплайн/FP-детерминизм; M0 (estimator=none) и FP
    оценщики не проходят. Допустимо.
  * gates.G1_synthetic_known (bias_capture=1.0, diag_ok=true,
    rankK_capture_in=0.999, rankK_capture_tail=-0.7632) — ЧИСЛА, вычисленные
    оценщиками Bias/Diag/RankK на синтетике, И не в I1_FIELDS. Реальный
    (хоть малый) пробел: теоретическое изменение поведения портированных
    оценщиков на синтетике при совпадении на fit-данных прошло бы мимо I1.
    Обоснование допустимости: синтетика фиксирована, а все store-зависимые
    разделы (fit_summary, variants, metrics_vs_fp, nll_table, decision, G2)
    покрыты ⇒ практиковому сценарию «порт изменил поведение» I1 ловит.
    См. P3-2.
  * axes_note — строка, не число.
- Формулировка docstring «ВСЕ числовые поля артефакта r2 обязаны совпасть
  побайтово» шире реализации (10 данных-разделов); комментарий в коде
  корректнее: «ВСЕ данные-разделы». См. P3-1.

## Шаг 4 — карта ядра и реестр долга

- `prism/review.md` L46: строка dose.py в §А есть. Содержит «0 (новый модуль
  17.12; первый вызывающий — машина SB9 r2; known-answer тесты
  tests/test_dose.py)» и torch-пометку «torch (не в лёгком бандле)».
  ПРОВЕРКА «Зовут 0»: `grep -rn "prism.dose" --include="*.py"` даёт ровно ОДИН
  production-вызывающий — `experiments/e16/e16s_sb9_trajrepair_gen_r2.py:191`
  (+ tests/test_dose.py:24). Число «0» в карте противоречит же её
  скобочной ссылке на r2 — карта устарела (r2 импортирует ядро). См. P2-2.
- `docs/FIX_PROPAGATION.md` L58: строка FP-4 есть, статус
  «PARTIAL: копия осталась» — обоснован п.10 (опубликовавшие артефакты
  скрипты не правятся; экземпляров два: ядро + 5 скриптов-копий).
  «Что закрывает строку»: перевод вызывающих мест на `from prism.dose import …`
  в новых ревизиях (первая — машина SB9 r2) — выполнимо, и уже начато
  (r2 импортирует). Формулировка «(… побайтово идентичные — diff 17.12)»
  в строке «Где живут копии» повторяет неточность §7 ТЗ. См. P2-1.

## Шаг 5 — CJK-гейт

`grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}\x{ac00}-\x{d7af}]"` по пяти
файлам (prism/dose.py, tests/test_dose.py, docs/TZ_E16S_SB9_TRAJREPAIR.md,
experiments/e16/e16s_sb9_trajrepair_gen_r2.py, docs/FIX_PROPAGATION.md):
0 совпадений (RC=1). Все пять файлов чисты; разделять «нанесённые правки»
от истории не потребовалось.

## Замечания

P1: нет.

P2-1 (правка, к следующей ревизии). Где: docs/TZ_E16S_SB9_TRAJREPAIR.md §7
L150-152 («все 5 копий … побайтово идентичны — diff 17.12») и
docs/FIX_PROPAGATION.md FP-4 «Где живут копии». Что: побайтово идентичны
во всех 5 файлах только Bias (cb04ed36f26b) и Diag (09d205cf57fb); RankK
образует 2 кластера (2d6e4c31a8bf vs 077b6ec8ee89: class-docstring +
перенос строки self.A), solve_spd — 3 docstring, fit_dense существует в 2 из
5 файлов с разными docstring'ами, dense_apply — в 1. Функциональные тела
идентичны во всех копиях (parity-тест = 0.0 подтверждает поведением).
Почему важно: «побайтово» — проверяемое утверждение, и при проверке оно
падает на RankK. Чинить: переформулировать в «тела функций идентичны во всех
5 копиях (docstring/форматирование различаются); поведенческий parity = 0.0
(tests/test_dose.py::test_parity_with_published_sb9_script)». Серьёзность:
правка (документальная точность, код не тронут).

P2-2 (правка, к следующей ревизии). Где: prism/review.md L46 (столбец
адопции строки dose.py). Что: «0» при живом вызывающем r2-скрипте; по RULES
§Ядро п.1 число вызовов — смысл карты. Чинить: поставить «1 (машина SB9 r2)».
Серьёзность: правка (карта маскирует adoption).

P3-1 (косметика). Где: docstring e16s_sb9_trajrepair_gen_r2.py («ВСЕ
числовые поля артефакта r2 обязаны совпасть» vs I1_FIELDS = 10 данных-
разделов; meta по построению различается между прогонами). Чинить: «ВСЕ
данные-разделы» — как в комментарии в коде. Не блокирует.

P3-2 (косметика). Где: I1_FIELDS r2-скрипта. Что: gates.G1_synthetic_known
(числа, вычисленные портированными оценщиками на синтетике) не в списке.
Чинить (опционально): добавить "gates.G1_synthetic_known" в I1_FIELDS —
одна строка, закрывает теоретический пробел. Не блокирует.

P3-3 (косметика). Где: TZ §7 «Машина» — строки «Скрипт: …gen.py»,
«Трак-имя: exp16s_sb9_trajrepair_r1», «Артефакт: …_r1.json» и Запуск
(run_one.sh sb9_trajrepair_r1 + gen.py) описывают r1; машина r2 фигурирует
только в буллете «Ядро». После запуска r2 (задача родителя) §7 «Машина»
станет о r2. Не блокирует это ревью.

## Вердикт

Целостность пакета: ядро портировано с сохранением тел (docstring — за
документированные правки P3 после PASS), тесты 8 passed, машина r2 отличается
от r1 только шестью разрешёнными категориями, I1-гейт падает явно и FATAL
без r1-эталона, CJK-гейт чист. Замечания P2 — документальная точность,
исполняются к следующей ревизии.

VERDICT: PASS (P1 нет; P2-1, P2-2 — к следующей ревизии)

## Цитата (AGENTS.md, «Всегда», пункт 1, дословно)

**Число — извлечённое из артефакта, а не припомненное**; рядом с любым числом
в доке — источник `артефакт:ключ` (`docs/RULES_EXPERIMENT.md`, пункт 11b).

CORE_DOSE_FINAL_REVIEW_R1_DONE
