# S11 r6 — внешнее ревью R1 (код + артефакт)

Ты — внешний ревьюер эксперимента. ЗАДАЧА: проверить (1) верность кода ТЗ v2.1 дословно,
(2) числа артефакта пересчётом, (3) провенанс, (4) формулировки. Читаешь файлы; модель
НЕ запускаешь; NOTHING не меняешь кроме одного ревью-файла. Сомнение в интерпретации →
STOP, запись в файл, VERDICT: REVISE (не додумывать).

## 0. Канон-файлы (первым делом `sha256sum`; при расхождении с ожидаемым — STOP + REVISE)

| файл | ожидаемый sha256 (первые 16 hex) |
|---|---|
| `docs/TZ_S11_R6_IMPCLOSE.md` (v2.1) | `b2cbec62015cab5b` |
| `results/local_probe/s11_v3_probe_16s.json` (входной стор) | `ca6719818e5e2128` |
| `results/local_probe/s11_v3_probe_zoo.json` (zoo, якоря) | `d99e2c1645ace89b81` |
| `data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json` (пул) | `251ea70a8c6925a2` |
| `experiments/_audit_checks/s11_v3_probe_r6.py` | `69548278db66ef6d` |
| `results/local_probe/s11_v3_probe_r6.json` (артефакт; sha посчитай сам) | — |
| `logs/S11/s11_v3_probe_r6.log` | — |

Сверь: `meta.tz_sha256`/`store_16s_sha256`/`zoo_artifact_sha256`/`pool_sha256`/`script_sha256`
в артефакте == фактические sha файлов на диске. Артефакт НЕ перепускается: store не трогай.

## 1. Код vs ТЗ v2.1 (дословно; по пунктам — да/нет + строки кода)

- Правила: `FLOOR_R=0.05` (Q_A), `FLOOR_D=0.20` (Q_D); `s ≡ 225 − j`; полосы near `[2,4]`
  (`j ∈ {221,222,223}`), far `[24,48]` (`j ∈ [177,201]`), ANCHOR `j=224`; терцили по всем
  `j ∈ [1,224]` (j=0 вне отбора; midrank; пороги печатаются); матчинг Q_D: `|Δ ln A| ≤ ln 1.5`,
  `Δs ≥ 20`, cap 3, near-порядок `rng(SEED + doc·7919 + 101)`; Q_A: T3↔T1, `|Δs| ≤ 1` внутри
  far, cap 4, без повторов, порядок T3 `rng(SEED + doc·7919 + 202)` (v2.1 A-7);
  сид подстановки `SEED + crc32(f"{doc}|{j}|{k}") % 100003` (§3.3) и `f"{doc}|{j}"` без k
  (G6-3, §F7) — обе формулы различены;
- support: ≥ 24 пар И ≥ 10 доков; NO_CARRIER(Q_D): ≥ 10 из 16 доков с `min_near A/max_far A > 1.5`;
  NO_CARRIER(Q_A): < 8 доков с обеими терцилями (с candidates); иначе `UNKNOWN(POWER, SUPPORT)`;
- одна объявленная деградация `[2,4] → [2,8]` (только при NO_CARRIER_D на `[2,4]`);
- k: старт 6; `k'_max = min(24, floor((4000 − 16)/P))` по фактическому P;
  `k' = min(k'_max, max(k+1, ceil(k·(mde_80/F)²)))`; не более одной эскалации; бюджет ≤ 4000;
- статистика: `Δ_doc` = среднее по парам дока от `(R_a − R_b)`, `Δ = mean_{n_used} Δ_doc`;
  t-ДИ (df = n_used − 1) — основная; бутстрап (SEED_BOOT=20261203, B=10000, percentile) и
  медиана — робастность; знак-тест: `k_min(6..16) = 6,7,8,8,9,10,10,11,12,12,13` (точный
  двусторонний бином, `p ≤ 0.05`); `mde_80 = coef_n(n_used)·sd_doc/√n_used` (coef_n из zoo,
  2.9977 при n=16) — ТОЛЬКО триггер эскалации и код причины `UNKNOWN(POWER)`, в правило статуса
  не входит;
- статусы дизъюнктны: `YES` = CI_lo > F ∧ k_same ≥ k_min ∧ p ≤ 0.05; `YES_NEG` симметрично;
  `NO` = CI ⊂ (−F,F) ∧ 0 ∈ CI; `SUB_FLOOR` = CI ⊂ (−F,F) ∧ 0 ∉ CI (в closure трактуется как NO);
  `UNKNOWN` = прочее (POWER / LODO / AMBIGUOUS); приоритет только S0 и NO_CARRIER;
- LODO (v2.1 A-3): атрибут `stability`; STABLE = оба счётчика 16/16; SIGN_UNSTABLE = счётчик
  знака < k_min(16) = 13 → `UNKNOWN(LODO)` ДО таблицы; PARTIAL = остальное, суффикс
  `_PARTIAL_LODO`;
- closure: таблица 4×4 (§2.4 ТЗ); NO_CARRIER до таблицы (ось = UNKNOWN + суффикс
  `_Q_{D,A}_UNTESTABLE`); порядок суффиксов: сначала `_UNTESTABLE`, затем `_UNSTABLE`/
  `_PARTIAL_LODO`; `NO_CARRIER_BOTH`; §9 обязателен для меток с PARTIAL/UNKNOWN/
  SIGN_REVERSED/NOT_DECIDABLE/UNTESTABLE/NO_CARRIER ИЛИ суффиксом `_PARTIAL_LODO`;
- гейты G6-1 (1e-12, 16+4 сравнений по документам) / G6-2 (1e-6, n=96) / G6-3 (0 расхождений,
  384 строки) / G6-4 (0.0) / G6-5 (allow_nan=False, атомарно) / G6-6 (оценка до измерения,
  факт ≤ 4000) / G6-7 (§5 + CJK по артефакту и отчёту) / G6-8 (disk-only реанализ 1e-12,
  метка идентична) / G6-9 (trackio) / G6-10 (n_threads=4, вне S0 по §2.4 п.1 v2.1 A-6);
  S0 = G6-1…G6-9 (G6-10 — deviation, не STOP);
- n_threads = 4 перебивает окружение ДО загрузки модели; `attn_implementation="eager"`, fp32;
- A = mean по 12 слоям и 12 головам (F5), пре-третмент (базовый контекст);
- `--reanalyze` disk-only: contrasts+verdict только из артефакта (ни стора, ни zoo, ни модели);
- §5: литеральный список запрещённых подстрок + CJK + «важность» только с «видимый счёт» в
  том же предложении; область — строковые поля артефакта и разделы «Выводы»/«Формулировки»
  отчёта.

## 2. Пересчёт чисел артефакта (независимо; `.venv/bin/python`)

Вход — БЛОКИ АРТЕФАКТА (measure.positions, selection.pairs, contrasts, verdict), НЕ стор:
1. Для каждой принятой пары: `R_a − R_b` из `cej[] − ce0` (R = mean_k(cej − ce0));
   `delta_doc[d]` = среднее по парам дока; `mean` = среднее по докам (n_used — доки с парами).
2. t-ДИ: `mean ± t_{0.975, n_used−1}·sd_doc/√n_used` (scipy).
3. Знак-тест: `k_same = max(n_pos, n_neg)`; p точный двусторонний бином (`math.comb`);
   сверка `k_min`.
4. `mde_80` по формуле; `coef_n(16) = 2.9977` (zoo).
5. LODO: 16 leave-one-document-out пересчётов — пересчитай счётчики (n_sign, n_status) из
   `contrasts.*.lodo.runs` и сверь со статусом `stability`.
6. closure: по таблице 4×4 + суффиксы (пересчитай метку из q_d/q_a + stability).
7. Гейты: `G6_2` (n=96, max_abs_diff ≤ 1e-6 — это и есть якорь A скана на проверенном zoo),
   `G6_1` (max_abs_diff ≤ 1e-12), `G6_3` (n=384, 0 mismatch), `G6_4` (0.0), `G6_6`
   (n_forwards ≤ 4000, оценка напечатана до измерения — проверь по логу).
8. Бюджет: `n_forwards = 16 (скан) + 16 (identity) + P·k_used` (эскалация — только те же
   позиции; сверь `meta.k_used`, `descriptive.escalation`).
Все численные расхождения > 1e-12 (или > 1e-6 там, где допуск) = MAJOR.

## 3. Провенанс и лог

- `meta`: `machine=s11-v3-probe-r6`, `machine_subrevision=2`, `kind=probe`, `status=ok`,
  `started_at`/`finished_at`/`wall_s` согласованы с логом (первая/последняя строка),
  `n_forwards` совпадает со счётчиком в логе, `n_threads=4`, `seed=20261202`, `SEED_BOOT=20261203`,
  `selection_sha` присутствует, `near_band` ∈ {narrow, wide};
- лог: маркер `S11_V3_PROBE_R6_DONE` первая (или ближайшая к первой) и последняя строка;
  `n_fwd_est(до измерения)=...` напечатан ДО строки «измерено позиций»; пред-чек §3.1b
  (n_pairs_Q_D/Q_A, ratio, terciles) напечатан до отбора;
- `deviations[]`: D-1 (identity в n_fwd_est), D-2 (G6-7 pending до отчёта) обязательны;
  если `near_band=wide` — D-9 обязателен; если эскалация — запись в `descriptive.escalation`;
- trackio: run `expS11_probe_r6_r2` (r2) в `.trackio` — config (started_at, script_sha, seed,
  revision) и stage-точки (scan/support/measure/analyze), финал status ok. (trackio — query-слой:
  проверь существование и согласованность, не глубже.)
- attempt-ситуации: если в логе видно несколько лончей — реши, артефакт из какого;
  противоречие «лог не тот прогон» = MAJOR.

## 4. Отчёт и формулировки

- `docs/dynamic/S11_R6_REPORT.md` существует (обязателен по ТЗ); разделы: выводы/числа/
  провенанс;
- §5 по артефакту И отчёту: запрещённые подстроки (`доказано`, `доказывает`, `механизм`,
  `attention is important`, `модель понимает`, `подтверждает теорию`, `закрыт окончательно`,
  `позиция важнее важности`, `причина веса`, `вызывает внимание`) + CJK — `hits = []`;
- отчёт НЕ закрывает карточку T31/T35 (ТЗ §0: r6 ответил на операционализацию; формулировка
  «исходный вопрос в конструкции r1 не переоткрывался» обязана быть);
- числа отчёта == числа артефакта (спот-чек ≥ 10 чисел).

## 5. Выход

Файл `docs/dynamic/S11_R6_REVIEW.md`: заголовок, sha-блок (фактические), разделы 1–5
с цифрами и строками, замечания (MAJOR/MINOR/NOTE), строка `VERDICT: PASS|REVISE|FAIL`
(PASS только при 0 MAJOR), ПОСЛЕДНЯЯ строка — `S11_R6_REVIEW_R1_DONE` (и в stdout:
`VERDICT: …` и `S11_R6_REVIEW_R1_DONE`).

Лимит — 30 минут. Не меняй код/ТЗ/артефакт/стор.
