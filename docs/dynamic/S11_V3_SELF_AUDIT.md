# S11 v3 r3 — само-аудит кода (ДО запуска, AGENTS 10 пунктов)

**Код:** `experiments/s11/s11_v3_influence.py` (sha256_16 — в логах запуска),
`experiments/s11/s11_pool_structure.py`, `experiments/_audit_checks/s11_v3_reanalyze.py`,
`experiments/_audit_checks/s11_v3_units.py`.
**Дата:** 02.12.2026. **Статус:** юниты + негативные тесты зелёные (`S11_V3_UNITS_DONE`),
смоук реального torch-пути пройден (1 док × 1 t × 2 d: 8 форвардов, 28.5 с, G1/G3 ok,
все руки посчитаны, JSON-сериализация ок).

## 1. Одинаковая статистика на обеих сторонах сравнения
- Δ_{doc,d} = median_t(inf_high) − median_t(inf_low) — обе руки на **одном и том же** (doc, t, d):
  тот же `j`, тот же `ce0` (один base-forward на (doc,t), переиспользуется для всех 6 d и всех
  рук) — `s11_v3_influence.py: measure_doc`.
- Идентичность повторного forward: `identity_dev = |ce0 − ce0'|` — **битовый assert** (G1/G3,
  одна N0-проверка закрывает оба гейта — ТЗ §6, NEW-MINOR-11 R3). Негативный тест:
  отравленный N0 (+1e-7) → RuntimeError «G1/G3» (юнит `G1 negative test` пройден).
- Формула `inf_j = ce0 − cej` — один ce0 на всех руках (main/N2/N3/IDREM) — нет расхождения
  «основание» между руками.

## 2. Ветки и guard'ы
- `no_bucket_substitute` (jp is None → append + continue, руки не считаются): guard протестирован
  юнитом (`no_bucket_substitute (unique B1)` → None; `substitute B1 works`).
- N3-ветки: `infeasible` / `noop_swap` (ids[k] == ids[j]) / normal — выбор k покрыт юнитами
  (`swap_k nearest right/left`); noopSwap даёт inf_n3 = 0.0 + флаг (код `measure_doc`).
- per-t гейт `t+1 >= T` → SystemExit (ТЗ §1): тривиальная ветка, проверена кодом; в пуле все
  16 доков проходят (T_min = 380, замер `s11_pool_structure.py`, STRUCTURE_OK).
- `G6` в `analyze()`: ветка INSTRUMENT_DEFECT — негативный тест пройден
  (`G6 negative test (no decay)` → INSTRUMENT_DEFECT).
- `mc_mde_global`: guard `sd_pooled == 0` → (0.0, 0.0, []) (нулевая дисперсия) — покрыт
  синтетикой NO (Δ ≡ 0) без падения.

## 3. Каскад фиксов
- Смена определения `sd_pooled` (R4 NEW-MINOR-6: 9 клеток для MC, 11 — дескриптор): потребители
  — MC-сетка (`mc_mde_global`), пилот-публикация (добавлено `sd_pooled_pilot_desc`), fallback
  для d ∈ {1,2} — все три места обновлены в одном коммите-правке.
- `pick_substitute`/`pick_swap_k`/`pick_n2` → Optional (None): потребители — `measure_doc`
  (все три ветки обрабатывают None: continue / infeasible / rejection-loop).
- Смена G6 с «строго» на «отношение ≥ 3» (R3): один consumer (`analyze`), формула `3.0 * med_abs`
  — проверена юнитом.
- Перенос G6 из драйвера в `analyze()` (чтобы reanalyze шёл тем же кодом): драйвер читает
  `result["g6_decay_ok"]` — единственный consumer обновлён.

## 4. json.dump: numpy-типы / NaN
- Все float-поля измерений — явные `float(...)`-касты в `measure_doc` (inf_main/idrem/n2/n3,
  inf_bag, ce0, kl_*); `int(...)` для id'ов.
- `analyze`: `float(np.median(...))`, `float(np.std(...))`, `float(np.mean(...))` везде;
  `S_obs`/`p_global`/`rho_decay` — `float(...)`.
- NaN-пути исключены: `r_d` — guard `med_abs[d] > 0`; `sd`/`mde_80` — guard `len >= 2`;
  `p_bag` — знаменатель `t+1+0.5·V_t > 0` всегда; `m_unit` в MC — guard `> 0 else 1.0`.
- Дамп — `tools/artifact_io.dump_json_atomic(allow_nan=False)` (атомарно, NaN падает).
- Смоук: `json.dumps(res, allow_nan=False)` и `json.dumps(meas, allow_nan=False)` — ок.

## 5. Долгие прогоны
- Пилот/основной запускаются **только** `setsid nohup ./run_one.sh s11_v3_{pilot,main} <cmd> &`
  (flock = BUSY; BUSY — читать лог, не перезапускать; watchdog /tmp/prism_watch.log;
  память ≥ 10G до лонча — проверить перед P3/P4).
- trackio: `finally`-завершение (`trackio_finish` в `finally`-контексте main): статус crash при
  исключении, ok при успехе (AGENTS trackio-правило 2).

## 6. Калибровки/контроли читаются первыми
- Порядок в `measure_doc`: base-forward → N0 (G1/G3) → руки. N0-проверка — **до** любой
  подмены; провал → RuntimeError до записи чего-либо в meas.
- G6 (decay) — в пилоте (ранний abort, ТЗ §8) и на основном; `G6 negative test` пройден.
- Null-контроль N1 — **дескриптор** с оговоркой вырождения (1/180, ТЗ §2): не гейт,
  не «подтверждение» — публикация факта.
- Effect-size гейт к «значимо»: YES требует `p_global < 0.05` И `|r_d| ≥ 0.1` (effect floor)
  И убывание — «значимо ⇒ механизм» без effect-size не выносится.

## 7. Числа артефакта vs код
- Замороженные константы — в начале файла (`SEED`, `SEED_MC`, `B_MC`, `K_FLOOR`, `TGRID`,
  `DGRID`, `POOL_SHA`, `NPAIR_MAIN`, `COEF_FROZEN`, `MAIN_DOCS`, `PILOT_DOCS`) — совпадают с
  ТЗ r3 (проверка: coef-assert в `coef_mde`, NPAIR_MAIN-assert в драйвере, POOL_SHA-assert
  в `load_pool`).
- Правки после старта прогона запрещены: константы не читаются из env; run_one.sh гоняет файл
  как есть; sha256_16 скрипта пишется в trackio-config (`script_sha`) при старте.
- TZ-штампы (G7) — **до загрузки модели** (`run()`), финальная проверка — перед claim;
  reanalyze пересверяет tz_sha256 независимо.

## 8. Ревью — только как файл на диске
- TZ-ревью: R1–R4 на диске с VERDICT и маркерами
  (`docs/dynamic/TZ_S11_r3_REVIEW_R{1,2,3,4}.md`), R5 — в работе (маркер `TZ_R5_REVIEW_DONE`).
- Код-ревью (P2): внешний ревью-луп по коду — **после** PASS TЗ, до P3 (план:
  `docs/dynamic/S11_V3_CODE_REVIEW_r1.md` + субагент).

## 9. «Мелочи» в новом коде
- Вычищено в том же цикле: dead-код `main_units` (анализ), неиспользуемые импорты
  (`combinations`, `comb`), мёртвая константа `m_ref` в MC.
- Мёртвые параметры: `mc_mde_global` — все аргументы используются (sd_d, m_d, main_units,
  docs_list, B, seed); `analyze` — `mc_units` используется только в пилот-ветке (объявлено
  docstring'ом; для main передаётся None и не читается).
- `AutoTokenizerSafe` — обёртка для обоих репо (gpt2/smol) — используется в драйвере.

## 10. Машина и вердикт
- `machine: s11_v3_influence`, `machine_subrevision: r3` — в claim (полевой план §7.3 ТЗ) и в
  trackio-config (`revision`).
- Вердикт пересчитывается disk-only: `s11_v3_reanalyze.py` — из `profiles.json` **без модели**,
  битовое совпадение (p_global, S, med_delta, ρ/p, verdict, n_pair, med_abs, r_d, wilcoxon,
  mde_80) + независимая пересверка `tz_sha256` + md5 лога → `s11_v3_reanalyze.json`.
- Все опубликованные числа — из профилей/claims (артефакты на диске); «числа из прозы» —
  только замеры 02.12 в ТЗ (каждый с указанием пула/рецепта; воспроизведены ревюерами R1–R4).

## Смоук (факт)
- 1 док (7) × t=128 × d ∈ {1, 8}: 8 форвардов, 28.5 с (≈3.6 с/forward — в зондовом rate
  3.5–6.6 с); ce0 = 0.235150; `identity_dev = 0.0` (G1/G3); все руки посчитаны
  (d=1: inf_main=−7.38491 high/resid=1/cnt=6(B3); d=8: inf_main=+0.02563 low);
  analyze-пайплайн на суженной сетке — работает (G6 INSTRUMENT_DEFECT на вырожденном
  синтетике — корректно).
- Юниты: 40+ проверок, `S11_V3_UNITS_DONE` (последний запуск 02.12).

**Вывод:** код готов к пилоту (P3) после PASS R5 и внешнего код-ревью.

S11_V3_SELF_AUDIT_DONE
