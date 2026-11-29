# STRAYED V1 — сверка закрытия (47 записей итерации 2)

**Дата:** 2026-11-29. **Исполнение:** воркер (помощь заказчику; ранбук V1 = «мой заход + помощь воркера»).
Канон-правки paper/ref-exp — домен заказчика (ранбук: «воркер не трогает канон»); строки для
заказчика подготовлены в RESULT-файлах задач. Статусные строки 23 закрытых записей итерации 2
(E-0.1, E-2, E-3, E-8, E-4, E-6, E-13, E-28, E-29, E-34/E-30/E-30b, E-32r.2/E-32r.3/E-32r.3.1,
E-32r.3, E-38c, E-38d, E-36, E-37, E-17, E-18, E-19, E-38g, E-39a, E-39c_pre, E-11a) — дописаны
в `docs/strayed_experiments.md` (24 строки D-плиты — от 2026-11-24/27, не тронуты).

## Команды §9 ТЗ (дословно)

| Команда | Результат |
|---|---|
| `grep -c "Статус (итер. 2)" docs/strayed_experiments.md` | **47** (46 заголовков `###` + E-38e жирная запись; 0 записей без статуса) |
| `tools/gate_all.sh` | **RC=0** (total=33s; G1/G2/G6) |
| CJK-гейт на правленом файле (`grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" docs/strayed_experiments.md`) | **0 совпадений** |
| `tools/artifacts.py verify` | **RC=0** (58 записей, проблем 0) |
| `null_registry.json` | **8 nulls ≥ 6** ✓ |
| Три слоя grep снятых маркеров | см. ниже (23 записи: 12 clean, 11 с pending canon-правок заказчика) |

## Таблица «запись → статус → провенанс» (47 строк)

| Запись | Статус | Провенанс | Дата |
|---|---|---|---|
| E-0.1 | a | машина e01_labels_F3F r1, verdict e01_F3F_labels_assigned · results/e01_labels_F3F.json (F = N1(28) = 0.005804543252657151) | 2026-11-29 |
| E-1 | c | paper.md:495, ref-exp.md:386–400, audit_checks.json:C1 («P0 закрыт» grep: 0) | 2026-11-24 |
| E-2 | b | машина e2_argmin_stability r4, verdict argmin_stable · results/e2_argmin_stability.json (5/5 якорей; cross-check max\|diff\| = 8.94e-08; cross-model — Kaggle) | 2026-11-29 |
| E-3 | b | машина e3_scope_identity r3, verdict scope_identity_learnedW_removed · results/e3_scope_identity.json (random_orthogonal = ортогональный нуль 1.002±0.007; r3 QR sign-fix) | 2026-11-29 |
| E-5 | c | paper.md:495, ref-exp.md:419 (тавтология снята, n_samples по факту) | 2026-11-24 |
| E-8 | b | решение снять «нужен полный ранг» (identity-тавтология; граница-блок ref-exp:445); sweep — Kaggle (ранбук B3) | 2026-11-29 |
| E-4 | a | STOP: фикс. U128-базис — новый 4B forward (cross-model J не кэшированы); спека Kaggle + провенанс (A2, c69fbcc) | 2026-11-29 |
| E-6 | a | машина e6_nulls_power r4 · results/e6_nulls_power.json (null_informative=True, power_count=21; ρ=0.662 [0.247, 0.872]; ρ_excl=0.100 [−0.858, +0.903]) | 2026-11-29 |
| E-6b | c | ref-exp.md:530 («identity стабилен до λ=1» снят) | 2026-11-24 |
| E-9 / E-14 | c | ref-exp.md:647 («share, не absolute» снят) | 2026-11-24 |
| E-10a / E-10b / E-10c | c | ref-exp.md:1143–1156 (top-p = 0.8 — grep: 0) | 2026-11-24 |
| E-13 | c | машина exp13_e38d_null_ci r5 · results/exp13_e38d_null_ci.json (нули r/K + r/D, bootstrap CI per-domain, L23 — контроль) | 2026-11-29 |
| E-11b / E-11c | c | ref-exp.md:1246 («bridge ломается» → «вырождается» на low-prob-хвосте) | 2026-11-27 |
| E-12c | c | paper.md:645, ref-exp.md:1304–1308 (E-12b «KL~15» отозван — баг ppl_orig=3.7e6) | 2026-11-24 |
| E-28 | c | машина e28_e29_angles_nulls r1 · results/e28_e29_angles_nulls.json (G2 FAIL: T_eff 8.3 не воспроизводится; mean_angle L23 = 0.0312) | 2026-11-29 |
| E-29 | c | та же машина e28_e29_angles_nulls r1 (overlap 63.6× нуля; N8: 0.05700038593658974) | 2026-11-29 |
| E-27.5/27.6 | c | ref-exp.md:178 (ρ по 6 слоям — пересказ, не свидетельство) | 2026-11-27 |
| E-34 / E-30 / E-30b | a | машина e30_pr_abs r3, verdict pr_abs_recalculated · results/e30_pr_abs_recalc.json (PR_abs L22 = 4.966 — «топ-моды» не меняется) | 2026-11-29 |
| E-32r.2 / E-32r.3 / E-32r.3.1 | a | машина hc3_sandwich v2 · results/exp32r_hc3_v2.json (B_old 0/6 WITHDRAWN, B_hc3 5/6, B_cluster 4/6; L23 HC3 p=0.0129 vs cluster p=0.0806) | 2026-11-29 |
| E-32r.3 | c | машина exp32r3_quad_frac_recalc r2 · results/exp32r3_quad_frac_recalc.json (quad_frac при ε=15%, Фробениус; нуль E[arccos] = π/2 = 1.571, 1.556 отозвана) | 2026-11-29 |
| E-31 | c | ref-exp.md:809–819, results/exp31_correlation_function.json (пики сняты, τ не определена) | 2026-11-27 |
| E-31 (Q4) | c | ref-exp.md:369–372 (C_F(32)=0.195…0.994, sentinel 50.7% позиций) | 2026-11-27 |
| E-38c | a | машина exp38c_gate_v2 r2, verdict gate_v2_recalculated · results/exp38c_gate_v2.json (scale-зависимость: local-гейт 0.45–0.93 > q01 N4_local 0.0888 на 6/6) | 2026-11-29 |
| E-38d | c | машина exp13_e38d_null_ci r5 (shared с E-13): отчёт по всем r с CI вместо порога 0.3 | 2026-11-29 |
| E-38h / E-38i | c | paper больше не цитирует тег; дрейф 0.355→1.152 — нижняя оценка | 2026-11-27 |
| E-39d/E-39m | c | verdict не в paper:606 / не в ref-exp; «только rank-permutation» grep: 0 | 2026-11-27 |
| E-36 | c | results/exp36_sentinel_medians.json (D2/D5 на согласованной популяции; verdict u1 = stable_all 15/15) | 2026-11-29 |
| E-37 | c | машина exp37_basis_coverage r1 (basis = U128-freq + coverage 34.5%; битый указатель починен; два B-артефакта force-added) | 2026-11-29 |
| E-17 | b | машина exp17_fd_gate_v2 r4 · results/exp17_fd_gate_v2.json (FD: центральная 1e-2, rel = 2.229e-04 → PASS; FATAL→WARN; карточка ref-exp — заводит заказчик, ранбук B4) | 2026-11-29 |
| E-18 | b | status = incomplete; degenerate_check (bridge=0/kl=0, len(shared)=1, пара 4_3); из контролей — решение исключить (paper:84 — заказчик, RESULT B5); baseline exp16 0.5999650210142136 | 2026-11-29 |
| E-19 | b | машина exp19_provenance r1 · results/exp19_provenance.json (продюсер 72a50df; gate pass Δ=1.77e-05; 0.75 → fail (0.7543); перезапуск Kaggle TPU) | 2026-11-29 |
| E-24 | b | experiments/e21_30/exp24_pilot_cache.py:1–5 (STATUS: stub в шапке; идея → § Идеи F24) | 2026-11-27 |
| E-32-tail | c | ref-exp.md, results/exp32tail_hessian_modes.json (off² 0.697/0.914 vs 0.030/0.030 — базис-зависимо) | 2026-11-27 |
| E-33r | b | ref-exp.md:948, results/exp33r_fixp_L23.json (механизм переписан; p0-зависимость не публикуется; Δ_fixP = 0.152) | 2026-11-27 |
| E-38b | c | ref-exp.md:1025–1043 («3–29×» — артефакт, снят) | 2026-11-27 |
| E-38g | a | машина exp38g_null_recalc r2 · results/exp38g_null_recalc.json (μ−3σ = 0.088041; наблюдённое 0.0596 ниже порога, z = −10.43 — хвосты антикоррелированы) | 2026-11-29 |
| E-39a | b | машина e39a_identity_note r2 · results/e39a_identity_note.json (54× = тождество ⊥-конструкции; κ′ → κ′_procrustes_selfconsistency; canon ref-exp:1457/1468/3083 — заказчик) | 2026-11-29 |
| E-39b | c | ref-exp.md:1475 (GPTQ vs RTN self-check — grep: 0) | 2026-11-24 |
| E-39c_pre | c | машина exp39c_pre_recalc r2 · results/exp39c_pre_recalc.json (α* ≈ 0.00371/0.00555 — интерполяция сетки; kl_monotone_on_grid = false; canon ref-exp:1509/1521 — заказчик) | 2026-11-29 |
| E-39f | c | ref-exp.md, results/exp39f_ppl_share_recalc.json (71.1%; знакопеременность PPL-долей) | 2026-11-27 |
| E-39m | b | ref-exp.md, results/exp39m/exp39m_flat_ptq_train.json (калибровочный Гессиан — в Ограничениях) | 2026-11-27 |
| E-39j | c | ref-exp.md («f_sent инвариантна к слою» → тавтология кэша; grep «инвариантна к слою»: 0) | 2026-11-27 |
| E-39-suppl | c | ref-exp.md, results/exp39_supp_three_objects.json (колонки подписаны по агрегатам) | 2026-11-27 |
| E-46 | c | ref-exp.md (лестница лагов: 100% немонотонны; leaf_perm диагностика) | 2026-11-27 |
| E-11a | c | машина exp11a_rank_recalc r2 · results/exp11a_rank_recalc.json (rank J^(p) = 32, 12/12; вывод 2 — решение снять; canon ref-exp:1227 — заказчик) | 2026-11-29 |
| E-94a–i | c | ref-exp.md:1821 (39/7 по rank_hist; 30 независимых/46 сырых) — **НЕСОГЛАСОВАНО: paper.md:677 ещё со старыми числами 41/5** | 2026-11-27 |
| E-38e | c | М-пиннинг диагностики; проверено — замечаний уровня «нужно что-то сделать» нет | 2026-11-27 |

## Marker grep: три слоя (paper.md, ref-exp.md, карточка)

**Clean (маркер в каноне отсутствует):** verdict_b, «лучшая пара слоёв», «обратная перестановка
восстанавливает», «P0 закрыт», «top-p = 0.8», «на уровне random», «только rank-permutation»,
«инвариантна к слою», «ε=5 %», «форма матрицы», «сферная гипотеза».

**Pending — канон-правки заказчика (строки подготовлены в RESULT-файлах задач):**

| Запись | Маркер (ещё в каноне) | Место | Что правит заказчик |
|---|---|---|---|
| E-94a–i | «46 флипов ранга — ранга 2 (41) или 3 (5)» | paper.md:677 | заменить на 39/7 + «30 независимых (16 Q1 + 14 Q2), 46 сырых» (ref-exp:1821/3103 уже исправлены; paper не догнал) |
| E-3 | «learned W» (3×) | ref-exp:390/402/403 | снять выводы 2/3 и цель (RESULT B2, строки 1–3) |
| E-8 | «Нужен полный ранг» | ref-exp:443 (Вывод) | снять (граница-блок :445 уже стоит); paper:1 — контекст проверить |
| E-6 | «не коррелирует (E-6, ρ = −0.09), монотонность по глубине (E-2, E-13) и сходимость по K ≥ 32» | ref-exp:560 | переписать под null_informative=True (power_count=21) + «нет мощности» (n=5) |
| E-13 | «(универсально)» | ref-exp:644 | L23-строка → контроль (нули r/K, r/D в C8) |
| E-32r.2 | «(B) position-dependent ПЕРЕСМОТРЕНО… принят на L6/L12/L18» + «прежнее «OLS α незначим» — артефакт HC3-SE» | ref-exp:847/871 | обновить под hc3_sandwich v2 (B_hc3 5/6, B_cluster 4/6; L23 — артефакт кластеризации) |
| E-38g | «Вердикт: at_random, lens_validity_suspect» | ref-exp:1108 | → «overlap ниже случайного (μ−3σ = 0.088; 0.0596, z = −10.43) — хвосты антикоррелированы» (не disjoint) |
| E-39a | «flattening 54×» (3×) | ref-exp:1457/1468/3083 | снять 54× из headline; κ′ → κ′_procrustes_selfconsistency (RESULT B7, строки 1–3) |
| E-39c_pre | α-sweep / «не спасает» | ref-exp:1509/1521 | «KL-safe = (0, α*), α* ≈ 0.00371/0.00555 не измерено сеткой»; монотонность нарушена 0.9→1.0 |
| E-11a | «KL(dr4) = KL(dr32) bitwise» | ref-exp:1227 | → «rank J^(p) = 32 (K=32); 171/324 расхождений, max|Δ| = 0.0821» |
| E-18 | «logit-KD-контроль подтверждает» | paper.md:84 (+ :81/:88 «Exp 17–19») | убрать/ослабить; E-18 = incomplete (RESULT B5, строки 1–2) |
| E-17 | (карточки E-17 в ref-exp нет) | ref-exp | заводит заказчик (ранбук B4); реестр ref-exp:3153 «P2 валидирован» — пометить FD-гейт (central 1e-2, PASS) |
| E-19 | эталон 0.75 | E-19-карточка | эталон 0.5999650210142136 (exp16 step-0); 0.75 = финал exp16 v1 (баг); продюсер 72a50df; gate pass |

**Легитимные хиты (не дефект):** «топ-моды» (paper:1, ref-exp:7 — вердикт E-30 не меняется,
поменялась метрика); «универсаль» ref-exp:3142/3172 («не установлена» / «под вопросом» — уже
поправленный текст); «GPTQ vs RTN» ref-exp:1477 (цитата снятой фразы в контексте «фраза снята —
гейт от неё не зависит»); «0.75» (23 хита — разные контексты; дефектный — только E-19-карточка).

## Несоответствия (наблюдения, не блокеры)

1. **Bуквы в старых строках vs TZ-триаж:** E-24/E-33r/E-39m — строки помечены `b`, в TZ-таблице
   `(c)` (D10/D11/M-3). Статус-строки D-плиты писались до TZ-триажа (1b4fba7); буквы не
   пересматривались. Для 23 новых строк буквы = TZ-триаж (a=7, b=7, c=9; TZ-счёт: a=7, b=7, c=32).
2. **E-31 дубль:** две карточки `### E-31` (Q4 и Q2) — обе со статусами (c/c), допустимо.
3. **E-94a–i:** paper.md:677 не синхронизирован с ref-exp:1821 (41/5 vs 39/7) — единственная
   запись D-плиты с несостоявшимся канон-правком (в 1b4fba7 правились ref-exp, paper — нет).

## Вердикт V1

- **47/47 записей имеют статусную строку** (счёт 47, gate_all RC=0, CJK 0, artifacts verify RC=0,
  null_registry 8≥6) — принятие §9.1(1–2, 4–6) пройдено.
- §9.1(3) (маркеры grep-аемы во всех трёх слоях): **12/23 новых записей — green**; 11 записей +
  E-94a–i — pending канон-правок заказчика (список выше, строки подготовлены в RESULT-файлах).
  После правок заказчика — повторить grep (команды в таблице pending).
- Kaggle-волны (B2/E-3, B3/E-8, B6/E-19, A2/E-4) — решение заказчика; статусы отражают
  not_done/STOP/Kaggle.

V1_DONE
