# Rевью ПРЕРЕГА T0.8 (AT0_8, r1) — максимально строгое, точка в точку

Ты — независимый ревьюер ПРЕ-РЕГИСТРАЦИИ клетки T0.8 (AT0_8) блока T0. Цель: найти ВСЕ
ошибки ДО прогона. НЕ доверяй тексту пре-рега — сверяй каждое число с артефактами.
Стиль: сверяй арифметику числами, не поддакивай; каждый пункт — где/что/почему/чинить/
серьёзность (БЛОКЕР|ПРАВКА|КОСМЕТИКА).

## Входы (читать)
1. `/home/survivor/work/prism/docs/AT0_8_prereg.md` — ОБЪЕКТ РЕВЬЮ (r1).
2. `/home/survivor/work/prism/docs/dynamic/orch/AT0_8_scope.md` — scope-факты (supervisor).
3. `/home/survivor/work/prism/results/AT0/store/1af1e9f3c1f14ba8.json` — T0.1 store:
   `per_doc` (96 доков: layers/23/{h_raw,du_unit,v_tangent}/{mean,median} — поля rho, rho_Tk,
   f_dc, r, N, K, D) + `prereg/4_plateau_vs_fDC/v_tangent` (анкор P4: est_median, ci_median,
   null_block2, n_docs=51, pool).
4. `/home/survivor/work/prism/results/AT0/AT0_3_AREA.json` — T0.3 frozen:
   `results.period_structure` (per_doc: loopy 41 {30 с p, 11 без p}, clean 53, remainder 2;
   detection_rule; detector_null_calibration).
5. `/home/survivor/work/prism/prism/field.py` — vpath/acf_moments/f_dc/rho_t (канон).
6. `/home/survivor/work/prism/experiments/at0/AT0_1_accounting.py` — p4_plateau (~стр 487–600),
   _perm_stat/null_permutations (~стр 423–470), load_source (~163), K_ALPHABET, NNULL=199.
7. `/home/survivor/work/prism/experiments/at0/AT0_3_area.py` — detect_period (~405),
   concentration_test (~435), load_data/build_objects (~159–180).
8. `/home/survivor/work/prism/docs/TZ_add_0-3.md` — гейты G1–G16 (§0), §1 (T0), T0.1–T0.7
   (стр ~301–700) — прецеденты дизайна клеток T0.
9. `/home/survivor/work/prism/docs/paper.md` §6 — п. 23 (two-null правило для operator-derived;
   для чистого data-функционала — content-matched null обязателен, operator-null неприменим).
10. `/home/survivor/work/prism/docs/MARKERS.md` — M4 plateau (конвенции окон), M2 null'ы.

## Проверки (минимум)
A. **Анкоры G1–G6 верифицируемы**: пересчитай из артефактов: (1) P4-пул = 51 док —
   восстанови множество {nondegen ∩ K=96 на 3 объектах} из store per_doc (degen — не в
   store: используй scope-факт degen=loopy(41)+remainder(2), но ПРОВЕРЬ согласованность:
   store per_doc не хранит degen — это допустимо? Анкор G1 должен работать БЕЗ degen-флага
   (через store-поля) — так ли в пре-реге?; (2) est_median/ci_median/null E/p_perm/n_docs —
   точно из store; (3) T0.3 p-map: 30 detected, p_values 7..32 — из AT0_3_AREA.json.
B. **Estimand'ы однозначны**: peak3 (что если 2p>96 или 3p>96? p≥33 → {p,2p} или только {p}?
   формула {p,2p,3p}∩[9,96] — корректна?), frac_narrow (S_doc ≤ 0 → None: а если peak3 < 0
   при S_doc > 0? знаковое деление — ок?), R_acf (k*=1..8? k*∈[9,96] по пре-регу — ок;
   но p_vt может быть 2..8 — R_acf(p_vt) при p_vt < 9: rho_Tk определён — ок?),
   k* при равенстве (argmax — первый?).
C. **Партиция вердиктов (a)/(b)/(c)**: найди щели — комбинации, которые НИ ОДИН вердикт
   не покрывает (прецедент AT3 F1: CI [−0.07,−0.01] не ни a ни b ни c). Проверь граничные
   случаи: arm A значим, frac_A=0.49 (между 0.25 и 0.5), arm B незначим — какой вердикт?
   arm A незначим, arm B значим с frac_B ≥ 0.5 — какой вердикт?
D. **Null'ы**: dir-matched при unit-нормах (все строки V — unit'ны) = iid сферы — это
   содержательный нуль по п.23? (нормы/маргиналы сохранены, направления рандом) — обоснование
   в пре-реге достаточное? pair-block вторичный — достаточно? B=199: min p = 1/200 —
   согласовано с T0.1 (NNULL=199, family-wise α/6=0.00833)? Здесь 4 per-doc p-value-канала
   (p_det, p_peak, p_S, p_R) — мультипликativity не заявлена — достаточно объявления?
E. **Одинаковая статистика на обеих сторонах сравнения** (AGENTS чек-лист п.1): per-doc
   S_doc реального vs S_null — один и тот же функционал? peak3_obs vs peak3_null — на
   ОДНОМ p (p_vt) — ок? det_rate реальный vs false-detection rate — оба через detect_period
   на rho (T-норм)? f_dc у суррогатов ≈ 0 — формула S_null = mean rho_Tk − f_dc_null —
   та же формула — ок?
F. **Пулы**: arm A 30 (loopy-detected) — все N_vt=383 (scope)? arm B 51 — все K=96
   (scope)? disjoint — да (degen vs nondegen). sorted(81) — порядок зафиксирован?
   doc_idx в сидах — от 0? (2026 + doc_idx·1009 + s; T0.6: seed = 2026+doc_idx·1009+s —
   совпадает ли с конвенцией T0.6/T0.7 — проверь по AT0_6/AT0_7 коду если доступно.)
G. **G10**: три исхода достижимы? Есть ли исход «arm A значим И arm B значим, но
   frac_narrow_B < 0.5 и ≥ 0.25» — какой вердикт? (щель в (b)?)
H. **Цены/границы**: ~1–3 мин CPU — реалистично (81 полный ACF O(N²D) ≈ 30 с; суррогаты
   band-ACF)? trackio имя at0_8_vtanp_r1 — ок? results/*.json gitignored — sha в отчёте —
   конвенция AT2/AT3 соблюдена?
I. **MARKERS.md**: новые метрики peak3/frac_narrow/R_acf/p_vt — запись в MARKERS.md
   обязательна (гейт: «имя метрики без записи = анализ невалиден») — пре-рег НЕ содержит
   пункт о записи в MARKERS — БЛОКЕР или ПРАВКА? (M4 plateau уже есть — S_doc под неё?
   проверь M4.)

## Формат результата
Файл `/home/survivor/work/prism/docs/AT0_8_review_r1.md` (пиши инкрементально — перезаписывай
файл после каждого раздела; молчаливая смерть с RC=0 уже съедала работу):
```
# Ревью пре-рега T0.8 (AT0_8 r1)
## Вердикт: PASS | REVISE | FAIL
## Пункты (нумерация F1, F2, …):
F1. [БЛОКЕР|ПРАВКА|КОСМЕТИКА] <место: пре-рег §X>
   что: ...
   почему ошибка (с вычислением/цитатой): ...
   чинить: ...
## Числовые сверки (таблица: объект, пре-рег, артефакт, совпадает?)
## NOTES (сомнения → STOP-записи)
AT0_8_PREREG_REVIEW_DONE
```
Финальная строка файла И финальная строка твоего вывода: AT0_8_PREREG_REVIEW_DONE.
Бюджет: до ~25 tool-вызовов. Чужие файлы НЕ менять (только ревью-файл). Python:
/opt/miniconda3/bin/python (read-only скрипты в /tmp). Кэши/npz read-only.
Критерий STOP: сомнение, которое не разрешается чтением входов → STOP + запись в NOTES
(не додумывай).
