# Ревью АРТЕФАКТА STRAYED C1 (E-36: D2-медианы на sentinel-маске)

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
Время-бокс: ~25 мин. Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу).

## Объект
- Артефакт: /home/survivor/work/prism/results/exp36_sentinel_medians.json
  (сначала `sha256sum` — в шапку; gitignored: results/*.json)
- Скрипт: /home/survivor/work/prism/experiments/_audit_checks/c1_sentinel_medians.py
  (sha256 — сверить с meta.script_sha256)
- Сводка: /home/survivor/work/prism/docs/dynamic/STRAYED_C1_RESULT.md (маркер C1_DONE в конце?)
- Лог: /tmp/exp36_sentinel_medians_r1.log (trackio run + RUN_PROVENANCE + C1_DONE; RUN_RC=0)
- Старый артефакт (кросс-сверка): /home/survivor/work/prism/results/exp36_gauge_anatomy.json
  (gitignored)

## Канон (сверить дословно)
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C1.md (v1.2; R1 REVISE → R2 PASS;
  ревью: docs/dynamic/TZ_STRAYED_C1_REVIEW.md, TZ_STRAYED_C1_REVIEW_R2.md)
- Runbook C1: /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md (блок C1:
  «D2-медианы на согласованной популяции; поля model/layer/mask/median/iqr/n/u1_stability/seed/script_sha»)
- Карточка E-36: /home/survivor/work/prism/docs/strayed_experiments.md (блок E-36;
  old_card_ref в TZ §7: d2_profile L6 0.649, L12 0.771, L18 0.808, L22 0.518, L23 0.744)
- Канон E-34 (sentinel): /home/survivor/work/prism/docs/ref-exp.md:345
  («Sentinel: 50.7% позиций (2077/4096, одинаково по слоях — raw sum не зависит от слоя)»)
- Правила: /home/survivor/work/prism/AGENTS.md (p.6 интерпретационный гейт, p.10 машина)

## Что проверить (таблица 1..N, по строке: № | пункт | статус | что пересчитал/нашёл)
1. **Провенанс**: meta.script_sha256 = sha256 реального скрипта; sources = 5 jcache +
   старый артефакт; git_head существует; started_at/finished_at/status=ok;
   machine = exp36_sentinel_medians r1; model = Qwen/Qwen3.5-0.8B; D/K/S (128/1024/128);
   sentinel_rule = «P128_RAW.sum < 0.5 (E-33r)»; perturbation = «1e-6·N(0,1), default_rng(0),
   порядок (L,dom,doc,t)». Trackio: в логе есть `Created new run` для
   exp36_sentinel_medians_r1 + RUN_PROVENANCE (status ok, rc 0, script_sha = sha256 скрипта).
2. **Sentinel-маска**: sentinel_frac = 0.507080 (2077/4096) для ВСЕХ 5 слоёв
   (артефакт; канон E-34: 2077/4096, «одинаково по слоям» — сверь);
   per слой: all.n = 4096, non_sentinel.n = 2019, sentinel_only.n = 2077;
   partition полный/непересекающийся (2019 + 2077 = 4096) — пересчитать для всех слоёв.
3. **Кросс-сверка** (meta.crosscheck_old): n_pos_compared = 4096/слой;
   max_abs_diff_d2_pos — сверить с логи (per-слой print); max_abs_diff_d2_median /
   max_abs_diff_d5_median per L — все < 0.01 (TZ §5: > 0.01 = STOP); значения
   согласуются с лог-строками (если есть).
4. **Метрики per (слой, популяция)**: d2_u1 {median, iqr, n} — n = 4096/2019/2077;
   iqr = q75 − q25 (пересчитать для 2-3 выбранных записей по лог-строкам/сводке);
   d2_profile = 8 медиан; d5_abs_beta; u1_stability {n, n_stable, frac_stable,
   min_abs_cos, smin_s1_median, n_svd_fail, n_low_sigma1} — n_svd_fail/n_low_sigma1 = 0
   (по логам; если ≠ 0 — проверить ветку TZ §4(а)); min_abs_cos = null ДОПУСТИМ только
   при пустом множестве (n_stable по нулевым cos-парам); frac_stable ∈ [0,1].
5. **Вердикт**: verdict_u1 ∈ {stable_all, arbitrary_on_sentinel, arbitrary};
   правило TZ §4: stable_all — все (L,pop) стабильны (vector_choice_dependent = false);
   arbitrary_on_sentinel — non_sentinel стабилен ∀L И ≥1 sentinel_only нестабилен;
   arbitrary — non_sentinel нестабилен где-либо. Пересчитать по 15 записям
   (5 слоёв × 3 популяции) vector_choice_dependent/frac_stable; verdict_detail
   {stable, unstable} полный.
6. **Сводка**: таблица (слой × популяция: D2-u1 med [IQR], D5 med, frac_stable,
   min_abs_cos, n_svd_fail) — числа = артефакт (выборочно 5-7 записей);
   «популяция не влияет» — с числом (если verdict = arbitrary_on_sentinel:
   non_sentinel ≈ all?); verdict + правило; old_card_ref (0.649/0.771/0.808/0.518/0.744
   vs d2_u1 медианы all — расхождение зафиксировано: D2/D5 в карточке — old скрипт,
   C1 — fp64; расхождение < 0.01?); trackio (длительность, ok); CJK-clean;
   маркер C1_DONE последней строкой; «канон не тронут».
7. **Интерпретационный гейт (AGENTS p.6)**: вердикт не подогнан (правило пре-рег в TZ §4;
   v1.1-фикс пустой ветки — проверь, что в сводке нет ветки «стабильно на all и
   non_sentinel, ≥1 sentinel_only нестабилен»); полные числа опубликованы (медианы +
   IQR + n); эффект: если sentinel-позиции нестабильны — это ОЖИДАННО (у них J_t
   вырожден) и интерпретация в рамках E-33r/E-36, не новый механизм.
8. **Машина (AGENTS p.10)**: store (jcache-кэши, старый артефакт) — mtime до прогона;
   machine/subrevision в claim; пер-слойные результаты опубликованы независимо от вердикта
   (таблицы полные).
9. **Детерминизм**: seed = 0; perturbation default_rng(0) — порядок (L, dom, doc, t)
   зафиксирован в meta; повторный прогон давал бы те же числа (проверка: нет
   случайных источников в скрипте, кроме default_rng(SEED)).
10. **Канон не тронут**: git status — свои файлы; docs/paper.md, ref-exp.md,
    strayeds — без изменений.

## Критерии
- MAJOR = число ≠ лог/артефакт; провенанс сломан; кросс-сверка > 0.01 (STOP должен был
  сработать); вердикт не соответствует правилу TZ §4; маска ≠ 2077/4096.
- MINOR = текст/край. NIT = косметика. Сомнение → STOP-страница.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/C1_artifact_review.md
Шапка: sha256 артефакта + скрипта, дата.
Таблица 1..10. Секция «Замечания». Строка «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: C1_ARTIFACT_REVIEW_DONE
