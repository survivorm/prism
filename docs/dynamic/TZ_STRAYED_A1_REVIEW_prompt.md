# TZ-ревью: STRAYED A1

Ты — внешний ревьюер pre-рег (TZ) эксперимента STRAYED A1 (prism,
/home/survivor/work/prism). Читаешь ТОЛЬКО файлы ниже; НЕТ доступа к
.trackio, git log, /data, /tmp. Лимит — 12 минут.

## Файлы
1. docs/dynamic/TZ_STRAYED_A1.md — проверяемый TZ (draft v1.0).
2. docs/dynamic/STRAYED_RUNBOOK.md — §A1 (спека) + §0 (жёсткие правила).
3. docs/ref-exp.md — ТОЛЬКО разделы «### E-0.1» и «### E-27.5/27.6».
4. results/_audit_checks/null_registry.json — N1 (+ N2 для контраста).
5. results/exp01_coherence_v6.pinned.json и .unpinned.json — сверка
   чисел TZ §1.3/§1.4 (C_b, C_a, cos_p_mean, verdict_b, pool_fp).
6. experiments/e01_10/exp01_coherence.py — строки ~30-50 (докстринг),
   ~245-275 (PK/producer), ~480-510 (v6-verdict); сверка TZ §1.5/§1.6.

## Чек-лист
1. **Цифры TZ §1 vs источники**: F(28) = 0.005804543252657151 (N1),
   3F, ratio 5.3837..., C_b/C_a pinned и unpinned (все 16 значений),
   cos_p_mean = 0.18980849519118692, verdict_b (ORTH/ORTH/WEAK/WEAK),
   pool_fp e36a3157767d555f — найдены в источниках.
2. **Выбор F(r_eff = 28)**: обоснован (середина [24.4, 31.6]; сходимость с
   приёмкой 0.17/3.4/20/17)? Не circular?
3. **Метки (правило E-27.5/27.6)**: <F / [F,3F] / >=3F — совпадает с
   формулировкой в ref-exp.md («C < F — ORTHOGONAL, F ≤ C < 3F — WEAK,
   C ≥ 3F — COHERENT»)?
4. **Гейты (§3)**: G1 (приёмка ±0.05), G2 (1/√D не пол), G3
   (scalar_broadcast + продюсер) — воспроизводимы, не circular, FAIL-
   ветка есть.
5. **Докстринг-расхождение (§1.5)**: цитаты соответствуют файлу
   exp01_coherence.py? Действительно ли докстринг L40-41 ≠ код L489-498?
6. **cos_p продюсер (§1.6)**: действительно ли L269 `p = softmax(f
   ["logits"][-(pos+1)])` (последний слой) и PK не зависит от l? Вывод
   «scalar_broadcast, per-position величина» логичен?
7. **Scope vs runbook §A1**: все 4 шага + артефакт + приёмка покрыты?
   «4 слоя × 2 канала × 2 ряда меток» — согласуется с форматом §4?
8. **Правила (§5) и чек-лист (§6)**: полный порядок (TZ-ревью → ответка →
   скрипт+самоаудит → смоук → run_one.sh → само-ревью → артефакт-ревью →
   коммит)?

## Формат
Файл: docs/dynamic/TZ_STRAYED_A1_REVIEW.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-8: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: TZ_STRAYED_A1_REVIEW_DONE

Маркер — в конце вывода И в файле.
