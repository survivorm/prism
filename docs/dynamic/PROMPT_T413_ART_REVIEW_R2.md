# PROMPT: T4.1-3 артефакт — ревью R2 (headless, obleth/ngenix-llm:low)

Ты — независимый ревьюер артефакта эксперимента (disk-only, CPU, без GPU).
Задача: **results/e64/T4_1_FILTER_NULL_COS.json** (sha256[:16] = `bf926a33b4391e83`,
2.85 MB) + лог `/home/survivor/work/prism/logs/e64/t4_1_filter_null_cos.log` +
`/tmp/t413.log` (stdout, маркер T4_1_FILTER_NULL_COS_DONE + RUN_RC=0) против ТЗ
`docs/TZ_add_4-8.md` v1.6-2 (§4.5 «T4.1-3» + Erratum v1.6-2 (a)-(e)) и машины
`experiments/t4/t4_1_filter_null_cos.py` (закоммичен в 4894bf0,
sha256[:16] = `2b9793dcb88963a2`).

## ШАГ 0 (первым действием)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_T413_ART_REVIEW_R2.md`

## Факты (не перепроверяй то, что уже измерено — но ПРОВЕРЬ выборочные)
- Полный прогон: 64 дока × W∈{4,16} × k=1..24, B=200 Фурье-суррогатов на док,
  wall 4318.1 с (meta.started_at + wall_s == finished_at точно), RUN_RC=0.
- G8′ worst = 2.362e-16 (tol 1e-12) — то же значение, что T4.1-2 (та же машина счёта
  на тех же данных — ожидается).
- **paired-null check (M1 R1-ревью, расширен на все 64 дока): max|Δ| dot-null
  агрегатов vs T4_1_FILTER_NULL.json = 0.000e+00 на 3072 комбинациях
  (64 дока × W{4,16} × k=1..24, поля mean/std/p05/p95)** — бит-идентичность
  суррогатов с T4.1-2 на ВСЕМ пуле (не spot-check).
- Self-test (a)-(h) PASS (см. лог). (a) A5-headline якорь −0.460602/0.535472
  (|Δ| = 1.74e-07/2.44e-07 = округление константы до 6 знаков), round-репликация
  A5-style −0.4607/0.5355 точно; (h) C_cos known-answer max rel dev 3.775e-15.
- Пинов 7/7 (NPZ, NPZ_meta, t25, A5_script, A5_lib, A5_artifact, T412_artifact).

## Числа headline (ok-пул 36, W16) из артефакта — для проверки интерпретации
- K1 (k=1): real = −0.460602, null_mean = −0.477904, null_std = 0.000953,
  [p05,p95] = [−0.479551, −0.476331], ratio = 0.9638, z = +18.16.
- K2 (k=16): real = 0.535472, null_mean = 0.559762, [p05,p95] = [0.557802, 0.561953],
  ratio = 0.9566, z = −18.07.
- K2_smooth_dip (k=16, smooth-канал): real = −0.471688, null_mean = −0.483575,
  ratio = 0.9754, z = +15.74.
- K3 (median k=9..24): real 0.097222 vs null_median_per_b_mean 0.107805 (дескриптор).
- velik (a): |cross(k=1)| = 0.460602 > max(|smooth| 0.382921, |resid| 0.004255) — «велик
  относительно каналов» ДОСТАТОЧНО.
- **Ни K1, ни K2, ни K2-dip не попадают дословно ни в один пре-регированный исход
  (α)/(β)/(γ)** (проверено: (α) real>p95 И ratio>1.1; (β) real∈[p05,p95] И
  ratio∈[0.9,1.1]; (γ) real<p05 И ratio<0.9 — все false). Причём real ВНЕ
  процентиль-полосы, но ratio ВНИТРИ [0.9,1.1] — AND-критерии совместно
  невыполнимы при узкой полосе (null_std ≈ 0.2% от |null_mean|).

## Твои задания
1. **Внутренняя согласованность артефакта** (независимым кодом): z/ratio в
   _pos_block пересчитай из real/null_mean/null_std; cross_headline_k1_24 vs
   medcos_full − medcos_smooth − medcos_resid; K3 vs median(headline[8:24]);
   per_doc_aggregates и loopy_split пересчитай из per_doc-блоков; нет-финит-скан.
   Расхождение > 1e-9 = MAJOR.
2. **Совпадение real-значений с сырыми данными**: самостоятельно пересчитай
   full-precision ok36 double-median cross(k=1)/cross(k=16)/medcos_smooth(k=16)
   из NPZ (`/data/prism_kernels/exp62/gen_layers_qwen.npz`, ключи `{doc}_L23_u`,
   row-renorm `/max(‖·‖,1e-12)`) + curve_u/dcurve из `experiments/e61_70/exp62_batt_lib.py`
   и `experiments/e61_70/exp64_A5_thread.py` (loopy-функция — из A5-скрипта L28).
   Расхождение > 2e-4 = MAJOR.
3. **Корректность null-уровня headline**: B=200 пул-уровневых реализаций —
   «для b=0..199 двойная медиана ок-пула по b-му суррогату каждого дока».
   Проверь по коду машины (L660-673 main, run_doc L502 seed formula), что это
   именно так, и что b-индекс суррогата не смешан с d-индексом дока.
4. **Спецификация исходов (α)/(β)/(γ) (Erratum v1.6-2 (a))**: подтверди, что
   AND-критерии совместно невыполнимы на measured числах, и сформулируй: это
   дефект спецификации (как «пятый исход» T4.1-2) или измерение? Есть ли
   корректная переформулировка, не меняющая пре-рег? (Напр., primary = ratio,
   percentile — secondary, как в Erratum (a) для T4.1-2.)
5. **Физическое чтение**: |real| системно на 3–4 % МЕНЬШЕ |null_mean| на всех
   трёх ключевых позициях (K1: 0.4606 vs 0.4779; K2: 0.5355 vs 0.5598; dip:
   0.4717 vs 0.4836). Generic-суррогаты дают БОЛЕЕ экстремальный cross, чем
   реальные данные. Это согласуется с исходом (v) T4.1-2 (dot-space: real C(k)
   системно ниже null-медианы, W16 k=1..8)? Проверь направление по знакам
   (K1: real выше null-mean по знаку, но меньше по модулю — не перепутать).
6. **Secondary (loopy-сплит K1, W16)**: loopy 28 (median −0.3446, ratio 0.9861,
   z 4.87) vs non-loopy 36 (median −0.4601, ratio 0.9644, z 10.28) — осмысленно ли
   это как проверка Erratum v1.6-2 (e) «loopy-флаг как ось по-докового эффекта»?
7. **Механика**: meta (machine t4_1-cos-filter-null-r1 / subrevision 1.0,
   git_commit = HEAD момента прогона — допустимо, что это коммит параллельной
   сессии, скрипт pinned по script_sha), pins 7/7 vs disk, trackio-имя
   expT4_1cosnull_r1, interpretation=NOT_INTERPRETED (measurement-only — скрипт
   НЕ должен интерпретировать), multiplicity-нота (3 пре-рег-теста K1/K2/K3),
   surrogate_curves_not_stored + формула регенерации.
8. **Границы ТЗ**: артефакты T4.1-1/T4.1-2/A5 + NPZ + A5-скрипты не менялись
   (git log по ним с 4894bf0).

## Формат ответа
Файл: **docs/dynamic/T413_ART_REVIEW_R2.md** (имя с номером раунда — ОБЯЗАТЕЛЬНО).
- Шапка: что ревьюится (артефакт + sha256[:16] + машина + git_commit), дата.
- `VERDICT: PASS|REVISE|FAIL` в первой трети.
- Замечания MAJOR/MINOR/NIT с явкой на поле/строку и аргументом.
- Финальная строка: `REVIEW_T413_ART_R2_DONE`.
