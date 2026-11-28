# Ревью ТЗ STRAYED S3 (атрибуция моста по строкам, топ-3)

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
Время-бокс: ~25 мин. Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу,
дополняй построчно — если утонешь, работа не потеряется).

## Объект
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S3.md (сначала `sha256sum` — записать в шапку отчёта)

## Контекст (все на диске)
- Runbook (спека S3 — §2): /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md
- TZ и артефакт S1 (формула bridge, uniform arm, популяции, бутстрап-канон):
  /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S1.md,
  /home/survivor/work/prism/results/_audit_checks/s1_self_bridge.json
- TZ и артефакт S1B (verdict weight_path_dead → uniform):
  /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S1B.md,
  /home/survivor/work/prism/results/_audit_checks/s1b_weight_path.json
- TZ, артефакт и ревью S2 (конвенции: machine/machine_subrevision, null_note, trackio,
  stop-ветки, схема артефакта, бутстрап с кратностью r[a]·r[b]):
  /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S2.md,
  /home/survivor/work/prism/results/_audit_checks/s2_snr_gf.json,
  /home/survivor/work/prism/docs/dynamic/S2_artifact_review.md
- Код S1 (референс реализации: `_step0_projector`, `_domain_doc_metrics`, бутстрап,
  crosscheck, стоп-ветки): /home/survivor/work/prism/experiments/_audit_checks/s1_self_bridge.py
- Ноль: /home/survivor/work/prism/results/_audit_checks/null_registry.json (N1, N2)
- Канон: /home/survivor/work/prism/docs/ref-exp.md (E-2, E-27.5/27.6, E-28 — что такое jcache exp27b)
- Данные: /data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,22,23}.pt (ls — размер/существование)
- HF-кэш E: ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B (существование)
- Домашние правила: /home/survivor/work/prism/AGENTS.md (само-аудит, trackio, run_one.sh, провенанс)

## Что проверить (таблица 1..N, по строке: № | пункт | статус | что пересчитал/нашёл)
1. **Самодостаточность**: все пути существуют (ls), константы (K=128, D=1024, 4×8×128,
   520192/3670016 пар — пересчитать), seed/n_boot/tolerance, источники полными путями.
   Работник без памяти сессии может выполнить ТЗ дословно?
2. **Формулы vs код S1**: `bridge = 1 − mean_masked(1−cos_k)` — совпадает с uniform-веткой
   S1 (`gap_u = one_minus.sum(-1)/n_mask; br_u = 1 − gap_u`)? `M1 = J[t1] @ P` — та же
   конвенция (t1 = target, проецируется M1 = J[t1]@P, cos против строк J[t2])?
   Tоп-3 по cos = построчная корректность: пер-пара (не по всем парам сразу)?
3. **Математика удаления топ-3**: `bridge_rm = 1 − (Σ(1−cos) − Σ_top3(1−cos))/(K_m − 3)` —
   алгебраически верно для uniform-нормировки? Тавтология `bridge_rm ≤ bridge` (top-3 =
   наименьшие 1−cos): строго? Где краевые случаи (K_m ≤ 3; bridge = 0; bridge < 0)?
   Обработка bridge ≤ 0 (NaN, n_nonpositive_bridge) — покрывает ли правило §2 все случаи?
4. **top3_share**: `(bridge − bridge_rm)/bridge` — это «доля топ-3 в мосте»? Пересчитать
   на синтетике 2–3 пары (вручную/однострочником). Null-ориентир 3/K = 0.0234: корректен
   для равномерного распределения (ожидаемая доля K строк, взятых случайно)?
5. **Популяции vs S1**: same_doc 520192 и diff_doc 3670016 — совпадают с S1 (n_pairs в
   артефакте S1)? Пер-доменный скоуп (кросс-доменные пары исключены) — зафиксирован?
6. **Бутстрап**: юнит = документ (32), 2000, seed 0, кратность r[a]·r[b], CI 2.5/97.5,
   se = std(ddof=1) — канон S1/S2? CI для top3_share (доля per пара) и after_removal —
   оба определены?
7. **Тест/вердикт**: `test_pass(L) ⟺ top3_share_median ≥ 0.5`; verdict = attributed при
   ≥3 из 5. Согласовано с runbook (≥50 % потери, verdict ∈ {attributed, distributed},
   «иначе — мост распределён»)? Порог 0.5 по медиане (а не по point-оценке CI) —
   осмысленно? Границы (ровно 3 из 5, ровно 0.5)?
8. **Кросс-сверки §6**: S1-якорь (медиана uniform same_doc = артефакт S1, < 1e-9) —
   достижим (S3 пересчитывает те же per-pair bridge? формула идентична)? Монотонность
   и прогрев — достижимы? Что будет, если S1-артефакт изменится в будущем (жёсткая
   привязка к файлу — риск)?
9. **Схема артефакта §9**: достижима из §2–6? Все поля определены? allow_nan=False и
   NaN в top3_share (bridge ≤ 0) — как сохранить (исключить из массива + счётчик)?
   top3_freq (128 чисел) — определён строго (только same_doc)?
10. **Противоречия**: внутри ТЗ и с runbook S3-спека (входы/шаги/артефакт/приёмка —
    дословно?). S3 использует P128-веса? (runbook молчит; TZ — uniform по S1B —
    обосновано и зафиксировано?)
11. **Стоп-условия/машина/trackio**: §8, §11 — по канону S1/S1B/S2 (STOP-файл + маркер,
    machine_note, trackio-обёртка, run_one.sh, память)?
12. **Интерпретационный гейт** (AGENTS p.6): вердикты attributed/distributed — не
    подгоняются под ожидание; эффект-size гейт: 3/K-ориентир и 0.5-порог — публикация
    пер-слойных долей обязательна независимо от вердикта?

## Критерии
- MAJOR = формула/провенанс/пре-рег/самодостаточность сломаны; MINOR = текст/формулировки/
  краевые случаи; NIT = косметика. Сомнение → STOP-страница с вопросом, не додумывать.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S3_REVIEW.md
Шапка: sha256 TZ, дата, «внешнее ревью ТЗ S3».
Таблица 1..12. Секция «Замечания» (MAJOR/MINOR/NIT, поимённо).
Строка «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: TZ_S3_REVIEW_DONE
