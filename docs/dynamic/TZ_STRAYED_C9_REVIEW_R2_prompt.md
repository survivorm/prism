# TZ-ревью R2: STRAYED C9 (diff v1.0 → v1.1)

Ты — внешний ревьюер pre-рег (TZ) эксперимента STRAYED C9 (prism,
/home/survivor/work/prism). Это ПОВТОРНОЕ ревью: v1.0 получило VERDICT:
REVISE (docs/dynamic/TZ_STRAYED_C9_REVIEW.md); заказчик переписал TZ (v1.1)
и ответил (docs/dynamic/TZ_STRAYED_C9_REVIEW_answers.md). Твоя задача —
проверить, что ВСЕ замечания R1 закрыты в v1.1 и что v1.1 сам не содержит
новых ошибок. Лимит — 12 минут.

## Читаешь (только эти файлы)
1. docs/dynamic/TZ_STRAYED_C9.md — проверяемый TZ (v1.1).
2. docs/dynamic/TZ_STRAYED_C9_REVIEW.md — замечания R1 (2 MAJOR-группы:
   1a/1b/1c/1d, 2a, 3a/3b; MINOR 1e/1f/2b; NIT 1g/1h/3c/7a/7b/7c).
3. docs/dynamic/TZ_STRAYED_C9_REVIEW_answers.md — ответки (сверь
   «закрыто» с реальным текстом v1.1).
4. docs/ref-exp.md — ТОЛЬКО разделы «### E-28» и «### E-29» (сверка
   чисел v1.1 §2.1/§2.2).
5. results/_audit_checks/null_registry.json — N8 (+ N5/N6).
6. experiments/_audit_checks/c9_e28e29_angles_nulls.py — ТОЛЬКО для
   сверки: einsum-запись в коде, формулы trF/C_F, гейты G1-G3, N8-
   assert (TZ §3 цитирует код).
НЕ читать: .trackio, git log, /data, /tmp, results/* (кроме null_registry
и exp28/exp29-артефактов — если нужен пересчёт чисел §2.1/§2.2),
docs/dynamic/*REVIEW*.md (кроме R1).

## Чек-лист
1. **Каждое замечание R1 → закрыто?** По каждому MAJOR/MINOR/NIT из R1:
   найди в v1.1, как именно закрыто (строка). MAJOR 1a (0.036/1.536
   удалены, E-28 card==artifact), 1b (0.00039), 1c (C-списки), 1d (32
   дока/192/7 мин), 2a (einsum 'tdi,tdj->tij' — сверь и в скрипте),
   3a (G1 = fact-check card==artifact), 3b (G2 = T_eff reproduction),
   1e/1f/2b, 1g/1h/3c/7a/7b/7c. Если замечание закрыто НЕПРАВИЛЬНО
   (частично, с новой ошибкой) — MAJOR.
2. **Цифры v1.1 §2.1/§2.2 vs ref-exp.md**: каждая константа (1.549/1.542/
   1.495/1.483/1.378/0.266; 58.368/72.817/32.845/27.170/19.981/0.209;
   0.16737/0.18660/0.06260/0.05332/0.05412/0.00039; 0.579/0.598/0.610/
   0.607/0.641/0.615; 8.3; 0.00810546875; 0.015625) — найдена в
   источнике (карточка/реестр) или помечена pre-check.
3. **Гейты (§4)**: пороги (0.002/0.003/0.001) — не circular; FAIL-ветка
   (G1/G3 → STOP) — есть; вердикт-формат «reanalysis_valid_<G2>» —
   воспроизводим.
4. **Новые ошибки v1.1**: противоречия внутри файла, расхождения TZ ↔
   скрипт (einsum, N8-assert, варианты trF, raw-пропуск L19), scope vs
   runbook §C9 (docs/dynamic/STRAYED_RUNBOOK.md §C9 — прочитать).
5. **P128_RAW-ограничение** (v1.1 §1): логичен ли graceful-skip (raw =
   null + note) для оригинального кэша L19; не ломает ли G2 (L6 —
   ребилд, RAW есть)?

## Формат
Файл: docs/dynamic/TZ_STRAYED_C9_REVIEW_R2.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- Таблица: замечание R1 → статус (closed/open/partial) + строка v1.1
- Новые замечания (если есть): MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: TZ_STRAYED_C9_REVIEW_R2_DONE

Маркер — в конце вывода И в файле.
