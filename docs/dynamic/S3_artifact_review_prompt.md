# Ревью АРТЕФАКТА STRAYED S3 (атрибуция моста по строкам, топ-3)

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
Время-бокс: ~25 мин. Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу).

## Объект
- Артефакт: /home/survivor/work/prism/results/_audit_checks/s3_row_attribution.json (сначала `sha256sum` — в шапку)
- Скрипт: /home/survivor/work/prism/experiments/_audit_checks/s3_row_attribution.py (sha256 — сверить с meta.script_sha256)
- Сводка: /home/survivor/work/prism/docs/dynamic/STRAYED_S3_RESULT.md (маркер S3_DONE в конце?)
- Лог: /tmp/s3_row_attribution_r1.log (числа сводки vs строки лога — провенанс)

## Канон (сверить дословно)
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S3.md (v1.2; R1 REVISE + R2 PASS:
  docs/dynamic/TZ_STRAYED_S3_REVIEW.md, TZ_STRAYED_S3_REVIEW_R2.md — MAJOR-1: null 3/K
  перенесён на companion-метрику share_sum_top3)
- Runbook S3: /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md (блок S3)
- Машина S3: `s3_row_attribution` r1; trackio (AGENTS 7.2): /tmp/s3_row_attribution_r1.log
  должен содержать trackio run `s3_row_attribution_r1` (Created new run / finished)
- Домашние правила: /home/survivor/work/prism/AGENTS.md (само-аудит, p.6 интерпретационный
  гейт, p.10 машина)

## Что проверить (таблица 1..N, по строке: № | пункт | статус | что пересчитал/нашёл)
1. **Провенанс**: meta.script_sha256 = sha256 реального файла; git_head существует
   (git rev-parse); started_at/finished_at/status=ok; machine/machine_subrevision/machine_note
   есть и не противоречат TZ v1.2; sources полные (5 jcache + S1 + S1B).
2. **Кросс-сверка S1-якорь**: crosscheck_s1 — 5 слоёв, max_abs_diff_vs_s1_median < 1e-9
   (per слой; сравнить с лог-строками S1-артефакта s1_self_bridge.json — медианы L6/12/18/22/23
   same_doc); монотонность 0 нарушений; прогрев assert.
3. **Метрики per слой (same_doc)**: n_pairs = 520192 ∀L; n_nonpositive_bridge /
   n_low_mask_pairs / n_nonpositive_cossum — счётчики (L6: 20/0/20 из лога — сверить);
   top3_share median/se/ci95 — пересчитать из лога/сводки; test_pass (≥0.5) — сверить
   с медианами (L6 0.0511, L12 0.0261 — ожидаемо False); after_removal —
   assert bridge_rm ≤ bridge (лог: monotonicity).
4. **MAJOR-1 (r1-ревью)**: артефакт содержит ОБА ориентира: строго-uniform null
   top3_share = 0 И 3/K = 0.0234375 как null для share_sum_top3 (companion);
   `null_share_3overK` (или переименованное) — с пометкой, какой метрике принадлежит;
   share_sum_top3 медианы (L6 same 0.0733, L12 same 0.0489 из лога) — в артефакте;
   сводка НЕ использует 3/K как границу «концентрации» для top3_share.
5. **top3_freq** (same_doc, 128 чисел per слой): Σ_k freq = 3·(n_pairs − n_low_mask_pairs)/
   n_pairs (self-check — пересчитать для всех 5 слоёв); max top3_freq per слой —
   «шарнирные позиции» (какие k систематически в топ-3).
6. **diff_doc**: n_pairs = 3670016 ∀L; без top3_freq/test_pass; счётчики (L6: 246/0/246
   из лога); медианы (L6 0.0594, L12 0.0300).
7. **Бутстрап**: юнит = документ (32), 2000 ресэмплов, seed 0, CI 2.5/97.5 перцентили
   ресэмплированных медиан, se = std(ddof=1) — схема артефакта соответствует;
   se > 0 везде (дегенерация = баг).
8. **Вердикт**: verdict ∈ {attributed, distributed}; правило ≥3 из 5 слоёв (test_pass)
   применено механически — пересчитать по test_pass per слой; verdict_detail.pass/fail
   полные; «пер-слойные результаты публикуются независимо от вердикта» (таблицы в сводке).
9. **Сводка (STRAYED_S3_RESULT.md)**: все числа совпадают с JSON и логами (выборочно
   пересчитать: 2-3 числа per слой); S1-якорь процитирован; вопрос заказчика (S2-связка:
   C_b ≈ SNR/(1+SNR)) — если есть; маркер S3_DONE последней строкой; CJK-clean
   (grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"); канон не тронут (git status —
   только свои файлы).
10. **Интерпретационный гейт** (AGENTS p.6): вердикт не подогнан (правило пре-рег в TZ §5;
    числа — факт); если verdict = distributed — нет слов «шарнирные позиции» как механизма;
    effect-size: top3_share ~0.005–0.06 vs null 0 (uniform) — публикация полных чисел.
11. **Машина (AGENTS p.10)**: store не искажён (артефакт не перепускался ради вердикта);
    machine/machine_subrevision в claim; опровергнутые/промежуточные результаты (L6/L12/L18
    лог-строки) — все опубликованы.

## Критерии
- MAJOR = число в артефакте не совпадает с логом/кодом; провенанс сломан; MAJOR-1 не
  закрыт в артефакте; вердикт подогнан. MINOR = текст/краевые случаи. NIT = косметика.
- Сомнение → STOP-страница с вопросом (не выдумывать).

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/S3_artifact_review.md
Шапка: sha256 артефакта + скрипта, дата, «внешнее ревью артефакта S3».
Таблица 1..11. Секция «Замечания» (MAJOR/MINOR/NIT, поимённо).
Строка «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: S3_ARTIFACT_REVIEW_DONE
