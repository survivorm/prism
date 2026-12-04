# B2 r7: само-аудит исполнителя (чек-лист AGENTS, 10 пунктов)

Ядро: `kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py` (r7, 787 строк).
Дата: 2026-12-04. Исполнитель: родительская сессия (headless-воркеры умирали
от max-output на write ядра — 4 смерти подряд; код написан в сессии).

## 1. Одинаковая статистика на обеих сторонах сравнения
PASS. per_pair (строки ~529–570, `run_metrics`): gc/gr/grr считаются по ОДНИМ
32 DOCPOS, тем же J4/JS (из j1.pt + j2, объединение `{**j1, **j2}` строка ~764);
A_CL/A_CR/A_RL — общие для всех пар. identity — по тем же 32 DOCPOS, A_ID.
Cross-check — 8 p=0-доков против jcache (строки ~521–535). Разрывов floor
между сторонами нет: все gap'ы одной формулой `gap_metric` (строка ~230,
dословно r6).

## 2. Ветки и guard'ы
PASS (exec-проверено смоками, не «глазами»):
- PHASE: j1 / j2 / else→fail (строки 704–776). j1 не доходит до run_metrics
  (ветка заканчивается save+banner ~строка 735); j2 не доходит до j1-save
  (ветка ~737–776).
- pool_fp-гейт (строка 151) — до моделей (load_data вызывается в main ДО
  load_models, строки 705–711).
- sha-гейт j2 (строка 741): mismatch → чистый STOP (строки 742–745) ДО
  load_models/J. Сценарии exec-проверены: `smoke_b2_r7.py` §6b (mismatch →
  exit 0), §6c (отсутствует → fail → exit 0), §6a (тайминг-гейт → STOP +
  чекпоинт 4 пары, exit 0).
- Тайминг-гейт (строки 488–498): `i == 3` (разовый), ПРЯМО ПОСЛЕ чекпоинта
  (строка 487 → 488) — порядок строк: чекпоинт сохраняется ДО sys.exit(0).
- Найден и исправлен реальным багом: `sys` импортировался только в
  IS_KAGGLE-ветке (строка ~37), но `sys.exit(0)` в timing-gate — смок §6a
  упал с NameError; исправлено безусловным `import sys`.
- Ревью-MINOR-3 fix: `fail()` (строки 83–90) — traceback только в
  except-контексте (чистые STOP'ы больше не пишут "NoneType: None").

## 3. Каскад фиксов (тип/потребители)
PASS. Единственное изменение типов: J-тензоры с XLA → CPU (`.cpu()` в
`j_stage`, строки 479–484, 505). Потребители: run_metrics (все CPU —
matmul/gap_metric/bootstrap — device-агностичны, код дословно r6); save в
.pt (CPU — корректно для torch.save). Bridges: r6 двигал A_CR/A_CL/A_ID на
device (строка r6 ~399), r7 держит CPU (строка 450–452) — потребители
(метрики) тоже CPU. Никаких None/Optional в возвращаемых типах.

## 4. json.dump: numpy/NaN
PASS. Артефакт (строка 776): `allow_nan=False`; все числа — Python float
(`float(...)`/`sum/len` — строки ~560–620); scalar'ы torch отсутствуют
(quantile/mean обёрнуты в float(), как в r6). j1.pt/j2.pt — torch.save (не
json). Смок «artifact json (allow_nan=False)» — PASS.

## 5. Долгие прогоны (setsid nohup)
N/A для кода (локальных долгих прогонов нет — TPU-прогоны на Kaggle);
смоки локальные (~2–3 мин). Пуш-флоу оператора — по ранбуку (файлы в /tmp,
git не пачкают).

## 6. Калибровки/контроли читаются первыми
PASS. cross-check (n=8, max rel < 1e-3) и identity (gap_id < 0.01) — sanity
для verdict (строки ~628–640): fail → VOID_sanity_fail, вердикт не
выдаётся. r6-баг (L23 не вычислялся → KeyError в cross-check) закрыт:
J23 — явный расчёт слоя 23 (строка 505), cross-check читает J23 (строки
~521–535), НЕ `JS[k][23]`.

## 7. Числа артефакта vs код (правки после старта)
PASS. Прогон не запускался; правки ядра только до первого смока. После
смоков в ядро не правилось (только добавление 2b-сценария в смок).

## 8. Ревью — только файл на диске
PASS (процесс). Ревью-файл: `docs/dynamic/B2_R7_CODE_REVIEW.md` (пишется
ревьюером; проверка sha256 + VERDICT + маркер — перед правками).

## 9. Случайные «мелочи» — вычищены
PASS. Убран мёртвый `ci = [min,max]` bootstrap (r6-артефакт, не
использовался — только ci95 в артефакте). `hi` в `lo, hi = ...` оставлен
(дословно r6, минимальный diff). Placeholder-константы (PHASE/
EXPECTED_S1_SHA/SOURCE_SHA256) — осмысленны (механика gen, addendum §2.3).
Нет дублей констант, нет assert'ов на ключи.

## 10. Машина и вердикт
PASS. machine_subrevision: r7 (строка 645) — r6 + split + L23-fix +
metrics-CPU + j2-checkpoint + timing-guard (addendum §2.5). Вердикт-логика —
дословно TZ §1 (diff-проверено: per_pair/identity/per_domain/verdict-блоки
идентичны r6, кроме удалённого мёртвого `ci`). Store (j1.pt/j2.pt) —
единственный источник для disk-only-реанализа (addendum §4: стоп до метрик →
метрики пересчитываются из j1.pt + j2.pt). Провенанс: script_sha256_self
(рантайм-self-hash, строки 396–400, 705) + source_sha256 (инжекция gen);
sha j1.pt = EXPECTED_S1_SHA (оператор), sha j2.pt — self-calc (строка ~761).
started_at = старт j1, finished_at = финиш j2, duration = sum (queue вне —
note, строки 671–675).

## Смоки (addendum §3) — все PASS, 47 чеков
`kaggle_kernel/smoke_b2_r7.py`: gen+py_compile (6), метрики на синтетике:
verdict-путя (VOID_sanity_fail ассертирован + price_significant 5/5) + поля
артефакта + bootstrap-детерминизм (14), roundtrip+sha (4), CJK (6), TZ §6:
F7 QR/sign-lock/empty-mask/matmul_chunks (4), pool_fp-гейт grep+EXEC (2),
designed-сценарии guard'ов (4). Запуск: `python kaggle_kernel/smoke_b2_r7.py`
→ `SMOKE_OK`.

## Post-review MINOR-фиксы (B2_R7_CODE_REVIEW.md: VERDICT: PASS, 0 MAJOR, 3 MINOR)
1. **MINOR-1 (смоки):** VOID_sanity_fail теперь ассертирован (чек «verdict in 3»
   → точный assert); pool_fp-гейт — добавлен EXEC-смок (tampered pool_fp →
   exit 0 до моделей). 47/47 PASS.
2. **MINOR-2 (провенанс):** `finished_at` j2 в артефакте = фактический финиш
   ПОСЛЕ метрик (строки 776–783; j2_meta в j2.pt остаётся = состояние на момент
   save — провенанс файла); j1: лог FINISHED_AT = после save (~1 мин вне
   phase_meta.duration — зафиксировано NOTE в логе/коде + duration_note).
3. **MINOR-3:** `fail()` — traceback только в except-контексте (строки 83–90).
Математика/машина/вердикт — не тронуты (фиксы = смоки + провенанс + лог).
Новые SHA: core 71eca2ed…, gen d51c795b…, smoke 2d71fa38… (2026-12-04).
