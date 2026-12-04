# B3 r2: само-аудит исполнителя (чек-лист AGENTS, 10 пунктов)

Ядро: `kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py` (r2, 641 строка).
Дата: 2026-12-04. Исполнитель: родительская сессия (headless-воркеры умирали
от max-output на write ядра — код написан в сессии).

## 1. Одинаковая статистика на обеих сторонах сравнения
PASS. gap_k для всех 7 nc считается по ОДНИМ 32 (doc,pos) с теми же J/probs
(`run_metrics`, строки 430–457: общий цикл по DOCPOS × LAYERS × NCOMP);
weights = probs (softmax финальных логитов, общие для слоёв — TZ §4) —
одни на все слои/nc. Sanity gap(1024) и verdict — по тем же 32 (doc,pos).
Формула `gap_truncated` (строки 283–296) — одна для всех nc (J @ G @ G_k).

## 2. Ветки и guard'ы
PASS (exec-проверено смоками, не «глазами»):
- PHASE: s1 / s2 / else→fail (строки 557–650). s1 не доходит до метрик
  (ветка заканчивается save+banner ~строка 601); s2 не доходит до s1-save.
- pool_fp-гейт (строка 139) — до моделей (load_data → main ДО load_model).
- sha-гейт s2 (строка 601): mismatch → чистый STOP ДО load_model/J.
- E_prov-гейт s2 (строка 612): mismatch → чистый STOP ДО J-расчёта (addendum §2);
  NOTE-2 fix: `if E_prov is None or not E_prov.get("files")` (строка 371, в
  gramian_eigh_stage — обе фазы) — гейт не деградирует до None==None.
- Тайминг-гейт (строки 416–426): `i == 3` (одноразовый), ПОСЛЕ чекпоинта
  (строка 411 → 416) — чекпоинт сохраняется ДО sys.exit(0). Действует в
  ОБОИХ фазах (s1 и s2 — addendum §2: «тайминг-гейт и чекпоинт — обязательны»).
- Сценарии exec-проверены в `smoke_b3_r2.py` §4/§6: timing-gate (STOP +
  чекпоинт 4 docpos, exit 0), sha-mismatch (exit 0), s1 missing (fail,
  exit 0), E_prov-mismatch (exit 0) — реальный main() с фейковыми model/gramian.

## 3. Каскад фиксов (тип/потребители)
PASS. Изменения: (a) `gap_truncated(J, E, G_k, ...)` → `gap_truncated(J, G,
G_k, ...)` (строка 283) — единственный потребитель: run_metrics (строка
~452) — переписан согласованно; (b) J-тензоры XLA→CPU (`.cpu()` в j_stage_s,
строки 399–404); (c) Gk: device→CPU (строка 368, r2: метрики на CPU).
Никаких None/Optional; `ok` из gap_truncated — bool, в метриках не
используется (как в r1 — тоже не использовался).

## 4. json.dump: numpy/NaN
PASS. Артефакт (строка 643): `allow_nan=False`; все числа — Python float
(mean/quantile — `.tolist()`/float(), как в r1); scalar'ы torch отсутствуют.
s1.pt/s2.pt — torch.save (не json). Смок «artifact json (allow_nan=False)» —
PASS.

## 5. Долгие прогоны (setsid nohup)
N/A для кода (локальных долгих прогонов нет — TPU-прогоны на Kaggle);
смоки локальные (~1 мин). Пуш-флоу оператора — по ранбуку (файлы в /tmp).

## 6. Калибровки/контроли читаются первыми
PASS. sanity gap(1024) < 0.1 per layer (identity-свойство) — строки 466–467:
fail → VOID_sanity_fail, вердикт не выдаётся. E_prov-гейт (совпадение фаз)
— строка 601: fail → STOP до J. pool_fp — строка 139.

## 7. Числа артефакта vs код (правки после старта)
PASS. Прогон не запускался; правки ядра только до первого смока. После
смоков в ядро не правилось.

## 8. Ревью — только файл на диске
PASS (процесс). Ревью-файл: `docs/dynamic/B3_R2_CODE_REVIEW.md` (пишется
ревьюером; проверка sha256 + VERDICT + маркер — перед правками).

## 9. Случайные «мелочи» — вычищены
PASS. Placeholder-константы (PHASE/EXPECTED_S1_SHA/SOURCE_SHA256, строки
99–101) — осмысленны (механика gen, addendum §2). Нет дублей констант
(S1_DS/DS_OWNER_3 — отдельные slug, не дубль DS_SLUG). Нет мёртвых
параметров: все параметры run_metrics используются.

## 10. Машина и вердикт
PASS. machine_subrevision: r2 (строка 509) — r1 + split + timing-guard
1ч50м + metrics-CPU + checkpoint (addendum §2). Вердикт-логика — дословно
TZ §1 (bootstrap B=2000 seed 0 unit=док, full_rank_needed ≥3/5 → needed,
≤1 → not_needed, 2 → layer_dependent; sanity fail → VOID) — diff-проверено
против r1 (см. «Дифф» в ревью). Store (s1.pt/s2.pt) — единственный источник
для disk-only-реанализа (addendum §4). Провенанс: started_at = старт s1
(из phase_meta s1.pt, строка 528), finished_at = финиш s2 (строка 529),
duration = sum (queue вне — note, строка 531); sha s1.pt = EXPECTED_S1_SHA
(оператор: SHA_S1), sha s2.pt — self-calc; script_sha256_self (рантайм,
строки 325–330) + source_sha256 (инжекция gen). pool-ша — s2 считает сам из
mounted prism-b2-pool (строка 533); u128_sha256 — из u128_meta s1.pt (строка 522).
**Единственное отклонение от формулы r1 (задокументировано):** `(J @ Eᵀ) @ E`
вычисляется как `J @ (Eᵀ E)` = J @ G (та же формула, другая ассоциация;
E [248320,1024] не нужен в метриках — CPU; fp32 ULP ~1e-7, addendum §2).

## Смоки (addendum §3) — все PASS, 38 чеков
`kaggle_kernel/smoke_b3_r2.py`: gen+py_compile+metadata (12), метрики на
синтетике: 4 сценария verdict (full_rank_needed 5/5, not_needed 0/5,
layer_dependent 2/5, VOID_sanity_fail) + bootstrap-детерминизм + поля
артефакта (7), roundtrip+sha (4), чекпоинт+тайминг-гейт exec (2), CJK (6),
designed-сценарии guard'ов (5: sha-mismatch, s1 missing, E_prov-mismatch,
E_prov-None-гейт, V-getter). Запуск: `python kaggle_kernel/smoke_b3_r2.py`
→ `SMOKE_OK`.

## Post-review MINOR/NOTE-фиксы (B3_R2_CODE_REVIEW.md: VERDICT: PASS, 0 MAJOR, 1 MINOR + 5 NOTE)
1. **MINOR-1:** `params.transformers_version` добавлен (строка 525; данные уже
   были в phase_meta s1.pt/s2.pt — теперь и в артефакте).
2. **NOTE-2:** E_prov-гейт усилен: `None`/пустые files → fail ДО J (строка 371,
   gramian_eigh_stage — обе фазы); exec-смок 6d.
3. **NOTE-3:** V — robust-getter с fallback на `_lm_module(mS).config.vocab_size`
   (строка 637; композитный config не упадёт); exec-смок 6e.
4. **NOTE-1:** порядок FINISHED_AT/STATUS в timing-STOP оставлен (все лог-маркеры
   на месте — косметика).
5. **NOTE-4:** номера строк в этом self-audit обновлены по факту кода.
Математика/машина/вердикт — не тронуты. Новые SHA — в post-review заметке
B3_R2_CODE_REVIEW.md.
