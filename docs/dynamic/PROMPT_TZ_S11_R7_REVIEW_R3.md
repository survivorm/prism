Ты — внешний ревьюер ТЗ в репозитории /home/survivor/work/prism. Задача: раунд R3 (финальный) ревью
ТЗ S11 r7 после ревизии v3. Disk-only; сеть не трогать; модель не загружать.

## Объект
- ТЗ v3: `docs/TZ_S11_R7_GRAFT.md`, stop-гейт sha256 префикс `cfe2ba12b33d255a` (397 строк).
  Расхождение = STOP-строка в начале файла ревью.
- Основание ревизии: `docs/dynamic/TZ_S11_R7_REVIEW_R2.md` (sha16 `f4aa5e96eda3eff8`, VERDICT REVISE:
  NEW-1…4 MAJOR, NEW-5…10 MINOR, MINOR-NEW-1…5, NOTE-NEW-1, плюс незакрытый MINOR-24 из R1).

## Канон-файлы (sha-таблица в начало ревью)
| файл | sha256 (префикс) |
|---|---|
| docs/TZ_S11_R7_GRAFT.md (v3, объект) | cfe2ba12b33d255a |
| docs/dynamic/TZ_S11_R7_REVIEW_R2.md | f4aa5e96eda3eff8 |
| docs/TZ_S11_R6_IMPCLOSE.md | b2cbec62015cab5b |
| results/local_probe/s11_v3_probe_r6.json | 9758d2d1126c3524 |
| data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n48__min384__max512__plain.json | ed567c6426c27b79 |
| data/calib_pins/wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json | 251ea70a8c6925a2 |
| experiments/_audit_checks/s11_v3_probe_r6.py | 69548278db66ef6d |
| experiments/_audit_checks/s11_v3_pool48.py (изменён в v3, сверить с git diff) | — |
| logs/S11/s11_v3_pool48_r2.log (верификация после правки) | 768da4c27656e65a |

## Контракт (по разделам; после каждого — полная перезапись файла ревью)
1. **Закрытие NEW-1…4 (MAJOR) поштучно:** где правка (раздел+цитата ≤2 строк), закрыто ли ПО СУТИ.
   Особые проверки:
   - NEW-1: `NO_CARRIER_q ⟺ not support_ok(selection_q)` — восстановлена ли конъюнкция r6 semantics;
     не создаёт ли приоритет GRAFT_EMPTY/BAND_EMPTY > CAND_LT24 > DOCS_LT10 двусмысленных имён;
     F-R6-2 ≈9 пар — сверить арифметику с артефактом r6 (`contrasts.Q_A.n_pairs_selected = 3`, docs 1/12/13);
   - NEW-2: классификация fail (below_effect > no_cand > overshoot_window > undershoot_window) —
     дизъюнктна и полна ли при `success = (≥2×) ∧ cand`; ветка (в) §9 — детерминирован ли вход
     (`overshoot_share`), не конфликтует ли с (б) (приоритет объявлен); достаточно ли «окно
     пересчитывается в r8-TZ числом» или r7 обязан заморозить формулу пересчёта сейчас — сказать явно;
   - NEW-3: фразы §0.1/§2.1/§2.2/§3 — не осталось ли мест, где порог под графтом неявный
     (просуммировать ВСЕ упоминания thrT1/thrT3 в v3);
   - NEW-4: §2.3/§9 — AMBIGUOUS, композит, `_UNSTABLE`, `NO_CARRIER_BOTH`, SUPPORT; сверить с
   кодом r6 (`s11_v3_probe_r6.py`: строки ~380 AMBIGUOUS, 384-397 apply_lodo, 465/471 closure);
   нет ли теперь метки без ветки (пройтись по полному перечню: YES, YES_NEG, NO, SUB_FLOOR,
   NO_CARRIER×6 суб-статусов/осей, UNKNOWN POWER/LODO/AMBIGUOUS/SUPPORT, композиты, суффиксы).
2. **NEW-5…10, MINOR-NEW-1…5, NOTE-NEW-1, MINOR-24** — поштучно: где/закрыто/регресс.
   MINOR-24: diff `s11_v3_pool48.py` vs git HEAD (только флаг?), лог r2 vs r1 (пин/счётчики идентичны).
3. **Регресс-скан v3:** не сломано ли закрытое R1/R2 (выборочно 8+ мест: бюджет 296/528/3464,
   сиды/коллизии, G7-3 сид стора, k_min/LODO, LODO-порог, F-R6-1, п.дегр, ANCHOR/P);
   внутренние противоречия именно v3-текста (например: §2.1 «успех без thrT3» vs таблица имён/§4;
   Q_A′ «success ∧ thrT3» vs классификация fail — в какой класс попадает «эффект есть, thrT3 нет»;
   `DOCS_LT10` vs «G7-S0: позиции остановленного вопроса не измеряются» при DOCS-сценарии).
4. **Grep-гейты:** запрещённые литералы (10) и расширение v2 — только в §5; CJK; «важность» с кавычками;
   маркеры/имена файлов (S11_V3_PROBE_R7_DONE, expS11_probe_r7_r1, revision r1).
5. **Сводка + `VERDICT: PASS|REVISE`** + последняя строка `TZ_S11_R7_REVIEW_R3_DONE`.
   PASS означает: код можно писать без дальнейших правок ТЗ. Если остаётся только косметика
   (не меняющая чисел/правил) — писать «PASS с косметикой» и перечислять её списком.

## Правила
Числа — только из файлов (disk-only пересчёт через .venv/bin/python3; json). Каждое число ревью —
с источником (файл/ключ/строка). Бюджет ≤ 50 tool-вызовов, ~25 минут. Файл ревью:
`docs/dynamic/TZ_S11_R7_REVIEW_R3.md`. Маркер последней строкой файла И в финальном ответе.
