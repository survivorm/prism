# Внешнее ревью R1-A1 — КОД vs ТЗ §2.1 (экстракция) + §3 (отбор): `e16s_sb3a_layers.py`

Роль: независимый ревьюер (часть A1 из трёх: ты — §2.1 и §3; §2.2 — часть A2; §4-7 — часть B,
готова). Запускать прогон НЕ надо — только чтение. Пиши файл ЧАСТЯМИ (write, затем
`cat >> ... <<'EOF'` через bash), финальный ответ — 5 строк максимум + маркер.

## Читай
1. `docs/TZ_E16S_SB3A.md` (r3; секции §2.1, §3) — спека.
2. `experiments/e16/e16s_sb3a_layers.py` — код: функции `extract()`, `preflight`, `select_candidates`,
   `doc_sha_list` + константы (CAP/ROWMIN/N_POS_EXPECT/SEED/TORCH_THREADS).
3. `experiments/e16/e16s_sb2_extract.py` — носитель r3: `quantize_model_`, `CAP`, формула doc_sha
   (сверь: SB3a зовёт, а не переделывает).
4. `results/E16s/sb3a_selfcheck_r1.json` — self-check (23 chk, все ok; результаты на диске).
5. `logs/E16s/e16s_sb3a_layers_r1.log` — строки preflight/extract (3-4 прогона, включая краши —
   исторические; актуальный код — после 00:06 04.12).

## Проверяй (только твой скоуп)
1. **§2.1**: store-ключи ровно: `h_F/h_Q [25, 30748, 1024] fp16, T_d, doc_sha, layers, dtype,
   round_err[25] fp64, rel_gap_fp32[25] fp64`; fp32→fp16 при записи; round_err и rel_gap_fp32 —
   из fp32-активаций «на ходу»; hs[l][0, ROWMIN:] без нормировок; fla-блок ДО импорта
   transformers; строка `fla blocked: torch path` в логе; preflight: t_est = t_1doc·1024·1.2 >
   7200 ⇒ STOP до прогона; G-h24 (F и Q) на 1 доке до полного прогона.
2. **§3**: правило отбора 1:1 с псевдокодом ТЗ (3 диапазона [1,24],[1,12],[13,23]; коллизия 24;
   tie → меньший l; assert len≥3; rank 1..24); self-check exec'ит коллизию и tie (сверь с
   sb3a_selfcheck_r1.json: пункты candidates_*).
3. Честность: doc_sha совпадает с формулой r3 (не пересчитан по-своему); пин-якорь T_d[:8];
   store — атомарная запись (os.replace через .tmp).

## Формат (ФАЙЛ: `docs/dynamic/SB3A_CODE_REVIEW_R1_A1.md`)
- Шапка: файлы.
- `VERDICT: PASS | REVISE | FAIL`.
- `[MAJOR] n:` / `[MINOR] n:` / `[ОК n]` — коротко, со строчками кода и §ТЗ.
- Итог 1–2 строки.
- ПОСЛЕДНЯЯ СТРОКА файла И вывода: `SB3A_CODE_REVIEW_R1_A1_DONE`.
## Ограничения
- Писать только в `docs/dynamic/SB3A_CODE_REVIEW_R1_A1.md`. Числа — только из файлов.
- Сомнение → [MINOR] с вопросом. Файл не на месте → VERDICT: FAIL + маркер всё же.
