# Промт: DELTA-ревью двух пост-ревью фиксов кода r5 (бюджет ≤10 мин)

Ты — внешний ревьюер. Ревью r12 (docs/dynamic/AT2e_r12_review.md) прошло
по коду r5 до двух фиксов, сделанных после смока. Твоя задача — проверить
ТОЛЬКО эти два фикса (delta) + консистентность смока r5. Не пересчитывай
всё заново. Не правь файлы (только читай).
КД: /home/survivor/work/prism. Интерпретатор: .venv/bin/python.

## Контекст
- Ревью r12: docs/dynamic/AT2e_r12_review.md (VERDICT: REVISE; 1 MAJOR B.5
  + 6 MINOR — все применены в TZ/ответке, сверка их НЕ требуется).
- Смок r5 v1 упал: KeyError 'cell_id' в measure_s_floor (line ~1053).
- Смок r5 v2 упал: S16e_disagree_out_of_window FAIL (синтетика S16d/e
  ставила расхождение по ВСЕМ k, а не точечно).
- Смок r5 v3: AT2E_SMOKE_DONE, 21 PASS / 0 FAIL, RC=0.

## Фикс 1: cell_id в cellctx (experiments/at2/AT2e.py)
1. Найди `cellctx = {"L": L_idx, "t": t, ...}` (~line 1368) и проверь:
   ключ `"cell_id": cell_id` добавлен; cell_id — параметр run_cell (в scope).
2. Каскад: кто читает `cellctx["cell_id"]` — только `measure_s_floor`
   (gqr_directions(N_SF_DIRS, cell["cell_id"], SEED_SFL))? Нет ли других
   потребителей cellctx, которым лишний ключ мешает (assert на keys,
   json.dump cellctx, копирования dict-сравнения)? Проверь grep-ом.
3. Смок S16d/g-синтетика — передаёт cell_id=0 явно (cell dict в S16-блоке)
   — не противоречит production-ключу.

## Фикс 2: S16d/e синтетика (experiments/at2/AT2e.py, S16-блок ~line 1830)
1. Read точного кода: ana_g1[8] = 0.01 (остальные 0.25) для S16d;
   ana_g2[7] = 0.01 для S16e; s_floor = 0.25 все k; s = 0.6 все k.
2. Пересчитай (exec точного фрагмента через .venv/bin/python, import модуля):
   S16d: blocked=True, disagree=[8], noise=[0..7], f["8"]=False.
   S16e: blocked=False, disagree=[7], 8 ∈ noise, 8 ∉ disagree, f["7"]=False.
3. Семантика: соответствует ли это TZ r6.1 (б) (расхождение в окне →
   blocked; внеоконное → report-only; s_k ≤ 0.5 — ни расхождения, ни блока)?
4. Регрессия: S16a/b/c (решательный/шумовой/внеоконный-решательный) не
   тронуты фиксом — сверь с логом v3 (все PASS).

## Смок r5 v3 (results/AT2e/at2e_smoke_r5.log, sha b1d4f04cfc6370fb...)
1. 21 "SMOKE PASS", 0 "SMOKE FAIL", AT2E_SMOKE_DONE, RUN_RC=0 — сверь
   grep-ом.
2. S16d: {'blocked': True, 'disagree': [8]}; S16e: {'disagree': [7]};
   S16f/g per_k_0 = 2.2737367715686564e-13 (= 2·(ULP32·4)²·0.5 — пересчитай).
3. script_sha в логе = b7e938a93812... (sha AT2e.py на момент билда
   kernels — сверь sha256sum experiments/at2/AT2e.py).
4. Детерминизм: baseline md5 83d92e415bf2 и eps0/pencil c8 (5.0271e+00 /
   3.2223e-01) совпадают с r4-смоком (results/AT2e/at2e_smoke_r4.log) —
   нерасширенные ветки не тронуты.

## Формат (ФАЙЛ: docs/dynamic/AT2e_r12_delta_review.md)
```
# Delta-ревью r5-фиксов (post-r12)
## Фикс 1 (cell_id) — PASS/FAIL + аргумент
## Фикс 2 (S16d/e) — PASS/FAIL + аргумент (exec-значения)
## Смок v3 — PASS/FAIL + значения
## VERDICT: PASS | REVISE
```
MAJOR — только: каскад cell_id ломает другого потребителя; S16d/e
не тестирует заявленный сценарий; смок-лог расходится с кодом.
VERDICT: PASS — можно к T4 canary.

**Финальный маркер (конец вывода И конец файла): DELTA_REVIEW_R5_DONE**
