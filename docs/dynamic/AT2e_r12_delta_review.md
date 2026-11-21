# Delta-ревью r5-фиксов (post-r12)

КД: /home/survivor/work/prism, интерпретатор .venv/bin/python. Проверены ТОЛЬКО
два фикса (cell_id в cellctx; S16d/e синтетика) + консистентность смока r5 v3.
Exec-значения получены import-ом модуля `AT2e` (kappa_gate_r61/_analytic_s_floor/
s_floor_guard — те же функции, что в смоке; константы H=8, KAPPA_ABS=0.5,
S_FLOOR_NOISE=3.0, KAPPA_WINDOW=(1,2,4,8), ULP32=1.1920929e-7).

## Фикс 1 (cell_id) — PASS

1. **Ключ добавлен, cell_id в scope.** experiments/at2/AT2e.py:1368-1369:
   `cellctx = {"L": L_idx, "t": t, "a_hi": ..., "cell_id": cell_id,
   # r5: S_floor gQR-направления (детерминизм по клетке), ...}`. `cell_id` —
   параметр `run_cell(fwd, doc, L, t, cell_id, ...)` (line 1263) → в scope.
2. **Каскад чистый.** Единственный потребитель `cell["cell_id"]` —
   `measure_s_floor` (line 1053: `gqr_directions(N_SF_DIRS, cell["cell_id"],
   SEED_SFL)`), вызывается только из `verify_vstar` (line 666). Полный grep
   `cellctx`: построение (1368), 2 записи собственных ключей (ascent/verify —
   1382, 1390), 6 вызовов-потребителей (ascent 1381, verify_vstar 1388,
   random_reference 1401, pos_spec 1458, stage_1d 1476, measure_s_floor 666).
   Все потребители читают явные ключи (`cell["L"]`, `cell["t"]`, `cell["z0"]`,
   `cell["pwin"]` и т.п.); assert на keys — нет, `json.dump(cellctx)` — нет
   (json.dump идёт только для artifact/rec, a rec строится из скаляров —
   line 1418-1425, cellctx в него не вкладывается), dict-сравнений cellctx —
   нет. Лишний ключ никому не мешает.
3. **S16-синтетика не противоречит.** S16-блок (line ~1830-1897) cell-dict
   вообще НЕ строит: вызывает чистые функции kappa_gate_r61 (сырые dict/list)
   и _analytic_s_floor/s_floor_guard (z0_syn/pwin_syn). cell_id=0 нигде в
   S16-блоке не передаётся (grep cell_id: между line 1743 и 1906 нет
   вхождений) — противоречие с production-ключом исключено сильнее, чем
   заявлено в промте (вообще нет пересечения).

## Фикс 2 (S16d/e) — PASS

1. **Код соответствует заявленному** (AT2e.py ~1865-1884): kl_g = 0.2 все k →
   s_k = |2·0.2 − 1| = 0.6 все k; эмпирический s_floor = [0.25]×9 все k;
   ana_g1 = [0.25]×9 с ana_g1[8] = 0.01 (S16d); ana_g2 = [0.25]×9 с
   ana_g2[7] = 0.01 (S16e). q_s = 1, floor = 1.
2. **Exec-значения** (.venv/bin/python, import AT2e, точные вызовы из кода):
   - S16d: `blocked = True, disagree = [8], noise = [0,1,2,3,4,5,6,7],
     f["8"] = False` (все flags False) — ровно ожидаемое.
   - S16e: `blocked = False, disagree = [7], noise = [0,1,2,3,4,5,6,8]
     (8 ∈ noise, 8 ∉ disagree), f["7"] = False` — ровно ожидаемое.
   - Арифметика: k=8 в S16d: thr_a = 3·0.01·1/1 = 0.03, thr_e = 3·0.25 = 0.75;
     s=0.6 > 0.03 (pass_a) И 0.6 < 0.75 (не pass_e) → расхождение. Остальные
     k: оба порога 0.75 → шумовые.
3. **Семантика TZ r6.1 (б) выдержана.** Расхождение (один порог пройден,
   другой нет): внутриоконное k=8 ∈ {1,2,4,8} → blocked (S16d); внеоконное
   k=7 ∉ окна → report-only, blocked=False (S16e); расхождение не считается
   решательным (flags False — консервативно). Ветка s_k ≤ 0.5 → ни
   расхождения, ни блока, ни шума: `if sk <= KAPPA_ABS: flags=False; continue`
   (line 984-986); внутриоконный случай s=0.5 покрыт S16c (k∈окне: 0.75→s=0.5,
   blocked=False, не в noise/disagree). S16d/e действительно тестируют
   заявленный сценарий (MAJOR-критерий «не тестирует» не срабатывает).
4. **Регрессия S16a/b/c — нет.** Код a/b/c не тронут; exec воспроизводит:
   a: blocked=True, f["1"]=True, noise=[], disagree=[]; b: blocked=False,
   8∈noise, f["8"]=False, disagree=[]; c: blocked=False, f["7"]=True,
   7∉noise, disagree=[]. Лог r5: S16a {'blocked': True}, S16b {'noise':
   [0..8]}, S16c {'flag7': True} — идентично логу r4 (line 27-29 r4 vs 36-38
   r5). Все PASS.

## Смок v3 — PASS

1. **Счётчики (grep results/AT2e/at2e_smoke_r5.log):** "SMOKE PASS" = 21,
   "SMOKE FAIL" = 0; AT2E_SMOKE_DONE (line 50), RUN_RC=0 (line 53).
2. **S16 в логе:** S16d {'blocked': True, 'disagree': [8]} (line 39);
   S16e {'disagree': [7]} (line 40) — совпадает с exec. S16f/S16g per_k_0 =
   2.2737367715686564e-13 (line 41-42); пересчёт: 2·(ULP32·4)²·0.5 =
   2.2737367715686564e-13 — бит-в-бит совпадает (exec).
3. **script_sha:** в логе (line 8) script_sha=b7e938a93812; sha256sum
   experiments/at2/AT2e.py = b7e938a938125450b28a5f7b4f38d68f8541e17db0c649639
   7482c05465a732e — префикс совпадает (код не менялся после билда kernels).
4. **Детерминизм vs r4 (results/AT2e/at2e_smoke_r4.log):** S2_baseline_det
   83d92e415bf2 (r4 line 7 = r5 line 16, идентично); S4_eps0
   5.027096085132937 (≈5.0271e+00, r4 line 19 = r5 line 28); S4_pencil
   0.32223347258468626 (≈3.2223e-01, r4 line 20 = r5 line 29). Нерасширенные
   ветки не тронуты. sha256 самого лога r5: b1d4f04cfc6370fb5c0b... — совпадает
   с префиксом b1d4f04cfc6370fb из промта.

### Замечания (косметика, без влияния на VERDICT)

- Косметика: комментарий к S16d (AT2e.py ~1866) «эмпирика 0.75 — не,
  аналитика 0.03 — да» путает значение порога (3·0.25=0.75) со значением
  s_floor (0.25). Код верен, формулировка комментария вводит в заблуждение.
  Чинить: переписать «эмпирич. порог 3·0.25=0.75 не пройден, аналитич.
  порог 3·0.01=0.03 пройден». Серьёзность: косметика.
- Косметика: промт ревью заявлял «S16d/g-синтетика передаёт cell_id=0 явно»,
  фактический код cell_id в S16 не передаёт вовсе (чистые функции). Не
  противоречие — более сильная изоляция; правка промта не требуется, фиксирую
  расхождение описания с кодом для протокола. Серьёзность: косметика.

MAJOR (каскад cell_id / S16d/e не тестирует сценарий / расходимость
смок-лога с кодом) — не найдены.

## VERDICT: PASS

Оба фикса корректны, каскад чист, смок r5 v3 детерминирован и совпадает с
кодом по всем проверенным значениям. Можно к T4 canary.

DELTA_REVIEW_R5_DONE
