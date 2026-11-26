# ПРОМПТ: внешнее ревью SELF-CHECK артефакта AT2e r6.5/r6.6 (ночная работа)

Ты — внешний ревьюер. Директория: /home/survivor/work/prism. Только чтение/grep/python
≤ 60 с на команду; **forward/GPU НЕ делать**; ничего не менять.

## Ревьюируемые

- `results/_audit_checks/at2e_r65_selfcheck.json` (проверяемый артефакт; sha256[:16]
  `7e628db5afdf3131`, marker `AT2E_R65_SELFCHECK_DONE`)
- Скрипт: `experiments/_audit_checks/at2e_r65_selfcheck.py` (sha256[:16] `10d5c21984eb5379`)
- Отчёт: `docs/dynamic/AT2e_OVERNIGHT_SELF_REVIEW.md`
- Источники: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.{json,log,manifest.json,_summary.json}`,
  `results/AT2e/at2e_smoke_r6_5.json`,
  `results/kaggle_out/at2e-t4-main/results/AT2e/at2e_s1_r6_4.json`,
  `experiments/at2/at2e_artifact_summary.py`, `experiments/kaggle_at2e/at2e_t4_main.py`

## Проверки — ровно 8 (по одной строке на каждую)

1. **Провенанс:** artifact sha16 = `7e628db5afdf3131`, `script_sha256` в артефакте =
   фактическому sha256 скрипта, marker присутствует, статус ok, JSON без NaN/Infinity
   (структурно, не grep — base64-векторы дают ложные срабатывания).
2. **C1 истинность:** пересчитай sha256 артефакта r6.5 и md5 лога r6.5 и сравни с
   `manifest.artifact_sha` / `manifest.log_sha`; сверь `script_sha` (manifest vs header).
   C1-блок артефакта говорит правду? OK/FAIL + числа.
3. **C2 независимость:** возьми 3 случайные клетки (включая одну `null c10x`) и сам
   пересчитай `A_Q = 100*#{A_sham < A_real}/3` по `stage1d.sham_fpr.ascents`; сверь с
   артефактом (`A_Q` клетки) и с блоком C2. Также пересчитай `cos_gate` = p90 всех
   `cos_sham` (60 значений) и сверь с `0.24865531…`. OK/FAIL.
4. **C5 корректность (главное):** проверь по коду `experiments/kaggle_at2e/at2e_t4_main.py`,
   что (а) `sham_ascents` делает `N_ASCENT` шагов подъёма при t′ и `A_sham` = λ ПОСЛЕ
   подъёма / λ(B0max;t′); (б) `A_real` = `A_transfer` = λ(v*(t);t′)/λ(B0max;t′) — перенос
   БЕЗ подъёма; (в) `cand_lam_tprime[:32]` — это λ(B0_j;t′) ДО подъёма, и формула λ та же,
   что у `b0max_lam_tprime` (сверь `lam_obj` в `ascent` и `lam_k1_p` в `stage_1d`:
   `Dden = a*a*tau*eps0` vs `Dden_p = a_p*a_p*TAU_PRIMARY*eps0` — равны ли константы
   `EPS_ASCENT_TAU` и `TAU_PRIMARY`?). Верен ли поэтому вывод «опубликованный A_Q=0
   структурно ожидаем из-за асимметрии усилия»? OK/FAIL.
5. **C5 числа:** пересчитай `A_start[0]` для 2 клеток = `cand_lam_tprime[start_idx]/b0max`
   при `start_idx` из `sham_fpr.ascents`; проверь, что `A_start[0] = 1.0` (старт №1 = B0max)
   и что `A_Q_fair ≤ 66.7` структурно (потолок), а также что «A_real — минимум fair-пула»
   верно для 17/20 (пересчитай счёт). Биномиальный p (n=20, p0=0.25, X≥17) ≈ 3e-8? OK/FAIL.
6. **Честность границ:** отчёт §4 не выдаёт непроверенное за проверенное; утверждение
   «вердикты r6.5 не меняются, машина r6.5, 0 forward» соответствует артефакту
   (в артефакте нет пересчёта вердиктов); блок `c5_fair_aq` помечен report-only, а не гейтом
   (гейт `c5_fair_aq_report` проверяет только согласованность шкалы λ). OK/FAIL.
7. **Находка 2 (MINOR) реальна:** в трёх файлах действительно есть комментарий
   `# m2: c3/c11 (A_real = старт)` на указанных строках (`AT2e.py:1200`,
   `at2e_t4_main.py:1233`, `at2e_t4_canary.py:1233`), и он противоречит `A_real = A_transfer`
   (строка 1310/эквивалент)? Обоснование «не правим сейчас, т.к. sha скрипта запинен в
   manifest r6.5 (`a6378c51…`)» проверяемо (сверь manifest.script_sha)? OK/FAIL.
8. **Нет ли переобещания:** не утверждает ли отчёт/артефакт больше, чем даёт диск
   (например, «перепроверен сам T4-прогон»)? Найди любые такие места. OK/FAIL.

## Формат (жёстко)

Не более 20 строк:
`1..8. <OK|FAIL> <одна фраза + число>`
`ИТОГ_SELFCHECK: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT2E_SELFCHECK_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
