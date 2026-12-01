# Промт внешнего ревью S11 r2c (код) — r1, актуальный код после фикса агрегата

Ты — внешний ревьюер. Ты НЕ писал этот код и НЕ видел сессию. Проверяй по файлам, не по словам.
**Критерий STOP:** сомнение в корректности → STOP + запись в NOTES (не «почти проходит»).

## Файлы ревью (sha256 — ПРОВЕРЬ сначала, иначе ревью невалидно)

| файл | sha256 |
|---|---|
| experiments/_audit_checks/phi_s11_importance.py | b2d71da51159f6d82b1a6f4f80470b6b94f138f996bf4273ec988a0f5111339b |
| tools/phi_s11_analysis.py | 1d633142475358904720a0185a33b26fa08ebe715ae43fe697a22815c4ffac23 |
| tools/phi_s11_artifact_check.py | 7453e0757bd78640457b0befe212cbb5a8dc07e78505a16ff5cfcbedfb9c944f |
| experiments/_audit_checks/run_s11_local.py | 14a3e5e231a98c4b27e65664c7ef8649f4c1feb47eca7f48744318cf8e192586 |
| experiments/_audit_checks/s11_units.py | 619e1fe4b88df02140bf6a6a53079166914f27ed0fcb060fc8fea5a1fa0b62b1 |
| experiments/_audit_checks/s11_machine_regression.py | aba94e6f74f6ffad96bc9988b664a8a3ce57f55fb8b486f8572a4050898ec046 |
| docs/dynamic/S11_R2C_SELF_AUDIT.md | decf5e82423cea14dc543b3b00366bd6030f917031083c4abf05d3985119ac24 |

Файлы НЕ в git (untracked) — НЕ используй git diff для них. TZ: `git show 1d7a0b2:docs/TZ_S11_fix_r2c.md`.

## Канон

- TZ (спека r2c, §2–§9): `git show 1d7a0b2:docs/TZ_S11_fix_r2c.md`
- Пилот (исполнен, STOP PASS): results/local_probe/s11_pilot_r2c.json
  (sha d2b588a859c2e18ef96c3a1c749d040137188e28c9951a98bd60081d31427c5d)
- Само-аудит (10 пунктов + 4 решения): docs/dynamic/S11_R2C_SELF_AUDIT.md
- Смоук-артефакт (gpt2-124M, CPU fp32, S11_DONE): /tmp/phi_s11_local/results/theory_phi/s11r2c.json
  (log: /tmp/s11_smoke_r2c_full.log)
- Референс r1: results/kaggle_out/phi-s11/results/theory_phi/s11.json
  + published-анализ results/local_probe/s11_analysis.json

## Обязательные проверки (10 пунктов — всё остальное — на усмотрение, NOTE)

**Стадия (phi_s11_importance.py, только r2c-часть):**
1. `fwd_r2c` self-contained: try/finally восстанавливает `config._attn_implementation` после
   ЛЮБОГО forward; других точек записи `_attn_implementation` в стадии нет.
2. Механизм перестановки `prism_perm` — дословно пилота (phi_s11_pilot_r2c.py):
   `p = softmax(qk·scale + mask)` ПО СЛОЮ, `gather` по плану, `*carrier` (вне носителя строго 0),
   guard-ы (check_ms, T, план -1 вне носителя).
3. `r2c_doc_pass`: live-контроли (identity≡eager, multiset_dev), act/perm на строках
   i≥ROWMIN_arm, контрасты на общих строках i0=max(ROWMIN_a,ROWMIN_b), сиды планов
   crc32(док) % 2^31 + 17, новый rng на (док, носитель).
4. `r2c_aggregate`: Z=mean(z)·√n, Z_norm=Z/√(1+1/P), Δ=median_d, sd_perm — пул всех перм-φ
   (дословно пилота), perm_meta ровно 8 полей, deg_frac — дескриптор (TZ §3.3).
5. `_plans_sha256` хэширует ФАКТИЧЕСКИЕ статистические планы (тот же perm_plan/сиды/P),
   live-план (seed 0) не входит (задокументировано); читает T из `per_doc[d]["r2c"]["T"]`.
6. Режимы "8" vs "full": r2c-пул = TEXTS / R2C_DOCS[:n_model], пересечение имён пусто;
   fp32: gpt2 всегда, остальные только "full"; доза-лестница (gpt2 × DOSE_DOC T=126,
   seed 1700+f·100) — условие запуска корректно в обоих режимах.
7. Провенанс main(): s11_version, r2c_mode, arms_r2c, rows_phi_from, n_model, pilot_ref
   (путь+sha), mde_inputs, seed_r2c; JSON — allow_nan=False, атомарная запись.

**Машина (tools/phi_s11_analysis.py):**
8. Запусти регрессию (без моделей, минуты):
   `.venv/bin/python experiments/_audit_checks/s11_machine_regression.py`
   — обязан быть PASS всех 17 проверок (S11_MACHINE_REGRESSION_OK). Это покрывает:
   r1 битово vs published; r1b («не идентифицировано», без «не подтверждена»);
   ВСЕ ветки r2c-дерева, включая агрегат 2/3+гейт-провал → «модельно-зависимо».
   Плюс сам проверь формулы MDE (mde_80_perm/t/sign), p = 1−Φ(t), G7_dose вне gates.
9. Смоук-артефакт: запусти checker
   `.venv/bin/python tools/phi_s11_artifact_check.py --json /tmp/phi_s11_local/results/theory_phi/s11r2c.json`
   (ожидается «АРТЕФАКТ ГОДЕН») и машину r2c на том же артефакте (гейты True, осьA H_alloc,
   осьB T35_shape, G7_dose ok=False публикуется, ИТОГ «вердикта нет: меньше 2 моделей»).
   Сверь числа с артефактом (Z, Δ, sd, mde) — провенанс.
10. Self-audit (docs/dynamic/S11_R2C_SELF_AUDIT.md): 10 пунктов AGENTS.md + 4 решения
   (DOSE_DOC=chat_pair, MDE из данных прогона, G7_dose не в gates, deg_frac-дескриптор) —
   каждое решение сверь с TZ (§6.2, §6.3, §3.3, §2.2).

## Формат (ФАЙЛ, писать ПОЧТОВИКОМ — после каждого блока дописывай, не держи в памяти)

`docs/dynamic/S11_R2C_CODE_REVIEW_r1.md`:
1. заголовок + таблица sha256 (проверены на старте) + `git show 1d7a0b2` TZ sha;
2. по каждому из 10 пунктов: `PASS | MAJOR | MINOR | NOTE` + цитата строк кода (файл:строки);
3. MAJOR — что ломает + как воспроизвести (одна команда);
4. `## NOTES` — всё, что за пределами 10 пунктов, но не прошло STOP-критерий;
5. `VERDICT: PASS|REVISE|FAIL` — предпоследняя строка;
6. `REVIEW_R1_DONE` — последняя строка.

Бюджет: одна проверка >5 минут → NOTE «не проверено, причина» и дальше. НЕ запускать
прогоны моделей. Записывать файл после КАЖДОГО пункта (append) — если сессия прервётся,
на диске остаётся пройденное.
