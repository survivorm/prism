# PROMPT: S11 r2c.3 — focused code-ревью (diff поверх PASS r1)

Ты — внешний ревьюер. Проверь ДОКЛАДАННОЕ (не интерпретируй). Результат — ТОЛЬКО в файл
`docs/dynamic/S11_R2C3_CODE_REVIEW_r1.md` (инкрементальная запись: после каждого чек-пункта
дописывай строку `## P<N> ... PASS|FAIL` — если ты умрёшь, частичный результат сохранится).
Финал: `VERDICT: PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.

## Контекст (1 абзац, достаточно)

S11 r2c — прибор «φ: important vs close токены при равном числе видимых». В r2c.1/r2c.2
механизм перестановки (ось A) делал `torch.gather(p, 2, gidx)` — по СТРОКАМ (query):
p′[i,j]=p[plan[i,j],j] — вероятность другой строки на том же ключе. Описание TZ
(TZ_S11_fix_r2c.md §2/§2.2/§3.1) требует «перестановка не меняет веса, только спаривание»
— это gather по dim 3 (КЛЮЧАМ): p′[i,j]=p[i,plan[i,j]], мультимножество весов строки
строго сохраняется. Дефект пойман не-вакуумным multiset-контролем (dev до 1.0; старый
контроль мерил строку 0 — вакуумен). Решение пользователя: вариант (a) — привести механизм
к тексту TZ. Ревизия r2c.3: фикс в пилоте и стадии + U2b + merge-скрипт + фикс T4-обёртки.
Базовое ревью r1 (PASS, 4 MINOR — применены) — `docs/dynamic/S11_R2C_CODE_REVIEW_r1.md`.

## Файлы под ревью (проверь sha256 ДОЧИСЛА первым делом; все — untracked, git diff не существует)

| файл | sha256 (16hex) |
|---|---|
| experiments/_audit_checks/phi_s11_pilot_r2c.py | e7ae4e8348e38414 |
| experiments/_audit_checks/phi_s11_importance.py | 47dc090ee040ac38 |
| experiments/_audit_checks/s11_units.py | b10565b5724a071c |
| experiments/_audit_checks/s11_pilot_merge.py | 313dc552473bb97a |
| tools/kaggle_s11_r2c_full.sh | 388cdd03f7efa2a0 |
| docs/TZ_S11_fix_r2c_r2.md | 85d785b082d821fe |
| docs/dynamic/S11_R2C_SELF_AUDIT.md | 031ab1f0e1cb33f9 |

Смоук-артефакты (финальный код, 30.11): mode 8 — /tmp/phi_s11_local/results/theory_phi/s11r2c.json
(перезаписывается full-смоуком; текущий на диске = full-смоук, sha16 5f615f410f738619,
stage_sha256_16 bf573d7c51754cb7). PILOT_REF: merged r2c.3 a5f76015dff029b7, n_model 26/40/40.
TZ-ревью: PASS (r5, docs/dynamic/TZ_S11_R2C_R2_REVIEW_r5.md).

## Чек-лист (бюджет ~5 мин на пункт; модели НЕ грузить, кроме P3)

**P1. dim-3 фикс в пилоте** (`phi_s11_pilot_r2c.py::_perm_attention`):
- gather по dim 3, fallback `cols` (тождественно по ключам);
- вне носителя строго 0 (`* car`);
- identity-режим (mode != "perm") — математика не тронута;
- самозапроверка: выпиши формулу p_new[i,j] и проверь, что мультимножество строки на носителе
  сохраняется ТОЧНО (в т.ч. в bf16 — gather без арифметики).

**P2. dim-3 фикс в стадии** (`phi_s11_importance.py::_r2c_perm_attention`): то же +
- multiset-контроль — по всем строкам с ≥2 слотами (не строка 0);
- `live_id_eager_rel` считается и агрегируется в `r2c.live.identity_max_dev_rel`;
- docstring фиксирует ревизию (dim 2 → dim 3).

**P3. U2b ловит регрессию** (`s11_units.py`):
- запусти `.venv/bin/python experiments/_audit_checks/s11_units.py` → S11_UNITS_OK, U2B_OK;
- СДЕЛАЙ Копию пилота в /tmp, в копии верни `gather(p, 2, ...)` + `rows`-fallback,
  и проверь что U2b-ассерт (перенесённый в копию юнитов) ПРОВАЛИВАЕТСЯ — т.е. тест
  действительно ловит dim 2 (это критично: тест, который не ловит регрессию, — декорация);
- проверь, что expected в U2b собран правильно (per-row gather по ключам, mask, scaling=1.0).

**P4. s11_pilot_merge.py** (новый файл):
- сверь логику с merge'ом r2c.1/2 (sd_max = max по платформам на (модель, носитель) +
  P34_minus_P25; n_model = мин n∈[8,40] с mde_perm(n,8,sd)≤0.03 И mde_t(n,sd)≤0.03, иначе 40;
  mde_perm = 2.4866*sd*sqrt(1+1/8)/sqrt(n); mde_t = (t.ppf(0.95,n-1)+0.8416)*sd/sqrt(n));
- ассерты на маркеры/платформы/P/seed_base; _san + dump_json_atomic;
- проверь формулы против tools/phi_s11_analysis.py (MDE из данных прогона — те же коэффициенты).

**P5. tools/kaggle_s11_r2c_full.sh** (фикс):
- SHA_STAGE считается ДО сборки из ТОГО ЖЕ concat, что в run_s11_local.py
  (`lib + "\n\n# ---------------- стадия ----------------\n" + stage`) — сверь строку с
  run_s11_local.py; builder assert-ит совпадение;
- ALREADY-чек теперь видит непустой SHA_STAGE (до пуша);
- ok-check: явные конъюнкты (marker_ok/errors_ok/models_ok/docs_ok) — нет ли operator-precedence;
- коды возврата 0/2/3/1, строки S11R2C_T4_*; dry-run проходит.
- проверь: `bash tools/kaggle_s11_r2c_full.sh --dry-run` → S11R2C_T4_DRY_OK.

**P6. PILOT_REF стадии** (обновлён на merge r2c.3, 30.11):
- path = results/local_probe/s11_pilot_r2c.json; sha256 = a5f76015dff029b734c42ff9f5f97d42a5820adedf39ae3853e8e8167e99f900
  (сверь с файлом на диске);
- sd_perm = sd_max.perm_w4 (0.0579/0.1056/0.0712), sd_shape = sd_max.P34_minus_P25
  (0.0457/0.0242/0.0972), n_model = 26/40/40 — из merged-артефакта (сверь);
- имена моделей (gpt2-124M/opt-125m/SmolLM2-1.7B) мапятся с gpt2/opt/smol;
- стадия НЕ читает пилот-файл в рантайме (только provenance) — подтверди по коду;
- самозапроверка пилота r2c.3 (TZ §4): выполнима по полям — сверь, что поля есть в
  pилотных артефактах (per_doc.*.phi 7 ключей, contrast_* 4).

**P7. TZ-ревизия `docs/TZ_S11_fix_r2c_r2.md`**:
- факт-часть (§0): dim2/dim3 семантика, dev=1.0, вакуумный контроль — совпадает с кодом и
  само-аудитом (числа не из прозы);
- §1: новый механизм — совпадает с фактическим кодом (dim 3, cols);
- §3: «act/ось B не зависят от dim» — проверь по коду (identity-forward без перестановки;
  контрасты пар без перестановок);
- §4/§6: самозапроверка (act/ось B до 4 знаков vs pилот r2c.1/2) — выполнима и зафиксирована;
- §7: публикация обоих вердиктов (r2c.1/2 = dim-2 механизм; r2c.3 = действующий) — правило
  AGENTS.md п.10 соблюдено.

**P8. Нет побочных изменений** (состояние после r1-ревью + его MINOR-фиксы, 30.11):
- tools/phi_s11_analysis.py: текущий sha 19fc89deae0ec634; в r1 было 1d63314247535890 —
  diff должен быть ТОЛЬКО r1-MINOR/N3-фиксами: g7_dose_check — отдельные причины по
  подкритерию, G4a_chain(bf16) — relative identity_max_dev_rel ≤1e-3 (fallback abs +
  tol_kind), _is_num() (bool/NaN/inf) в contrasts_n/med_arm; ничего другого;
- tools/phi_s11_artifact_check.py: 7453e0757bd78640 — без изменений с r1 (сверь);
- experiments/_audit_checks/run_s11_local.py: 6a6d9fd8c4bbe4aa; в r1 было 14a3e5e231a98c4b —
  diff ТОЛЬКО P7-фикс: PHI_STAGE_SHA = реальный sha256[:16] ячейки (был 'local');
- s11_machine_regression.py — запусти (ожидаемо S11_MACHINE_REGRESSION_OK, ~2 мин);
- юниты (P3) + смоук-артефакт: чекер `tools/phi_s11_artifact_check.py --json
  /tmp/phi_s11_local/results/theory_phi/s11r2c.json` → АРТЕФАКТ ГОДЕН; машина
  `tools/phi_s11_analysis.py --machine r2c <артефакт>` → 5 гейтов True, multiset_dev=0.0,
  ось A=H_alloc, ось B=T35_shape (проверено автором 30.11 на full-смоуке 5f615f410f738619 —
  перепроверь).

## Формат

`## P1 ... PASS` / `FAIL (причина, строка кода)` / `NOTE: ...`. MAJOR = блокирует;
MINOR = поправить до основного прогона; NOTE = зафиксировать. В конце:
`VERDICT: PASS|REVISE|FAIL` и `REVIEW_R2C3_DONE`.

Правила: ничего не грузи (модели), кроме P3 (только gpt2 не нужен — U2b модель не требует;
если что-то требует модели — SKIP с пометкой). Не меняй файлы (кроме копий в /tmp).
Сомнение → STOP + запись в NOTES-секцию.
