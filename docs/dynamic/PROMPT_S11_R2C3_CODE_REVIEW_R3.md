# PROMPT: S11 r2c.3 — focused code-ревью, РАУНД R3 (верификация MAJOR-2)

Ты — внешний ревьюер кода, раунд 3. Раунд 1 (MAJOR-1 ok-check 18→26, MINOR-1 multiset
[0]→max, NOTE — устранены; раунд 2 подтвердил: F-MAJOR-1 RESOLVED, F-MINOR-1 RESOLVED)
оставил **MAJOR-2** (из P8 r1, не закрыт в r1-ответке): bf16-детект в машине/чекере не
срабатывает — стадия пишет `str(model_dtype(model))` = `"torch.bfloat16"`, а детект ищет
подстроку `"bf16"`, которой в "bfloat16" нет → bf16-ветка G4a_chain (rel ≤1e-3, TZ §6.2(a))
недостижима на T4; чекер ставит tol=0.0 вместо 1e-3.

Устранено (30.11):
- `tools/phi_s11_analysis.py`: `_dt = str(m.get("dtype","")).lower(); is_bf16 = ("bfloat" in _dt)
  or ("bf16" in _dt)` (комментарь с указанием MAJOR-2);
- `tools/phi_s11_artifact_check.py`: то же для `tol`;
- `experiments/_audit_checks/s11_machine_regression.py`: новый R3-кейс 3.9 — синтетика с
  dtype="torch.bfloat16", identity_max_dev=0.4 (НЕ проходит fp32-ветку <=0.0),
  identity_max_dev_rel=5e-4 → ожидание G4a ok=True, tol_kind="relative (TZ §6.2(a))".

Файлы (sha256 16hex, сверь первым делом):
- tools/phi_s11_analysis.py — `f0acffdeb73acad2`
- tools/phi_s11_artifact_check.py — `20ae7d0c1a8a79c9`
- experiments/_audit_checks/s11_machine_regression.py — `f28b02020a7f5a9e`
- неизменённые: phi_s11_importance.py 374f8ac2d74523a7, s11_pilot_merge.py db3c5e36fab7d733,
  tools/kaggle_s11_r2c_full.sh 652f24ec17a6d512, pilot e7ae4e8348e38414, units b10565b5724a071c.

Чек-лист:
1. **MAJOR-2 (машина)**: нормализация dtype в tools/phi_s11_analysis.py; проверь, что
   ветки G4a_chain не тронуты кроме детекта (rel ≤1e-3 / absolute_fallback / absolute).
   Проверь на живых строках: для "torch.bfloat16" → is_bf16=True; "torch.float32" → False;
   "bfloat16" → True; "bf16" → True.
2. **MAJOR-2 (чекер)**: то же в tools/phi_s11_artifact_check.py (tol 1e-3 для bf16).
   Проверь, что чекер на T4-артефакте применит tol=1e-3 (синтетика: JSON с dtype
   "torch.bfloat16", identity_max_dev=5e-4 → без БЛОКЕРА; identity_max_dev=2e-3 → БЛОКЕР).
3. **Регрессия**: `.venv/bin/python experiments/_audit_checks/s11_machine_regression.py` →
   S11_MACHINE_REGRESSION_OK, включая «R3 bf16 (torch.bfloat16) -> rel-ветка: G4a ok=True,
   tol_kind=relative». Проверь, что кейс ЛОВИТ старый детект: временно (копия в /tmp)
   верни `is_bf16 = str(...).find("bf16") >= 0` в копию машины и убедись, что кейс падает
   (AGENTS.md п.2: exec/копия, не глаза).
4. **Нет побочных изменений**: diff машины/чекера — только детект (+комментарии);
   diff регрессии — только кейс 3.9; остальные файлы — не тронуты (sha).
5. **Живой артефакт**: чекер + машина r2c на /tmp/phi_s11_local/results/theory_phi/s11r2c.json
   (full-смоук 6248492f36bf0472) → АРТЕФАКТ ГОДЕН, 5 гейтов True (fp32-ветка: tol_kind=absolute,
   ident=0.0 — поведение для fp32 не изменилось).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r3.md` (инкрементально). Финал: `VERDICT:
PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы репо не менять (кроме /tmp-копий); сомнение → STOP + NOTES.
