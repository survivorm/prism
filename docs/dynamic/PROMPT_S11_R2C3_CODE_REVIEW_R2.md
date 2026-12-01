# PROMPT: S11 r2c.3 — focused code-ревью, РАУНД R2 (проверка устранения)

Ты — внешний ревьюер кода, раунд 2. Раунд 1 (`docs/dynamic/S11_R2C3_CODE_REVIEW_r1.md`,
VERDICT: REVISE; P1–P4/P6–P8 PASS, P5 FAIL) дал: MAJOR-1 (ok-check обёртки зашит на
n_docs_r2c=18, прогон 26), MINOR-1 (агрегат multiset_dev — только [0] из 3 носителей),
NOTE (мёртвый np-импорт в merge; мёртвый `[[ $? -ne 0 ]]` в обёртке). Все устранены.

Проверь (файлы — sha256 16hex, сверь первым делом):
- tools/kaggle_s11_r2c_full.sh — `652f24ec17a6d512` (изменён: ok-check/шапка/мёртвый чек)
- experiments/_audit_checks/phi_s11_importance.py — `374f8ac2d74523a7` (изменён: MINOR-1 фикс)
- experiments/_audit_checks/s11_pilot_merge.py — `db3c5e36fab7d733` (изменён: np-импорт убран)
- остальные (pilot e7ae4e8348e38414, units b10565b5724a071c, TZ 85d785b082d821fe) — не должны
  меняться.

Чек-лист:
1. **MAJOR-1**: ok-check в tools/kaggle_s11_r2c_full.sh сравнивает n_docs_r2c с NM_GPT2/
   NM_OPT/NM_SMOL (те же переменные, что в env cell1); шапка 26/40/40; прогони
   `bash tools/kaggle_s11_r2c_full.sh --dry-run` → S11R2C_T4_DRY_OK. Прогони обёртку на
   СОЗИДАННОМ тестовом артефакте в /tmp (подставь JSON с n_docs_r2c 26/40/40 + S11_DONE +
   3 модели, вызови тот же python-чекер с аргументами 26 40 40) → exit 0; и с 18/40/40 →
   exit 1 (т.е. чекер реально реагирует).
2. **MINOR-1**: в phi_s11_importance.py `agg["live"]["multiset_dev"]` — max по ВСЕМ элементам
   live_multiset (3 носителя), не [0]. Проверь на живом смоук-артефакте (см. ниже):
   perm_meta.multiset_dev == max по всем докам и носителям сырых live_multiset (пересчитай
   вручную из артефакта).
3. **NOTE**: np-импорт убран из s11_pilot_merge.py (прогони `.venv/bin/python
   experiments/_audit_checks/s11_pilot_merge.py --help` нет — просто `python -m py_compile`
   + grep "import numpy" — нет); мёртвый `[[ $? -ne 0 ]]` убран из обёртки.
4. **Регрессии**: `.venv/bin/python experiments/_audit_checks/s11_units.py` → S11_UNITS_OK;
   смоук-артефакт (full, на диске в /tmp/phi_s11_local/results/theory_phi/s11r2c.json —
   sha16 из лога /tmp/s11_smoke_r2c_full_final2.log): чекер → АРТЕФАКТ ГОДЕН; машина r2c →
   5 гейтов True (G4a_chain=True), ось A=H_alloc, ось B=T35_shape.
5. **Глобально**: нет ли новых отклонений в diff'е (pilot/units/TZ не тронуты; merge —
   только импорт; стадия — только multiset_dev-агрегат; обёртка — только ok-check/шапка/
   мёртвый чек).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r2.md` (инкрементально: `## F-MAJOR-1 ...
RESOLVED|NOT-RESOLVED` и т.д.). Финал: `VERDICT: PASS|REVISE|FAIL` и маркер
`REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы не менять (кроме /tmp); сомнение → STOP + NOTES.
