# PROMPT: S11 r2c.3 — code-ревью, РАУНД R4 (минимальный: фикс MINOR-1 в чекере)

Раунд 3 = VERDICT: PASS (`docs/dynamic/S11_R2C3_CODE_REVIEW_r3.md`), один новый
MINOR-1 (неблокирующий): чекер применял к G4a-chain АБСОЛЮТНУЮ статистику
(`identity_max_dev ≤ 1e-3` для bf16), а машину — ОТНОСИТЕЛЬНУЮ (`identity_max_dev_rel
≤ 1e-3`, TZ §6.2(a)); при ненулевом bf16-дифе (другая версия transformers на Kaggle)
годный по машине артефакт блокировался бы чекером → 9-часовой T4-прогон объявлялся бы
«НЕ ГОДЕН». Замеренный bf16-диф в обоих пилотах = 0.0, так что риск теоретический,
но фикс — дешёвый: чекер теперь отражает правило машины.

Изменён ТОЛЬКО один файл: `tools/phi_s11_artifact_check.py` (был `20ae7d0c1a8a79c9`,
тепер `7a2d2dd0fd7abf20`). Остальные файлы не должны
меняться: tools/phi_s11_analysis.py f0acffdeb73acad2, s11_machine_regression.py
f28b02020a7f5a9e, phi_s11_importance.py 374f8ac2d74523a7, s11_pilot_merge.py
db3c5e36fab7d733, kaggle_s11_r2c_full.sh 652f24ec17a6d512, pilot e7ae4e8348e38414,
units b10565b5724a071c.

Чек-лист:
1. **Дифф чекера**: только блок live-цепочки в r2c-проверке — bf16-ветка теперь:
   есть `identity_max_dev_rel` → сравнивается с 1e-3 (относительное, как в машине);
   нет rel-поля → fallback на абсолютное ≤ 1e-3; fp32-ветка — без изменений
   (abs ≤ 0.0). Комментарий ссылается на TZ §6.2(a) и r3 MINOR-1.
2. **Поведение** (синтетика на /tmp, клон full-смоук-артефакта с изменёнными полями):
   - bf16, abs=0.55, rel=5.3e-4 → без БЛОКЕРА (rc=0, «АРТЕФАКТ ГОДЕН»);
   - bf16, abs=0.55, rel=2e-3 → БЛОКЕР (rel > 1e-3);
   - bf16, без rel, abs=0.55 → БЛОКЕР (fallback);
   - bf16, без rel, abs=5e-4 → без БЛОКЕРА;
   - fp32, abs=0.0 → без БЛОКЕРА; fp32, abs=0.55 → БЛОКЕР.
   (Авторы уже прогнали — воспроизведи сам, не доверяй прозе.)
3. **Живой артефакт**: `.venv/bin/python tools/phi_s11_artifact_check.py --json
   /tmp/phi_s11_local/results/theory_phi/s11r2c.json` → «АРТЕФАКТ ГОДЕН» (fp32,
   6248492f36bf0472).
4. **Согласованность с машиной**: для той же синтетики (bf16, abs=0.55, rel=5.3e-4)
   `.venv/bin/python tools/phi_s11_analysis.py --machine r2c --json <синтетика>` →
   G4a_chain=True, tol_kind="relative (TZ §6.2(a))" — то есть чекер и машина теперь
   СОГЛАСНЫ на границе.
5. **Нет других изменений** в чекере (структура r1/r2c-блоков, multiset-dev, axis-проверки
   — как в r3).

Файл: `docs/dynamic/S11_R2C3_CODE_REVIEW_r4.md` (короткий, инкрементальный). Финал:
`VERDICT: PASS|REVISE|FAIL` и маркер `REVIEW_R2C3_DONE` ПОСЛЕДНЕЙ строкой.
Правила: модели не грузить; файлы репо не менять (кроме /tmp); сомнение → STOP + NOTES.
