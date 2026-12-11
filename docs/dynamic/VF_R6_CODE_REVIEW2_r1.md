VERDICT: PASS (итог в конце)
(ревьюер: round 2, объект experiments/e16/vf_gen_r6_t4.py, machine_subrevision=r6-fix1)
Объект sha256 c5e4ec27… (727 строк; коммит d563c16, worktree чист).
Раунд-1 файл проверен на диске: sha 3ea2cf70…, VERDICT: REVISE, маркер VF_R6_CODE_REVIEW_DONE в последней строке.

## П1 (P1-1/P1-2: ANCHOR/NUM_RE + meta) — ПОДТВЕРЖДЕНО
- r6:62 `ANCHOR = 'ответ:'` = r5:78 побитово; r6:63 `NUM_RE = r'-?\\d+(?:\\.\\d+)?'` = r5:77 побитово (grep обоих файлов).
- Тела fold/answer_line/extract/score/looped побитово = r5 (кроме docstring'ов); `extract` regex `^ответ\\s*:\\s*` тот же.
- Meta extraction_spec правдив: 'последняя строка с якорем «ответ:»' (с двоеточием), 'num: как r5 F3: последнее вхождение, точное float-равенство' — соответствует коду.
- designed exec: score('Ответ: 1,5','1.5','num')==(False,False) [r5-поведение]; score('Ответила: Париж','Париж','str')==(False,True) F2; answer_line('ответ Париж')=None — строки без двоеточия НЕ якорь, как в r5.

## П2 (P1-3: eff_correct во всех агрегациях) — ПОДТВЕРЖДЕНО
- r6:164-168 `eff_correct(rec, judge_on) = raw_correct OR (judge_on AND judged_correct)` — единая точка.
- grep `\.get(key)` = 0 вхождений. Все агрегации карт через eff_correct(r, G_JUDGE):
  r6:597 acc_c (print), r6:598 nb, r6:630 labels -> n_break_b2/binom_p/Q1/Q2, r6:675 acc_b2, r6:676 acc_rn (F1), r6:687 accs -> ART['acc'].
- Короткая замыкаемость на raw_correct=True исключает break для raw-correct записи при G_JUDGE=true независимо от отсутствия поля judged_correct.
- designed exec: здоровая карта (8 raw-correct записей без поля judged_correct) judge_on => n_break=0 (ранее |S_fp|); rescued (raw=F,judged=T) => True; wrong => False; judge_off => raw-only побитово r5.
- Остаточные `.get('judged_correct')` (r6:530/539/548/595) — rescue-счёты/ S_fp_jud (raw OR judged), не break-агрегации ✓.
- P2-2: печатаемая acc_c (r6:597) = та же функция, что ART — «два числа» устранено; judged_states_gold осталась аддитивной записью (r6:586), не числом акка ✓.

## П3 (P2-3: F8 => dump + sys.exit(3)) — ПОДТВЕРЖДЕНО
r6:496-502: mismatch double-gen -> ART['f8_determinism_ok']=False, dump('F8 fatal') ДО FATAL-печати и sys.exit(3) — r5-мандат восстановлен. SystemExit проходит через `except SystemExit: raise` (r6:721) — CRASH-ветка не затирает rc=3. r5:299-311 сравнено: семантика (FATAL+артефакт+exit(3)) восстановлена, trackio-лог р5 отсутствует по заявленному правилу Kaggle ✓.

## П4 (новые поломки фиксов) — НЕ НАЙДЕНО
- r6-путь с ANCHOR='ответ:': статик-гейты r6 (26) ⊇ всех r5-гейтов с теми же expected (11 ext/fold + 4 loop + auc + binom), добавлены 6 G-jp + 3 G-fq — сверено построчно с r5:141-188. Looped-канал (c) `startswith(ANCHOR)` теперь = r5-поведение (только 'ответ:…').
- div-by-zero: новых мест нет. se_auc под `if Aq is not None`, а AUC None <=> m_pos==0 или n_neg==0 (r6:598-601); acc_c под `if res else None`; acc_fp_* под `if n_att`; text_agree под `if S_fp`; smoke-цена под max(1, n_items).
- judged_states_gold не потеряна: r6:586, пишется в rec карт и уходит в ART['gens_cards'] ✓.
- r7-ветка: whitelist `A.bank_canon_sha in ('', BANK_V31_CANON_SHA)` иначе FATAL+exit(2); пустой sha подставляется frozen-константой (не argv) — подмен нет. out-подстановка (r6-дефолт -> vf_gen_r7_t4.json) срабатывает только при rev=r7 И дефолтном пути; явный --out пользователем не переподставляется (это его выбор). r7 + r5-банк-файл -> assert canon (CRASH-ветка, артефакт со статусом crash), не тихая подмена.
- machine_subrevision='r6-fix1…' в ART.meta (r6:304-308) ✓; коммит d563c16 ДО возможного прогона (G7: коммит -> прогон) ✓.

## П5 (своя exec-верификация, вывод)
- `python3 -m py_compile experiments/e16/vf_gen_r6_t4.py` -> OK (rc=0).
- импорт-гейт (sys.argv=['x'], exec_module): IMPORT_OK; `run_static_gates()` -> `@@LINE GATES_OK | 26 gates before any numbers` (все assert прошли).
- designed eff_correct: TEST1 здоровая карта judge_on n_break=0; TEST2 rescued=True; TEST3 wrong=False; TEST4 judge_off raw-only=False; TEST5 judge_off rawok=True.
- designed ANCHOR/NUM_RE: TEST6 score('Ответ: 1,5','1.5','num')=(False,False); TEST7 score('Ответила: Париж','Париж','str')=(False,True); TEST8 answer_line('ответ Париж')=None.
- designed r7: `--rev r7 --bank-canon-sha deadbeef…` -> FATAL-строка + rc=2 (SystemExit.code=2).

## ИТОГ
Все 3×P1 + 4×P2 раунда 1 подтверждены исправленными; новых поломок фиксов не найдено. Мелких замечаний для коммита нет (коммит d563c16 уже содержит фиксы и committed ДО прогона).
VERDICT: PASS
VF_R6_CODE_REVIEW2_DONE
