Ты — внешний ревьюер кода в /home/survivor/work/prism. Реплай R1: ревью КОДА s11_v3_probe_r7.py
(+ смоук-артефакта) против замороженного ТЗ. Disk-only; модель НЕ загружать; сеть не трогать.

## ЖЁСТКИЕ ОГРАНИЧЕНИЯ ВЫВОДА
- НИ ОДНО сообщение длиннее 1500 символов; цитаты в ответы ≤2 строки с файл:строка.
- Файл ревью пиши ЧАСТЯМИ с самого начала (скелет — сразу после sha-гейта; дальше append).
- Маркер `S11_R7_CODE_REVIEW_R1_DONE` — ТОЛЬКО последней строкой последнего write при заполненном
  VERDICT; в скелете маркера быть НЕ должно.
- Tool-вызовов ≤ 28; чтения — `sed -n 'A,Bp'`/`grep -n` с ограничением; весь файл не cat.ать.
  РАЗРЕШЕНО исполнять: `.venv/bin/python experiments/_audit_checks/s11_v3_probe_r7.py --self-check`
  (без модели), `--reanalyze /tmp/s11_r7_smoke_artifact.json --reanalyze-out /tmp/rr.json`,
  и короткие disk-only python-сниппеты на артефактах.
- В русские фразы не вставлять CJK; после каждого write `grep -nP "[\x{3000}-\x{9fff}]"` файл.

## Объекты и sha-гейт (раздел 0)
- Код: `experiments/_audit_checks/s11_v3_probe_r7.py` sha256 префикс `e95e76bb73c5918b` (2052 стр).
- ТЗ (норматив, заморожен): `docs/TZ_S11_R7_GRAFT.md` sha256 `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7` (v6).
- Смоук-артефакт (3 дока, статус ok_smoke): `/tmp/s11_r7_smoke_artifact.json`; reanalyze-выход
  исполнителя: G7_8 ok=True max_abs_diff 0.0.
- Переносимая база: `experiments/_audit_checks/s11_v3_probe_r6.py` (r7 импортирует её как модуль).

## Чек-лист (сверка код ↔ ТЗ; numbers-first, «проза кода» не аргумент)
1. §2.1 графт: донор argmax[1,223] (tie меньший); пробы ≤4, приоритет = базовый NEW-8 предикат,
   identical-исключение, n_cand>0; подстановка не вставка; success = (A^g≥2·A) И (cand^g≠∅),
   fail_reason=null⇔success; window_class по ВСЕМ позициям опубликованной полосы, приоритет
   in→above→below, граница 1.5→in; qa_pairable: сначала below_thrT3, успех НЕ условие.
2. §2.2 пары: обе стороны в контексте одного проба; Q_D′: j_n≠j* в любой полосе, far-минимум
   |ΔlnA^g| по успешным, Δs≥20, cap 3; Q_A′: A^g≥thrT3 базовый, j_l far, A и A^g ≤thrT1 базовый,
   cand^g, cap 2, без повторов; п.дегр ОДИН раз при парах<24, оба набора опубликованы.
3. §2.3: NO_CARRIER_q=not support_ok; приоритет GRAFT_EMPTY/BAND_EMPTY→CAND_LT24→DOCS_LT10, одно
   имя на вопрос; остановленный вопрос не измеряется, contrasts null-filled с label; LODO база =
   фактическое n_docs_used; композиция next_step по приоритету; (в)/(г) читают published-полосу
   на подмножестве С ЭФФЕКТОМ, null→не срабатывают, 0.5/0.5→обе.
4. §2.4: сиды base `%100003` (SEED7=20261203) vs grafted `%2**31`, G7-3 на сторе Z.SEED=20261202
   (проверь, что R6.gate_g6_3 использует r6-формулу); k'_max из n_fixed_actual; est до измерения;
   tonting недостижима; identity: пара доков ≥24 иначе все ≤8, графт identity всегда.
5. Гейты: S0=G7_1..9 (G7-10 вне; G7-3g — считай частью G7-3: провал = S0); G7-7 в прогоне
   artifact-only ok (r6-прецедент D-2) и полный в --reanalyze — законно?; G7-9 поля (tz_revision
   str из заголовка с deviations[D-12], run_revision int); G7-0 runtime assert до измерений.
6. Схема §4: meta-поля (pool_n48_sha256 единственное имя, producer_versions, n_seed_collisions,
   early_stop_qa/qd, P_measured, graft_rule_sha, probe_identities), scan.j_star/w_token,
   grafts.shares 4 combos+published, selection.pairs_q_d_narrow_pre_deg; §5 негативный список в
   wording7; CJK.
7. Исполнение: прогони --self-check (63 проверки, без модели) и --reanalyze смоука; сверь со
   смоук-артефактом: lift-ratios 0.25…1.67, effect все False, структ. вердикты, closure
   NO_CARRIER_BOTH, next_step=(б), seed_collisions 0/0, deviations ids ⊆ {D-1,2,3,4,8,9r,10a,11,12,D-T,D-7}.
8. Риск-вопросы (ответь числами/строками кода): (a) где именно `A_by_doc` в графт-скане берётся из
   БАЗОВОГО скана (не A^g) для success/partner-предикатов; (b) попадёт ли в selection_sha полоса и
   пороги; (c) может ли один (doc,pi) дать >1 пару Q_D′ с одним j_g и как это согласовано с cap;
   (d) корректна ли переносимая конъюнкция r6 (r6:729-733) НЕ унаследована; (e) эскалация не трогает
   остановленный вопрос.
9. Вердикт: `VERDICT: PASS|REVISE` + MAJOR/MINOR/NOTE + маркер.

Файл: `docs/dynamic/S11_R7_CODE_REVIEW_R1.md`. Финальный ответ: путь, sha16, вердикт, счётчики, маркер.
