VERDICT: PASS
sha256(sb7_qcorr_final.json): 26aafdadcafbc777be4d4749ff244c75c71aa9309322357d5661d1d814cb1570
sha256(r2-источника): 7f775d40b6af53c51976c8ae8979eda0023c6d07540c4a14e727ded1b0b81187
sha256(r1-источника): 35ac1734a09faad6f8c8b270caee070536477999310d2d3c70c0848ea384a851

П1: [ОК] SHA всех трёх файлов = ожидаемым из промпта (замерено sha256sum в этой сессии).
     Источники не тронуты после merge.
П2: [ОК] final.verdicts/generation/rows == r2 (python ==, глубокая): True/True/True.
П3: [ОК] final.analysis/derived == r1: True/True; gates G1/G2/G4/G6 == r1: 4/4 True.
П4: [ОК] gates G7/G8/G3/G5/F8/G_P1/G_ext == r2: 7/7 True. K4-заявка «идентично r1»
     подтверждена: G7/G8/G_P1/G_ext/F8 r1==r2 = 5/5 True.
П5: [ОК] stores[q].sha256 final==r1 для q2/q3/q4 (dict-level diff — только добавленные
     поля verified_on_disk_at_merge=True и sha256_recomputed). Независимый пересчёт
     sha256(/data/e16s_sb7/sb7_layers_q2.pt, 1574313007 B) = ac268df1…9291 == значению
     в final/r1/verified_on_disk_at_merge.
П6: [ОК] Независимый пересчёт из final.rows (raw-карта qN vs corrected-карта qNc):
     q2 W=0 L=0 T=0 p=null; q3 W=0 L=0 T=0 p=null; q4 W=0 L=41 T=41 p=1.0 — всё == final.verdicts.
     flips(41) совпадают с rows построчно (0 mismatch). Метки NO_GAIN/NO_GAIN/NEGATIVE
     согласуются с TZ §6. (W-L)/51 == c_corr-c_raw: diff=0.0 (q2,q3,q4). ok==correct
     во всех 357 rows (0 расхождений).
П7: [ОК] git cat-file -e: 919e97bab1d7dfde… (r2, «E16s SB7 r2») существует;
     87d0dc22631d06f5… (r1, «smoke-раунд A/B/C») существует;
     merge_tool.git_commit_head 64a8dbb46… («E16s SB7 r3-merge») существует.
     merge_tool.script_sha a87bb48a… == фактический sha256(experiments/e16/e16s_sb7_merge.py).
П8: [ОК] deviations[] (2 строки) отражают факт: r1-ран прерван budget'ом на q3c
     (r1: duration_s=15091.8 > 14400) и status-bug r1 (meta.status='ok' ложная) явно
     разоблачён в source_r1_dump.note и deviations[1]. final meta.status='ok' атрибутирован
     merge-сборке, а не r1-рану. Скрытого 'ok' для r1-секций нет.
П9: [ОК] NaN/Infinity-значений в JSON нет (единственный токен 'NaN' — внутри строки
     detail G7: «не NaN»). Дубликаты ключей (object_pairs_hook): 0. gates_source покрывает
     11/11 гейтов. analysis не пуст (3 ключа: "2","3","4"), derived не пуст (D1/D2/D3).
П10: [ОК] Контур e16s_sb7_merge.py: K1-K8 все падают FATAL (fatal()=sys.exit(2)),
     молчаливых веток нет; OUT пишется через tools/artifact_io.dump_json_atomic.
     grep '\.pop\(|\bdel |= None' — 0 вхождений. Дифф final.meta vs r2.meta: только
     новые ключи (source_*, stores_sha256, maps_sha256_at_merge, merge_tool) + намеренная
     замена machine_subrevision (r2→r3-merge, p.10); status='ok' — no-op (r2.status уже 'ok').

Наблюдения (не блокирующие):
1. _git_head() при сбое git возвращает "unknown" (мягкий fallback) — в артефакте стоит
   валидный commit, дефект не реализовался.
2. final.meta.script_sha/git_commit = провенанс r2-ранга (не merge-скрипта);
   merge-провенанс несёт meta.merge_tool + machine_subrevision + source_* —
   артефакт самообъясняющий (G7 восстанавливаемо).
3. r1.deviations («budget: BUDGET_TOTAL_S превышен на карте q3c») не перенесён дословно,
   а перефразирован в final.deviations[0] (тот же факт); r1-дамп сохранён побайтово.

ИТОГ: VERDICT = PASS. Найдок (потеря/искажение значения merge'ом): 0 из 10 пунктов.
Все значения финального артефакта побайтово/глубоко идентичны своим источникам,
числовые инварианты (K2/K3/K7-эквиваленты, P6-пересчёт) воспроизведены независимо.
SB7_FINAL_PARANOID_DONE
