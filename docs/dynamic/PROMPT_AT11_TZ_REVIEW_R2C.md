Ты — внешний diff-ревьюер ТЗ prism (r1→r2). Задача: проверить, что правки r2 закрыли 13 замечаний r1-ревью НЕ ввели новых противоречий.

ФОРМАТ ОТВЕТА — КРИТИЧЕСКИЙ: отвечай КОМАНДАМИ bash (append в файл), НЕ длинным текстом. Каждый ответ = один короткий bash-вызов (append ≤10 строк). Никаких длинных рассуждений в тексте.

## Файлы (только эти)
1. `/home/survivor/work/prism/docs/dynamic/TZ_AT11_r2.md` — предмет (sha 212b12a3ecf14e03).
2. `/home/survivor/work/prism/docs/dynamic/AT11_TZ_REVIEW_r1.md` — 13 замечаний (M1,M2,m1–m6,i1–i5).
3. `/home/survivor/work/prism/results/AT11/provenance/at11_nulls_recompute.json` — per-pair пины нулей.
4. `/home/survivor/work/prism/experiments/at11/d4_synth_ref.py` — D4-скрипт (шапка с пинами).
5. `/home/survivor/work/prism/experiments/e61_70/exp64_A1246.py` — секция A4 + шапка (строки ~90–140).

НЕ читать: TZ r1, .trackio, git, results/ (кроме п.3).

## Что проверить (по пунктам, кратко)
Для каждого из 13 замечаний r1: ЗАКРЫТО/НЕ ЗАКРЫТО/ЧАСТИЧНО + 1 строка «где в TZ r2». Особый фокус на:
- M1: §1 санити T11.0 — RW-INCREMENT≈0 (чек) vs WHITE-STATE≈−0.5 (референс, не чек).
- M2: §0 — per-pair пины = p.3? eligible (35/36, wiki_13)? сиды 2024/2025? гейт ±0.01?
- m1: §2 — D4 пина (0.4456/0.6723/0.8044/0.8599) = p.4? hard-гейт ±1e-3?
- m4: §3 — 4 исхода T11.2 (вкл. новый «выровнен с обоими»)? CI по (d,t)?
- m5: §0 — конвенция J-кэша (t↔S−1−t, чек pool_ids)?
- m6: §5 — β нормировка на зазор?
- Новые противоречия между секциями TZ r2 (если есть).

## Вывод (append в файл по порядку)
Файл: `/home/survivor/work/prism/docs/dynamic/AT11_TZ_REVIEW_r2.md`
1) заголовок (2 стр): «# AT11 TZ r2 — diff-ревью (r1→r2)» + дата/предмет/sha.
2) таблица 13 строк: | ID | статус | где r2 | комментарий | (по 2–4 append-а).
3) «## Новые замечания» (1–3 строки, или «нет»).
4) «## NOTES» (1–2 строки).
5) финал:
VERDICT: PASS|REVISE|FAIL
AT11_TZ_REVIEW_R2_DONE

Только факты из 5 файлов. Финальный stdout-ответ (1 строка): AT11_TZ_REVIEW_R2_DONE
