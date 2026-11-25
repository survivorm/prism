# РЕВЬЮ ТЗ AT0_11de — ЧАСТЬ A (пункты 1–4; ngenix-llm)

Ты — ревьюер ТОЛЬКО пунктов 1–4 ТЗ AT0_11de. Shell НЕТ.
Читай (минимум): /home/survivor/work/prism/docs/dynamic/TZ_AT0_11de_decomp.md (объект),
/home/survivor/work/prism/experiments/_audit_checks/at0_11_answer_path.py (конвенции AT0_11,
функции pooled_acf, spearman, null-поток), /home/survivor/work/prism/results/_audit_checks/
at0_11_answer_path.json (block_D.per_doc, m23_by_doc — для пункта 4).

Пункты (детали — в PROMPT_TZ_AT0_11DE_REVIEW.md, раздел «Проверки», там же полный контекст):
1. Одна статистика на обеих сторонах (d2 ACF, d3 Spearman, E частные): формула obs = null?
2. Нули и поток: D draws 0..199 (одна перестановка ряда t128_L23), E draws 200..399
   (y[π], x1/x2 фикс) — логично? Перестановка y — корректный нуль для E?
3. Частная корреляция (ранги → Пирсону-частная): формула верна? Guard |ρ_x1x2|>0.95 →
   0.0 + count достаточен (знаменатель → 0)? Power n=128 в §5?
4. C3 provenance: mean spearman(m23, AT0_11) ≥ 0.999 + max |diff ρ(x1,y) − AT0_11
   per_doc| ≤ 1e-6 — достижимо при той же H/E/коде? Порядок доков совпадает?

ФОРМАТ ОТВЕТА — СТРОГО ≤ 14 строк, НИЧЕГО БОЛЬШЕ (вступление/размышления запрещены):
```
# Ревью ТЗ AT0_11de А (ngenix-llm, 2026-11-25)
| 1 | одна статистика | OK|FIX | ≤10 слов |
| 2 | нули/поток | OK|FIX | ≤10 слов |
| 3 | частная корреляция | OK|FIX | ≤10 слов |
| 4 | C3 provenance | OK|FIX | ≤10 слов |
ВЕРДИКТ_A: PASS|REVISE
[если REVISE: FIX_A1 ... до 10 слов, не более 2 строк]
AT0_11DE_TZ_REVIEW_A_DONE
```
Сомнение/нельзя проверить без shell → «Проверить исполнителю» (не FIX).
