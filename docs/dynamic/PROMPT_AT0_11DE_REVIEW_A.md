# РЕВЬЮ AT0_11de — ЧАСТЬ A (пункты 1–4; ngenix-llm)

Ты — ревьюер ТОЛЬКО пунктов 1–4 артефакта AT0_11de. Shell НЕТ.
Читай (минимум): /home/survivor/work/prism/docs/dynamic/TZ_AT0_11de_decomp.md (пре-рег),
/home/survivor/work/prism/results/_audit_checks/at0_11de_decomp.json (артефакт),
/home/survivor/work/prism/experiments/_audit_checks/at0_11de_decomp.py (код),
/home/survivor/work/prism/results/_audit_checks/at0_11_answer_path.json (эталон C3:
block_D.per_doc, m23_by_doc), /home/survivor/work/prism/docs/dynamic/AT0_11DE_SELFREVIEW.md
(не доверять слепо).

Пункты:
1. Математика: t128 = sum top-128 softmax(H@E.T) (np.partition, top = последние
   V-128 после partition(Z, V-128)); x1 = ||H23 − mean(H23)||; x2 = cos(dvec, u_dom),
   u_dom = первый правый с.в. SVD(3840×1024); частные: ранги (mean-ranks, stable
   argsort, тире = среднее) → Пирсону-частные. Формулы верны?
2. Пересчёт вердиктов по артефакту: d2 (max ACF 0.98751 > null_p99 0.98446 →
   TOP128_DYNAMIC), d3 (|ρ| 0.1881 < p99 0.2256 при p 0.0338 → NO_TREND),
   E (|r1| 0.0296 < 0.2281; |r2| 0.22524 > 0.22456 → DIRECTION_ONLY; deg 0/32).
3. Числа артефакта: d1-кривая (6 слоёв), ACF(1..8), per_doc (d3, E), пределы
   (t128 ∈ [128/V, 1], |x2| ≤ 1, |r| ≤ 1) — сверь с артефактом.
4. Контроли: C1 3.0e-06 ≤ 1e-5; C2 4/4; C3 provenance (mean spearman 1.0,
   max diff 0.0 — сверь с эталоном AT0_11); C4 [5.71e-04, 1.0] vs 128/V =
   5.155e-04; C5 ‖u_dom‖=1, mean|x2|=0.2308 ∈ [0.1,1]; C6 0.9425 > 0.05. Все pass?

ФОРМАТ ОТВЕТА — СТРОГО ≤ 14 строк, НИЧЕГО БОЛЬШЕ:
```
# Ревью AT0_11de А (ngenix-llm, 2026-11-25)
| 1 | математика | OK|FIX | ≤10 слов |
| 2 | пересчёт вердиктов | OK|FIX | ≤10 слов |
| 3 | числа артефакта | OK|FIX | ≤10 слов |
| 4 | контроли | OK|FIX | ≤10 слов |
ВЕРДИКТ_A: PASS|REVISE
[если REVISE: FIX_A1 ... до 10 слов, не более 2 строк]
AT0_11DE_REVIEW_A_DONE
```
Сомнение/нельзя проверить без shell → «Проверить исполнителю: <команда>» (не FIX).
