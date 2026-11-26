# Внешнее ревью ТЗ: AT0_11f (math: CE по окнам условие→решение)

## Раунд 1 (ИТОГ_TZ: PASS, FIX: нет) — PROMPT_AT0_11f_REVIEW_TZ.md
```


`sha256[:16]: TZ=7048108435674c09, WHERE_NEXT=2dcd6a5659cc3b6f, at0_11b_r3=e9a9c68ac0c13cc6, pool=b7e6859828dace06`
`1. OK pool["input_ids"]["math"]: 8 доков, все по 256 токенов (проверено); мотивация math «ответоподобный» (CE 1.27–1.55 vs 2.3–3.7, AT0_11 E) — memo §5, строка 147`
`2. OK (микротест 15.2 c): num_hidden_layers=24, len(hidden_states)=25, max|hs[24]@Eᵀ − out.logits| = 0.0 (eager, f32, math:0); примечание: `model.language_model...` — ключ чекап-файла, не атрибут HF-объекта (там `m.model.embed_tokens`, tie=True)`
`3. OK TZ §1: «a priori, фиксированное позиционное деление, без парсинга контента», condition [0,128), solution [128,255); упоминание «Solution:» только в мотивации (декод math:0), не в определении окон`
`4. OK TZ §2: перестановка 255 значений внутри дока (сиды 1100+doc_idx, B=200), Δ_pooled = mean_i Δ_i, null_mean_sd = sd(Δ_pooled, ddof=1) — sd среднего; C5 ratio null_perdoc_sd/null_mean_sd ≈ √8 ∈ [0.75,1.30]; при равных окнах пул-статистика в точности = среднее per-doc — масштабы совпадают`
`5. OK все пункты зафиксированы: пути (скрипт/артефакт/лог /tmp/at0_11f.log — совпадает с конвенцией run_one.sh), Qwen3.5-0.8B eager f32, карта L→hs[L+1], формула CE, окна, null+B+сиды, поля артефакта, smoke AT0_11F_MAXDOCS=2, точная команда run_one.sh, trackio at0_11f_r1 try/except; единственная микро-двойственность — путь к E (ключ чекапа vs атрибут объекта), устраняется без догадки (tie=True, тот же ключ, что в at0_11b)`
`6. OK TZ: «raw lens, как AT0_11/AT0_11b» (§1), вердикт A на L23 (§3), «L23 = final-normed последний слой = собственный выход модели» + C3 (max|diff| ≤ 1e-4), «Машина: AT0_11f (новый эксперимент, не ревизия)» + §7 «AT0_10_11_METHOD_AUDIT.md — НЕ трогать», B=200 (§2)`
`ИТОГ_TZ: PASS`
`FIX: нет (опционально: в §1 пометить, что `model.language_model.embed_tokens.weight` — safetensors-ключ, в HF-объекте это `model.embed_tokens`)`
`AT0_11F_TZ_REVIEW_DONE`
SUBAGENT_RC=0
```

## Раунд 2 (ИТОГ_TZ_R2: REVISE, 1 FIX) — PROMPT_AT0_11f_REVIEW_TZ_R2.md
```


1. OK C2: ТЗ §4 = «CE конечны, CE≥0, max_ce без верхней границы (CE=−log P(true) не ограничен ln(V), P(true)≪1/V возможно)», скрипт гатит only all_finite+min_ce≥−1e-9+nd/S, в прогоне max_ce=16.15>ln(V)=12.42 при C2 ok=True — математика и скрипт=ТЗ.
2. OK Блок B: скрипт `any(per_layer[L]["z"] > 1 for L in early_layers)` (early=[6,12,18,19,22]); лог z=[−2.932,−8.613,−0.06,+5.672,+6.389] → z>1 только L19, L22 → EARLY_AVAILABLE (артефакт B_depth=EARLY_AVAILABLE) — совпадает.
3. FAIL Согласованность: скрипт docstring строка 21 «B: L23_ONLY если |z(L)|<1 для всех L<L23, иначе EARLY_AVAILABLE» — старое правило ДО фикса (отриц. z → EARLY_AVAILABLE), противоречит ТЗ §3 B и коду `any(z>1)` (A не изменён: Δ_L23=0.7524>p99=0.2032, SOLUTION_EASIER; block_C пер-Δ/z есть; payload скрипта содержит early_positive_z_layers).
ИТОГ_TZ_R2: REVISE
FIX: experiments/_audit_checks/at0_11f_math_answer.py строка 21 — переписать на новое правило: «EARLY_AVAILABLE если ∃ L<L23 с z(L)>1 (значимо ПОЛОЖИТЕЛЬНО); отрицательный z НЕ считается доступным; иначе L23_ONLY»
AT0_11F_TZ_R2_REVIEW_DONE
SUBAGENT_RC=0
```

## FIX внесён
Скрипт docstring (строка 21) переписан на новое правило блока B (EARLY_AVAILABLE при ∃ L<L23 с z(L)>1);
артефакт перегенерирован (disk-only повтор, числа идентичны), script_sha256 совпадает с актуальным скриптом.
