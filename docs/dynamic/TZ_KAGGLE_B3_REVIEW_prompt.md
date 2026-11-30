# TZ-ревью: TZ_KAGGLE_B3.md (E-8 SVD-свип Kaggle-ядро)

Ты — внешний ревьюер ТЗ. Проверяешь `docs/dynamic/TZ_KAGGLE_B3.md`. Результат — ФАЙЛ
`docs/dynamic/TZ_KAGGLE_B3_REVIEW.md` с `## VERDICT: PASS|REVISE|FAIL` и финальной строкой
`TZ_B3_REVIEW_DONE` (и в выводе, и в файле). Бюджет ≤ 25 bash-команд.

## Проверки (exec-доказательства)

1. **Формула**: truncated inverse (eigh ascending, top-k = последние k, λ+1e-12,
   G_k = V_k diag(1/λ_k) V_kᵀ) — сверить дословно с `experiments/e01_10/exp8_svd_ablation.py`
   (`jacobian_bridge_truncated_svd`). Порядок матриц `(J @ Eᵀ) @ E @ G_k` — тот же.
2. **Веса**: TZ говорит «probs-веса (softmax финальных логитов по token_set) — дословно
   оригиналу E-8, НЕ uniform». Сверить с `exp8_svd_ablation.py` (что реально в main:
   `torch.softmax(logits[0, token_set])` и `jacobian_bridge_truncated_svd(..., probs_L)`).
   ВАЖНО: в TZ §4 «логиты — финальные (lm_head после всех слоёв), НЕ зависят от слоя-анкора;
   пересчёт на слой не нужен» — корректно ли? В exp8 оригинал `compute_jacobian_for_tokens(model, 0, ...)`
   (J на layer 0), но probs — финальные логиты (модель(input_ids).logits[:, -1]). Значит,
   probs действительно не зависят от слоя-анкора J. Но J Зависит от слоя (layer_idx в
   compute_jacobian). Проверить: в TZ «J [128, 1024] на (док, pos, слой)» — J вычисляется
   для каждого слоя, probs — общие. Корректно ли «пересчёт на слой не нужен» — это про probs,
   не про J? Сформулировано ли это ясно (не путает ли J и probs)?
3. **Санити gap(1024)≈0**: TZ §1 п.3 «G_full = (EᵀE)⁻¹ полный (ранг 1024: V=248320 > D=1024)
   → J_target = (J Eᵀ) E (EᵀE)⁻¹ = J (P_E = I) → gap(1024) ≈ 0». Математика: E [V, D], V>D,
   EᵀE [D, D] полный ранг. (J Eᵀ) E (EᵀE)⁻¹ = J (Eᵀ E) (EᵀE)⁻¹ = J I = J. Верно ли.
   И threshold: exp8 использует `threshold=1e-6` в `_valid_mask` (по умолчанию в
   jacobian_bridge_truncated_svac — проверить, какой threshold в exp8: функция signature
   threshold=1e-6). TZ не упоминает threshold — это MAJOR/MINOR? (threshold влияет на mask,
   gap(1024)=J vs J → cos=1 → gap=0 независимо от threshold, если mask непуст.)
4. **Слои**: {0, 6, 12, 18, 22} — все ≤ 23 (0.8B, 24 слоя, 0-based 0..23). Слой 0 = оригинал
   E-8 (эксперимент вычислял J на layer 0 — сверить с exp8: `compute_jacobian_for_tokens(model_obj, 0, ...)`).
5. **Экономика**: TZ «160 J × ~15–25 с ≈ 45–70 мин». J для 0.8B — сколько в секунду? Сверить
   с TPU-логом exp19 (0.8B 4 сэмпл, K=256: время baseline bridge=0.6 — ~175 с на весь сценарий,
   но там и 4B). Реалистично ли 160 J за 45–70 мин (по 15–25 с)? Если в 4× быстрее — бюджет
   2 ч избыточен (норм); если медленнее — пересчитать. Также: TPU v5 12-ч лимит — 1.5–2 ч
   помещается ли (да).
6. **Mеханика**: перечисленные функции существуют в `kernel-exp19-tpu/exp19_destruction.py`
   (grep). J для layer_idx=0: `_run_decoder_pass` с start=layer_idx+1=1 — decode через слои
   1..23 — корректно? (в exp19 слои глубокие; layer 0 — самый длинный decode). Смоук-тест
   на tiny-модели — доступен ли локально (есть ли tiny Qwen3.5 в кэше)?
7. **Вердикт-правило**: §1 — детерминировано? Пороги (gap(1024) < gap(k) − 0.05, CI95 не
   пересекаются, ≥3 из 5 слоёв) — конкретны. «CI95(mean gap(1024)) и CI95(mean gap(k)) не
   пересекаются (bootstrap, unit=док)» — для ВСЕХ k или для худшего k? Сформулировано
   «для ВСЕХ k ∈ {...} И CI95 ... не пересекаются» — это для каждого k отдельно или
   aggregated? Ясно ли (ambiguity = MINOR).
8. **Данные**: dataset `voroninmichael/prism-b2-pool` — тот же, что B2 (pool_ids + u128 +
   jcache subset). E-8 не нужен jcache (J вычисляется в ядре), но TZ §3 включает jcache —
   зачем? (Для cross-check? E-8 — identity, cross-check не нужен. Лишний файл в dataset =
   MINOR: jcache subset не нужен для B3.)
9. **Provenance/артефакт**: machine/machine_subrevision/script_sha256/started/finished/status;
   allow_nan=False; log_md5 (null+note). log_md5 — ядро не может посчитать md5 своего stdout
   (проблемное поле — оценить).
10. **CJK-гейт** на TZ-файле (чистый, без иероглифов).
11. **Стоп-условия**: gap(1024)>0.1 → VOID; время>4ч → CANCEL. Конкретны ли.

## Формат
`## Проверки` (нумерованный PASS/FAIL + exec-вывод), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `TZ_B3_REVIEW_DONE`.
PASS = 0 MAJOR. Только чтение + exec.
