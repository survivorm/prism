# Ревью артефакта: STRAYED C8 (E-13 + E-38d: нули, ρ без sentinel, ρ(r))

Ты — внешний ревьюер. Ревью КОДА/артефакта (не ТЗ). Читаешь ТОЛЬКО файлы на
диске. **ЗАПРЕТ**: .trackio-БД, git-историю, /tmp-логи — не открывать (ревьюер
TZ-фазы проверил провенанс; здесь — числа). Компактно, ≤12 минут; не успел —
пометь «не проверено».

## Контекст
- TZ (PASS, v1.0 + NIT-5): `docs/dynamic/TZ_STRAYED_C8.md`
- TZ-ревью: `docs/dynamic/TZ_STRAYED_C8_REVIEW.md` (PASS; MINOR закрыты в r3)
- Скрипт: `experiments/_audit_checks/c8_e13_e38d_null_ci.py` (machine r3)
- Артефакт: `results/exp13_e38d_null_ci.json`
- Сводка: `docs/dynamic/STRAYED_C8_RESULT.md` (C8_DONE — последняя строка)
- Источники: `results/exp13_domain_esg.json`, `results/exp38d_holonomy_spectrum.json`,
  `results/_audit_checks/null_registry.json`, `results/_audit_checks/audit_checks.json`

## Что проверить (пункты 1–6, каждый — ВЫДЕРЖКА)
1. **Нули (§2.1)**: r/K = 0.125 = N5.analytic (diff_vs_N5_analytic = 0;
   diff_vs_N5_value 1.01e-4 < null_sd 0.0188 — MC-шум); r/D = 0.0078125:
   MC mean/sd (2000 дро, seed 42) — пересчитай сам (QR гауссова 1024×8,
   overlap = ‖U1^T U2‖²_F/8, default_rng(42)) — совпадает с артефактом
   (mean ≈ 0.0078119, sd ≈ 0.0013320)? diff < 3·sd? N6 не применима
   (params r1=12, r2=102 — сверь в registry).
2. **×нуля-таблица (§2.1)**: 12 ячеек (2 стороны × 3 пары × 4 слоя) —
   per-cell: value = exp13 (overlap_token/overlap_hidden) побитово; x_null =
   value/null; L23 — readout_control с пометкой.
3. **ρ без sentinel (§2.2)**: verify_rho_with_sentinel = −0.8944271909999157
   во всех 4 доменах (пересчитай из exp13: среднее per_sample per layer,
   Spearman по 5 слоям); rho_2pt = −1.00 (2 точки: [18,24] vs средние gap —
   пересчитай sign); bootstrap B=10000 seed 42: пересчитай slopes
   (l24[idx].mean − l18[idx].mean) и CI95 percentile — побитово;
   doc_sign_frac = 1.0; Clopper–Pearson (binomtest(8,8,greater).proportion_ci
   → [0.6877, 1.0]).
4. **ρ(r)-таблица (§2.3)**: 24/24 ячейки (6 слоёв × 4 r); per-cell:
   rho = exp38d rho_median, n = 32; CI95 Fisher z (tanh(atanh(ρ)±1.96/√(n−3)))
   — пересчитай 24/24 побитово; p_med = exp38d p_med.
5. **Провенанс (TZ §4/§7)**: machine r3; machine_note полная (r1→r2→r3 +
   история); script_sha256 = sha256sum скрипта; sources 4 sha256 = файлам на
   диске; N документов указан (8 в §2.2; n=32 в §2.3 + note интерпретации).
6. **Сводка + целостность**: таблица ×нуля = артефакту; ρ-таблица = артефакту;
   C8_DONE — последняя строка; verdict = конъюнкция (nulls_match_registry И
   rho_sign_consistent); allow_nan/float-касты (json.load строгий парсер);
   сводка не выходит за числа артефакта.

## Формат (ФАЙЛ docs/dynamic/C8_artifact_review.md)
- Header: `# C8 artifact review (STRAYED)`, sha256 проверенных файлов, дата.
- Пункты 1–6: PASS/FAIL + выдержки.
- Замечания: MAJOR/MINOR/NIT с номерами.
- Итог: `VERDICT: PASS|REVISE|FAIL` + незакрытые.
- Финальная строка: `C8_ARTIFACT_REVIEW_DONE`

Стоп-условие: расхождение числа артефакта с пересчётом → FAIL.
