# E-33r: вердикт-ремарка (STRAYED Q1)

`results/exp33r_fixp_L23.json` — НЕНАРУШЕН (sha256 в `results/exp33r_fixp_L23_r2.json`). Новый файл `results/exp33r_fixp_L23_r2.json`: тот же контент, поле `verdict` (v4.0) заменено на `verdict_original` (verbatim) + `verdict_current` (перевизанная формулировка) + `verdict_remark` + `verdict_provenance`.

Суть: v4.0 «лист L23 живёт в gauge-компоненте» отменён (E-33r.2 + ре-аудит Q2): структура J на L23 = (gauge-моды) × (per-position p_t); разрушает raw-лист вариация p_t (Δ_fixP = 0.1520 < Δ_raw = 0.2892), а не P-фильтр (Δ_gf = 1.5665 ≈ π/2). Числа — из этого же артефакта (p0_method = fix, N = 32).

Строки для заказчика (канон):
- `docs/strayed_experiments.md` (карточка E-33r): статус — verdict-ремарка выполнена (Q1, `results/exp33r_fixp_L23_r2.json`);
- `docs/ref-exp.md` (блок E-33r, postscript E-33r.2): отсылка к артефакту — `exp33r_fixp_L23_r2.json` (remar-нутый вердикт);
- `docs/paper.md` — v4.0-формулировок («лист живёт в gauge-компоненте»/«структура локализована в gauge-компоненте») в актуальном paper (v6.0) НЕТ (проверено: «gauge-компоненте» — 0 вхождений; «§18» — раздела нет). Ближайшие места — §5.1 п.3 «Лист живёт на выходе» и п.4 «Gauge-анатомия … сохраняет фиксированный» — уже пересогласованы с E-33r.2. Править paper нечего — заказчику подтвердить при ревизии канона.

Q1_DONE
