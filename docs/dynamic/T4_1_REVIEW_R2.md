# T4_1_REVIEW_R2 — ревью артефакта T4.1-1 (disk-only)

- Объект: `results/e64/T4_1_CROSS.json` — клетка T4.1-1 «Кросс-член C_dot/C_cos на u»,
  машина t4_1-cross-r1 subrevision 1.3, прогон r2, RC=0.
- sha256 артефакта (полный, измерен `sha256sum`):
  `33cb5dafca59b0dc2ee7f1ece1f4e3ed064b48b7e7e2a12d9f7a074daa96bd0d`
  — совпадает с ожидаемым хэшем из PROMPT → STOP_SHA_MISMATCH не срабатывает.
- Скрипт: `experiments/t4/t4_1_cross.py` @ `4ab9425926780cec091256850685104c8577e749`.
- TZ: `docs/TZ_add_4-8.md` v1.6 + ревизии v1.6-1.1/1.2/1.3 + erratum v1.6-1.4.
- Метод Ч2: СВОЙ код (edge-pad cumsum дословно по A5-формуле), без импорта
  экспериментного модуля; дока math_5 и wiki_7 (не wiki_0/math_0/code_0).

VERDICT: PASS
F1 [MINOR] summary.ok36.{W4,W16}.C_dot_median[k−1] / C_cos_median[k−1] —
ожидалось точное значение медианы по ok-пулу; в артефакте значения округлены
до 6-й десятичной (`round(x,6)`, committed-скрипт строки 404–405): W4 k=1
0.080011 vs 0.080010737206757637 (|d|=2.63e-07), W4 k=24 0.000743 vs
0.00074349443424656257 (|d|=4.94e-07), W16 k=3 (|d|=1.86e-07), W16 k=24
(|d|=2.49e-07) → TZ не фиксирует точность summary («TZ молчит»); фикс:
публиковать полную точность либо явно пометить в meta «summary rounded to 6dp».

## Выводы по Ч1–Ч4

**Ч1 (целостность meta) — PASS.** machine=t4_1-cross-r1, subrevision="1.3",
status="ok", done_marker="T4_1_CROSS_DONE". meta.script_sha=5c858576…d0
= `git show 4ab94259:experiments/t4/t4_1_cross.py | sha256sum`; git_commit
=4ab9425926780…; 4 пина meta.pins = константы закоммиченного скрипта (строки
45–52) = sha256 файлов на диске (npz f142f297…, t25 b7f865bc…,
a5_script c9ecd4e6…, a5_artifact c5a50dd5…). meta.pool={all:64, ok:36,
loopy_count:28} — соответствует.

**Ч2 (независимый пересчёт) — PASS.** Свой код (edge-pad cumsum по A5-формуле,
без импорта модуля), u из gen_layers_qwen.npz[f"{doc}_L23_u"] float64 +
row-renorm/max(‖·‖,1e-12) (T=384, dim=1024). math_5 и wiki_7: 20 точек C_dot
(W∈{4,16} × k∈{1,3,10,16,24}) — max |d| = 0.0 (совпадение в выведенных
значащих цифрах, т.е. ≤ ULP-шума). C_cos (W=16, k=1, math_5):
0.046496774742279423 = значению артефакта, |d|=0.0. Расхождение ниже FP-шума
<1e-12 ✓.

**Ч3 (внутренняя согласованность) — PASS с F1 [MINOR].** Лоупи-функция A5
(пересчитана из results/e63/t25_ekurve.json): all=64, ok=36, loopy=28 =
meta.pool ✓. Медианы ok36: отклонения 1.86e-07…4.94e-07 от точных медиан по
per_doc артефакта — следствие round(x,6) в скрипте (см. F1). g8_rel: 3072
скаляра (64 дока × 2 W × 24 k), max = 2.362476533845914e-16 < 1e-12;
meta.g8_prime.worst_relative_resid равен этому max, status="pass" ✓.

**Ч4 (measurement-only + erratum) — PASS.** В JSON нет словесных выводов
(grep «канал/сопряжение/интерпрет/вывод/заключение» — 0 совпадений).
Упоминаний тапов в артефакте нет → противоречия erratum TZ v1.6-1.4
(эффективные тапы −7..+8 для W=16) нет; численно подтверждено, что артефакт
построен именно по A5-формуле. Mixed-script grep
`[а-я][a-zA-Z]{2,}|[\x{4e00}-\x{9fff}]` — 0 совпадений.

Итог: MAJOR — 0, MINOR — 1 (F1), NIT — 0. Артефакт принят.

T4_1_REVIEW_R2_DONE
