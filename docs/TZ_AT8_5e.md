# ТЗ AT8_5e (R3: size-null на всех дозах) — v1.0

Запрос: «делай и запускай» (02.12) — R3 из `docs/dynamic/AT8_5d_RECOMMENDATIONS.md` §9
(96 fwd, ~14 мин). Цель: отделить «контент» от «некогерентности/размера» (D4).

## 1. Что меряется

R3 добавляет условия **rand(n) при n ∈ {2,4,8}** на те же 32 holdout-доках 5c
(rand(16) уже есть в 5c-сторе). Блок: **префикс той же случайной строки RND**
(144 токена, `AT8_3.RND`, sha `0dae5659…`): `blk_rand(n) = RND[:9n]` — одна строка,
разные длины; с ростом n меняется только размер блока (не состав токенов).

Контрасты (W_seam [8,23], per-doc, normalisation s_i — как в 5c/5d):
- `(P2−rand)_n` — чисто контентная часть H1-эффекта (P2 — фиксированная фраза,
  rand — случайный блок того же размера);
- `(rand−text)_n` — сколько «P2-эффекта» объясняется одной лишь некогерентностью;
- `(shuf−rand)_n` — incoherent−incoherent нуль для A (шум vs шум, тот же размер).

## 2. Прогон

- 96 fwd (32 дока × 3 дозы), модель Qwen3.5-0.8B fp32 CPU, порядок: n=2, n=4, n=8.
- CE — на всём суффиксе (как 5c: `suffix_start = cut + 9n`,
  `suffix_len = min(D+1, len−suffix_start)`).
- Guards (fail-loud до статистики): sha RND = TZ-константа; len(seq) = T+9n;
  суффикс = ids[cut:]; документы **идентичны 5c-стору** (name→T/cut/D/sha/domain,
  C2); CE finite.
- Cost-stop (узор 5d): медиана последних 10 фд; недействителен при LA15≥8 или
  avail<12G; стоп, если прогноз остатка > 2× сметы (смета 8.6 с/фд по 5c).
- Trackio: run `expAT8_5e_randdose_r1`, config {started_at, revision, script_sha,
  seed 0, device cpu, model, log}, стадии, finish со status (crash — в finally).

## 3. Вердикты (пре-регистрация; disk-only реанализ)

Per-dose (n ∈ {2,4,8,16}; n16 — из существующих сторов):
- per-doc W_seam means; macro (raw и winsor5); sigн-тест; boot CI95 (B=10000,
  seed 0); specificity |macro|/|N̄| (N̄ = null text−textB, как в 5d `null[n].n_mean`).

**R3-вердикт** (объект = `(P2−rand)_n`):
- per dose: `SIZE_ARTIFACT`, если CI95 содержит 0; `CONTENT`, если CI_hi < 0;
  иначе `MIXED(n)`.
- общий: `CONTENT_REAL` (4/4 CONTENT), `SIZE_ARTIFACT` (4/4 SIZE_ARTIFACT),
  иначе `MIXED`.

Чтение (из RECOMMENDATIONS §9): «если ≈0 на всех n → эффект H1 — артефакт
некогерентности/размера; если <0 → «контент» реален». `rand` — не контроль
когерентности (предупреждение §10 — публикуется в артефакте).

## 4. Границы

- Store 5c/5d не перепускаются (только чтение, sha-ассерты: 5c `6d207fca…` pinned,
  5d `fde91c71…`).
- Новая машина `at8_5e-r1` — отдельный эксперимент; правила 5d не меняются
  (r1.3 уже выпущена отдельным реанализом).
- Форварды — только через `./run_one.sh`.

AT8_5E_TZ_DONE
