# А6 артефакт-ревью: STRAYED A6 (E-38c gate v2)

Объект: `results/exp38c_gate_v2.json` (machine exp38c_gate_v2 r1, commit 250e961).
Ревьюер: внешний, exec-пересчёт (.venv/bin/python, эта машина). TZ v1.2.

## ВЕРДИКТ: PASS

## 1. Независимый пересчёт (exec) — PASS
- **1(a) Синтетика S1–S3** — PASS. Спектры и гейты пересчитаны независимо из
  формул TZ §1.5 (без импорта генератора): S1 old=2.287679245496101 /
  local=5.263157894736832 (ws: оба True на всех eps); S2 0/0 (оба False);
  S3 old=6.103515625e-06 (False) / local=33.33333333333333 (True). Расхождение
  с артефактом synthetic.*: ≤1e-15 (допуск 1e-9). Спектры — побайто.
- **1(b) L6 по кэшу** — PASS. fp32 SVD (torch.linalg.svdvals, 128 позиций,
  32 дока), old-гейт дословно TZ §1.2 (gap_min, ratio=gap/(eps·σ1²), 0/0→0,
  медиана по докам, min по t): min_ratio_t_old=0.0714154031121032;
  |Δ| vs published (0.07141890762187204) = 3.5e-6 ≤ 1e-4 (G1); |Δ| vs
  артефакт (0.07141238240719075) = 3.0e-6. fws_old = 0.0/0.0/0.0 (все eps).
  local-гейт (g_j=(s²_j−s²_{j+1})/(s²_j+s²_{j+1}), min_j, /eps):
  min_ratio_t_local=0.9274576493415552; |Δ| vs артефакт = 9.9e-6 ≤ 1e-4.
  fws_local 0.90625/0.6875/0.203125 — побайто = артефакту.
  Примечание (NIT, не MAJOR): повторный прогон SVD на той же машине детерминен
  (2 прогона = битово), но значение А6-рана отличается на ~3e-6 — межпрогоновая
  нестабильность fp32 SVD (LAPACK-треддинг), класс разброса, задокументированный
  в самом exp38c («fp32 SVD noise ~5e-7 relative») и поглощённый tol G1=1e-4.
  Предикаты ws стабильны (0.005-порог — 10^4 выше шума).
- **1(c) MC-нуль N4_local** — PASS. Повторный полный прогон (seed 4242,
  n_dist=4096, n_sim=2000, ресемплинг 64×32, медиана по докам, min по t):
  q01=0.08872196330949932, q05=0.09402382594545686, median=0.10593560823599955,
  q95=0.11545007648479581, q99=0.11858342071155227 — **битовое совпадение**
  с артефактом (5/5 quantiles, diff=0.0; допуск 1e-12). Прогон ~10 мин CPU.

## 2. Гейты — PASS
- G1 REPRO_OLD: пересчитан из артефакта: 6/6 слоёв |Δ| ≤ 6.5e-6 ≤ 1e-4,
  fws_old = 0.0 (все eps, все слои, = published). TRUE.
- G2 SYNTHETIC: S1 оба True / S2 оба False / S3 old False + local True — все
  eps. TRUE.
- G3 NULL: N4_published = реестру (1e-12); N4_local 0 < q01 < median < q99,
  конечны. TRUE.
- G4 VERDICTS_PUBLISHED: old=new=near_degeneracy ∈ 4 пре-рег исходов;
  old = published. TRUE.
- VERDICT = G1∧G2∧G3∧G4 = «gate_v2_recalculated» — совпадает с артефактом;
  флаги G1..G4 в артефакте = пересчёту.

## 3. Провенанс — PASS
- 11/11 sha256 пересчитаны и совпадают: 6 кэшей (/data/prism_kernels/exp27b/
  results/exp27b_jcache_L{6,12,18,19,22,23}.pt) + 5 файлов (exp38c artifact,
  null_registry, exp38c script, _e38_cache.py, audit_checks.json). Пути в
  sources соответствуют реальным.
- machine=exp38c_gate_v2, subrevision=r1, machine_note присутствует,
  started=2026-11-29T01:35:48Z / finished=2026-11-29T01:40:34Z (~4.8 мин),
  script_sha256 (64 hex) и git_commit=250e961 присутствуют.
- NIT: git_commit не верифицирован (git log — вне ревью по ТЗ).

## 4. Nulls — PASS
- N4_published: null_value/q01/q05/q95/q99 = null_registry побайто
  (0.18577283430302605 / 0.15122055209564986 / 0.16176151922524715 /
  0.20260736277983843 / 0.20843948112632366).
- N4_local_MC: params n_draws=200, n_dist=4096, n_sim=2000, seed=4242,
  K/D/R/eps, protocol «mirror of audit_checks C5 / N4: resampling 64x32 from
  per-position pool, median over docs, min over t» — всё на месте; порядок
  q01<median<q99.
- comparison: old observed 0.0714–0.0894 < q01(N4)=0.15122 → below_q01 6/6
  (published факт, совпадает с заметкой реестра); local observed
  0.4533–0.9275 > q01(N4_local)=0.08872 → at_or_above_q01 6/6. Оба блока
  пересчитаны из артефакта — корректны.
- NIT: n_draws=200 в params N4_local — протокольная аннотация зеркала C5
  (per_draw-часть C5 не входит в matched-статистику; в mc_null_local rng
  начинает с pool). Не ошибка: битовое воспроизведение подтверждено, формула
  и параметры совпадают с заявленным протоколом.

## 5. Вердикты — PASS
- old = published = near_degeneracy (old_matches_published=true);
  new = near_degeneracy ∈ {non_abelian_not_applicable, near_degeneracy,
  l23_architectural, inconclusive}; оба в артефакте; changed=false;
  note объясняет, что old не отозван (A6 = second control).
- Перепроверка логики verdict_of по артефакту: L18=0.4533<1 и L22=0.5519<1
  (informative) → near_degeneracy для обоих гейтов — верно.

## 6. Числа vs TZ — PASS
- published-значения TZ §1.2 (6 штук, 17 цифр) = min_ratio_t published JSON —
  побайто (string-equality), порядок L6/L12/L18/L19/L22/L23.
- seed=4242 (params и N4_local); params.layers/K/D/R/eps_main/eps_sweep = TZ.
- S1 (2.29/5.26) и S3 (6.1e-6/33.3) TZ §1.5 = артефакту (каноническая форма
  ratio: old S3 < 1 → ws False, local 33.3 ≥ 1 → True; S1 2.29/5.26 ≥ 1 →
  True) — согласовано.

## 7. Сводка (STRAYED_A6_RESULT.md) — PASS
- Таблицы (синтетика, per-слой, G1, nulls) = артефакту (формат 5f/6f,
  сверено построчно для всех 6 слоёв + 3 спектров + N4/N4_local).
- Приёмка: контроль на синтетике «прошёл» (G2); на реальных данных «вердикт
  old = published (воспроизведён)»; id нуля N4_degeneracy_min_ratio_t +
  N4_local приведены.
- «Что НЕ доказано» не выходит за пределы артефакта: локальная плотность —
  конвенция, N4_local НЕ регистрируется в реестре (в реестре N4
  applies_to=[E-38c, A6] — проверено).
- A6_DONE — последняя строка сводки (проверено побайто: файл кончается
  «A6_DONE\n»).

## 8. Формат — PASS
- Все поля на месте: params, synthetic, layers, nulls, verdicts,
  published_comparison, meta, verdict.
- allow_nan: строгий JSON-парсинг с parse_constant-ловушкой — ни одного
  NaN/Infinity-токена; все числовые поля конечны.
- dump через tools/artifact_io.dump_json_atomic (по метаданным/коду
  генератора) — атомарность на стороне генератора.

## 9. Свободные наблюдения
1. (NIT) Межпрогоновая нестабильность fp32 SVD (~3e-6 в min_ratio_t, см. 1(b)):
   значения артефакта не воспроизводятся побайто даже на той же машине, но
   это задокументированный режим E-38c, внутри tol G1=1e-4, бинарные предикаты
   (fws) стабильны. На G1–G4 не влияет.
2. (NIT) Сводка в «Ключевом результате» интерпретирует разницу old/local
   («вырождение сидит в соотношении хвостовых зазоров к глобальному масштабу»)
   — численно согласовано с артефактом, как интерпретация помечена в
   «Что НЕ доказано». Не противоречие.
3. (NIT) n_draws=200 в N4_local — см. пункт 4: аннотация протокола, не
   потребляемый параметр.
4. Противоречий TZ↔артефакт↔сводка↔реестр не найдено.

## Ponytail
Проверено числами, где можно: 24 быстрых чекa + L6-SVD + полный MC-прогон
(10 мин) — всё в допусках; не трогал SVD остальных 5 слоёв (чек-лист требует
L6) и не верифицировал git_commit (запрещено ТЗ) — риск только в том, что
L12–L23 могут дрейфовать на ~1e-5 при пересчёте, но это тот же задокументированный
fp32-SVD-режим, что и L6, и G1 tol=1e-4 это закрывает.

A6_ARTIFACT_REVIEW_DONE
