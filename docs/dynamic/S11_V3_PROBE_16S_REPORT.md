# S11 r4-b: 16s-скрининг устойчивых экстремальных влияний (S11_V3_PROBE_16S) — отчёт

**Status:** `ANSWER_YES` (скоуп: канал `inf`, пул wiki n16, доки 4..15, K=100/S=0.5, floor_d из zoo-панели) — в невиденных доках 16s-пула есть ≥1 устойчивое экстремальное влияние подстановки (screen и точный перебор бачкета согласованы) — наблюдаемая r4-b подтверждена в пуле. Это ответ зонда (attention-сигнал), не вердикт машины S11.

Машина: `s11-v3-probe-16s` (machine_subrevision=1), kind=probe. ТЗ: `docs/TZ_S11_R4_B_16S.md` rev3 (REVIEW R3 = PASS).
- провенанс sha256: script `8342f791ab45a524`, tz `843753fdee22107f`, zoo-artifact `d99e2c1645ace89b`, enum-r3 `980876e2e5fba30b`, pool `251ea70a8c6925a2` (fp `36f68b77ea1c6707`)
- start `2026-12-02T04:11:41` → finish `2026-12-02T04:25:12`, wall 811.4 s; model `gpt2` device `cpu` dtype `fp32` threads 4, batch=1, eager
- строк stage 1: 384 (ожидалось 384); форвардов план/факт 7548/1000 (base/identity 32, candidate-вызовов 968, переиспользовано кэшем 112); stage 2: new 559, pilot 89, нулль 2
- артефакт `/home/survivor/work/prism/results/local_probe/s11_v3_probe_16s.json` (копия `/tmp/s11_16s.json`), лог (канон) `logs/S11/s11_v3_probe_16s.log` — md5 префикса до финальных 3 строк `88b2840ecaa297db55ba7c298278e118` (строка `verdict(inf)=…` в разрез входит); рабочая копия прогона — `/tmp/s11_16s.log` (эфемерна, канон выше)
- артефакт `md5_snapshot_len = 46449` — **символы** (тот же префикс = 46803 байт); md5 считается по байтам, поэтому публикуются обе величины

**trackio:** ран `expS11_probe_16s_r1` (12 точек, t=0 → 811.53, `finished_at` + `status: "ok"`,
`md5_log`) исторически пишет `config.log = /tmp/s11_16s.log`; канон — `logs/S11/s11_v3_probe_16s.log`.
БД trackio — регенерируемый кэш от логов, задним числом не правится.

## Гейты машины (ТЗ §3)

| гейт | значение | смысл |
|---|---|---|
| G-plan16 | True | пилот-96 == план zoo r2 (j/w/tok/n_cand/resid/bucket/jp), всего строк 384 |
| G-zoo16 | ok=True skipped=False max_dev=0 n_checked=96 tol=1e-06 | stage-1 `inf` (одиночный бросок) == zoo rows.inf |
| G2 | True | j' != tok, bucket(jp)==bucket(tok), len(ctx) не меняется (stage 1 + stage 2 + нулль) |
| G3-identity | True | max|ce0-ce0_repeat| = 0.0 |
| G3-coverage | True | stage1 n_fwd_mc==1 на 384 строках; stage2 n_fwd_mc==n_cand и len(jps)==n_cand |
| g_stage2_budget | True | stage-2 форвардов 650 <= 12000 (не-связывающий предел, NEW-3) |
- контрольные константы: floor_d = {"1": 0.0146276072, "8": 0.002745638, "16": 0.0015278324}; enum-floor (описательно) = {"1": 0.016791, "8": 0.003159, "16": 0.00332}

## События (stage 1 screen + stage 2 точный перебор)

**Новые доки ([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]):** n_events_screened=22, n_events_enumerated=20, n_events_truncated=2, устойчивых=16

| doc | d | i | arm | j | j' (план) | n_cand | inf_screen | enum mean_inf | sign_same | \|mean\|>=S*K*floor | устойчиво |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 1 | 0 | low | 224 | 16069 | 87 | -10.9578 | -7.63611 | True | True | True |
| 10 | 16 | 23 | high | 186 | 198 | 12 | -3.31981 | -3.24736 | True | True | True |
| 14 | 1 | 0 | high | 224 | 830 | 15 | -3.29031 | -5.68155 | True | True | True |
| 15 | 1 | 0 | low | 224 | 247 | 9 | -3.18423 | -6.58323 | True | True | True |
| 6 | 1 | 1 | high | 223 | 2104 | 29 | -2.58686 | -0.862031 | True | True | True |
| 7 | 1 | 2 | low | 222 | 262 | 28 | -1.92832 | -0.435015 | True | False | False |
| 11 | 8 | 6 | low | 211 | 29025 | 27 | -0.780518 | -0.809473 | True | True | True |
| 13 | 16 | 1 | low | 208 | 4217 | 19 | 0.662215 | 0.750189 | True | True | True |
| 13 | 8 | 12 | low | 205 | 319 | 19 | -0.612858 | -0.884778 | True | True | True |
| 13 | 8 | 3 | high | 214 | 198 | 10 | 0.475778 | -0.0605379 | False | False | False |
| 13 | 8 | 47 | high | 170 | 4217 | 19 | -0.356953 | -0.417995 | True | True | True |
| 10 | 8 | 34 | high | 183 | 6186 | 12 | -0.331984 | -0.512185 | True | True | True |
| 8 | 16 | 33 | high | 176 | 13 | 13 | 0.322244 | 0.0898556 | True | True | True |
| 9 | 8 | 35 | low | 182 | 50 | 130 | -0.316566 | -0.191168 | True | True | True |
| 14 | 16 | 0 | low | 209 | 23593 | 15 | 0.226553 | 0.103708 | True | True | True |
| 13 | 16 | 37 | low | 172 | 262 | 10 | -0.219896 | -0.0942214 | True | True | True |
| 8 | 16 | 39 | high | 170 | 326 | 13 | -0.217441 | -0.216896 | True | True | True |
| 13 | 16 | 10 | high | 199 | 284 | 10 | -0.216791 | -0.00294399 | True | False | False |
| 14 | 16 | 30 | high | 179 | 419 | 15 | -0.201855 | -0.070916 | True | False | False |
| 5 | 16 | 26 | low | 183 | 287 | 87 | -0.199571 | -0.274142 | True | True | True |

**Пилот-контроль (доки [0, 1, 2, 3], вне top-20 и вне счётчиков, MAJOR-1):** screened=6, enumerated=6, устойчивых=4 | ожидание из артефактов (zoo r2 rows.inf + enum r3 rows.val.inf): 6/6/4 | совпадение=True (описательный контроль, MINOR-5; source: zoo r2 rows.inf (screen) + enum r3 rows.val.inf (точный перебор), критерий K/S/floor_d этого ТЗ; артефакты, не проза ТЗ)

| doc | d | i | arm | j | j' (план) | n_cand | inf_screen | enum mean_inf | sign_same | \|mean\|>=S*K*floor | устойчиво |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 1 | 0 | low | 224 | 611 | 21 | -8.16866 | -6.97774 | True | True | True |
| 1 | 16 | 0 | low | 209 | 311 | 12 | -0.308037 | -0.44229 | True | True | True |
| 0 | 16 | 46 | low | 163 | 21252 | 8 | -0.282857 | -0.377219 | True | True | True |
| 3 | 16 | 28 | high | 181 | 12268 | 21 | -0.180419 | -0.04383 | True | False | False |
| 0 | 16 | 27 | high | 182 | 345 | 8 | -0.176877 | -0.137674 | True | True | True |
| 0 | 16 | 37 | high | 172 | 366 | 25 | -0.157263 | -0.0737892 | True | False | False |

## Нулль (описательный, MAJOR-6/NEW-4)

count_null = 11 случайных j' (из бачкетов screen-событий новых доков) превысили K*floor_d; проверено событий 22 (ожидание ~ n_events/mean n_cand = 0.6731571627260083 в допущении одного extreme-j' в бачкете). Дискриминация счётом событий (22) слабая — публикуется описательно, не гейт.

## Описательные счёты (в вердикт НЕ входят, ТЗ §4)

| K | событий, новые доки | событий, пилот |
|---|---|---|
| 50 | 47 | 10 |
| 100 | 22 | 6 |
| 200 | 8 | 2 |

При **enum-floor** (d16 в 2.17× выше zoo-floor, MAJOR-6a): новых доков 13, пилот 1 (полные 6 при zoo-floor) — счёт вердикта чувствителен к выбору панели floor (ТЗ §7).

Плотность screen-событий по докам (K=100):

| doc | строк | событий | плотность |
|---|---|---|---|
| 0 (пилот) | 24 | 3 | 0.125 |
| 1 (пилот) | 24 | 1 | 0.0417 |
| 2 (пилот) | 24 | 0 | 0 |
| 3 (пилот) | 24 | 2 | 0.0833 |
| 4 | 24 | 0 | 0 |
| 5 | 24 | 2 | 0.0833 |
| 6 | 24 | 1 | 0.0417 |
| 7 | 24 | 1 | 0.0417 |
| 8 | 24 | 2 | 0.0833 |
| 9 | 24 | 2 | 0.0833 |
| 10 | 24 | 2 | 0.0833 |
| 11 | 24 | 1 | 0.0417 |
| 12 | 24 | 0 | 0 |
| 13 | 24 | 7 | 0.292 |
| 14 | 24 | 3 | 0.125 |
| 15 | 24 | 1 | 0.0417 |

Нестабильные кандидаты новых доков (screen есть, подтверждение точным перебором НЕ пройдено): 4

| doc | d | i | arm | j | j' (план) | n_cand | inf_screen | enum mean_inf | sign_same | \|mean\|>=S*K*floor | устойчиво |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 1 | 2 | low | 222 | 262 | 28 | -1.92832 | -0.435015 | True | False | False |
| 13 | 8 | 3 | high | 214 | 198 | 10 | 0.475778 | -0.0605379 | False | False | False |
| 13 | 16 | 10 | high | 199 | 284 | 10 | -0.216791 | -0.00294399 | True | False | False |
| 14 | 16 | 30 | high | 179 | 419 | 15 | -0.201855 | -0.070916 | True | False | False |

## Вердикт

**verdict = DETECTED_STABLE** → Status `ANSWER_YES`

- область вердикта: невиденные доки [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]; screened=22 enumerated=20 truncated=2 stable=16
- критерий события (`event_rule`): |inf_screen| >= 100*floor_d и (знак mean_inf совпадает, |mean_inf| >= 0.5*K*floor_d)

Исполняемое правило (`verdict_rule` из артефакта):

```
event: stage-1 row (doc,d,i,arm,j,jp) with single-throw inf_screen = ce0 - cej(jp) and |inf_screen| >= K*floor_d (K=100.0, floor_d from the zoo r2 panel, see event_rule). Confirmation (stage 2, exact enumeration of the whole count-class bucket): mean_inf = mean over ALL j' in the bucket of (ce0 - cej(j')); stable iff sign(mean_inf)==sign(inf_screen) AND |mean_inf| >= S*K*floor_d (S=0.5). Truncation (TZ rev3 §2, imperative): n_events_screened counts screen events in the UNSEEN docs [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] ONLY (pilot docs [0, 1, 2, 3] are never counted); if n_events_screened > 20 exactly 20 events with the largest |inf_screen| are enumerated (tie-break (-|inf|, doc, d, i, arm)), otherwise all are enumerated; n_events_truncated = n_events_screened - n_events_enumerated. Pilot events are ALWAYS enumerated, outside the top-20 and outside all n_events_* counters (published as pilot: screened/enumerated). Budget: stage-2 forwards > 12000 is an instrumental failure (STOP). Branch order (deterministic, exactly one branch): (1) INSTRUMENT_DEFECT if any gate in {g_plan16, g_zoo16, g2, g3_identity, g3_coverage, g_stage2_budget} is not ok (g_zoo16 ok=null, i.e. --skip-gzoo16, counts as not ok: a run that did not reproduce the zoo single-throw values publishes no verdict); (2) DETECTED_STABLE if at least one stable event exists in the UNSEEN docs (a positive answer is valid regardless of truncation); (3) INSUFFICIENT_STAGE2 if truncation happened (n_events_screened > 20) and 0 of the enumerated unseen events are stable; (4) NO_STABLE_EXTREME if there was no truncation and 0 stable unseen events. Pilot stability (expected 6 screened / 4 stable) is a DESCRIPTIVE control only: it never enters branches 2-4. 'DETECTED_STABLE => S11 is executable' is NOT allowed (TZ §4).
```

## Ограничение специфичности (ревью 2026-12-02)

`DETECTED_STABLE` — это «в пуле есть устойчивое экстремальное влияние», а не «детектор с измеренным
FPR». Нулль (11/22) считается в **тех же** позициях, которые уже отобрала screen-стадия, с одним
случайным `j'` на событие, и сравнивается с **screen**-порогом `K·floor_d`, а не с порогом
устойчивости `0.5·K·floor_d` — поэтому 11/22 нельзя читать как долю ложных срабатываний детектора.
Следующая машина S11 обязана нести: (а) нулль на уровне bucket-mean по **неотобранным** позициям;
(б) явную marginal-полосу (расстояние до порога устойчивости); (в) floor-панель с двумя
реализациями (zoo vs enum: 22 → 13 событий).

## Следующий шаг

следующий шаг (не в этом ТЗ): дизайн детектирующей машины S11-T35 (критерий события, контроль перестановок, power на detection). «DETECTED_STABLE ⇒ S11 исполнен» — НЕ ДОПУСКАЕТСЯ (ТЗ §4).

Числа взяты из артефакта `s11_v3_probe_16s.json`; лог — `logs/S11/s11_v3_probe_16s.log` (канон; рабочая копия `/tmp/s11_16s.log`), md5 префикса 492 строк = `88b2840ecaa297db55ba7c298278e118` (46803 байт / 46449 символов).

S11_V3_PROBE_16S_DONE
