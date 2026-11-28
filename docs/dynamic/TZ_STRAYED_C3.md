# TZ STRAYED C3 — E-39c_pre: корень α* и монотонность на всей сетке

> Задача №7 очереди `docs/dynamic/STRAYED_RUNBOOK.md` (C-пакеты, пересчёт из существующих
> артефактов/кэшей; CPU, без новых форвардов). Закрывает **C3** (runbook: «E-39c_pre: корень
> α*, монотонность» → «интерполяция корня между α=0 и 0.01 (линейная и сплайн, оба значения);
> `kl_monotone_on_grid` на всей сетке; округление до 3 значащих»). Само-достаточная спека
> (у исполнителя нет памяти сессии). Числа — только из артефакта.

## 0. Контекст (зачем)

- E-39c_pre (`docs/ref-exp.md:1500–1523`, читать только): α-blend sweep M_K-хирургии, 11 точек
  сетки `KL(α)`; вердикт — «infeasibility упирается в *tension*, не в тонкий margin»
  (KL-safe α = ∅, κ'-safe α = [0.7, 0.9, 1.0], пересечение пусто).
- В артефакте `trade_off.kl_budget_crossing_estimate = None` — **корень α\*** (точка, где
  blend-путь пересекает бюджет 0.05) не оценён. C3 оценивает его двумя методами
  (линейная интерполяция + PCHIP-сплайн) и формально проверяет монотонность `KL(α)`
  на всей сетке (ожидаемо `false` на парах 0.9→1.0: 6.7549 → 6.7276; blend_diagnostics
  артефакта утверждал монотонность *row change*, не KL — C3 фиксирует именно KL).
- C3 — disk-only реанализ (секунды, без форвардов); ничего не пересчитывает заново.

## 1. Входы (канон)

- **Артефакт:** `results/exp39c_pre_kl_surgery.json` (**tracked**, commit be732ea — НЕ gitignored;
  sha256 — в `meta.source_sha256` артефакта C3; не редактировать).
- **Сетка:** `alpha_blend_sweep.points` — 11 точек; метрика `kl_t1` (mean KL, real tokens,
  t≥1, padding excluded — та же, что у `gate`); α ∈ {0, 0.01, 0.02, 0.05, 0.08, 0.1, 0.2,
  0.5, 0.7, 0.9, 1.0}.
- **Бюджет:** `kl_budget = 0.05` (артефакт: `alpha_blend_sweep.trade_off.kl_budget` =
  `gate.threshold`).
- **Карточка:** `docs/ref-exp.md:1500–1523` (read-only; не редактировать).
- **Скрипт-источник:** `experiments/e31_40/exp39c_pre_kl_surgery.py` (read-only; для
  понимания семантики, не исполняется).

## 2. Шаги

1. **Чтение.** Загрузить артефакт; извлечь `kl_grid = [(alpha, kl_t1), ...]` (11 пар,
   точность артефакта, без переокругления).
2. **Assert'ы** (нарушение → `C3_STOP` + сводка с блокером; исходные данные НЕ править):
   - `len(points) == 11`;
   - сетка α совпадает с ожидаемым множеством (толеранс 1e-12 на каждую точку);
   - `kl_t1(0) == 0.0` (в JSON — ровно 0.0; проверка с tol 1e-12 против float-арифметики);
   - все `kl_t1` конечны и ≥ 0;
   - `gate.value == kl_full_nats_per_token.mean_real_tokens_t_ge_1` (1e-12) — cross-check
     внутри артефакта (ключ в JSON: `kl_full_nats_per_token`).
3. **Корень α\*** — корень `f(α) = KL(α) − 0.05` на `[0, 0.01]`
   (`f(0) = −0.05 < 0`, `f(0.01) = +0.08466 > 0` — смена знака гарантирована сеткой):
   - **linear:** `α*_lin = 0.01 × 0.05 / kl_t1(0.01)` — точная арифметика двух точек сетки
     (α=0: KL=0; α=0.01: KL=0.13465984165668488);
   - **spline:** `scipy.interpolate.PchipInterpolator` по ВСЕМ 11 точкам сетки +
     `scipy.optimize.brentq` на `[0, 0.01]`. **Нет scipy → STOP** (не реализовывать PCHIP
     вручную — смена метода без ревью недопустима);
   - assert'ы: `0 < α*_lin < 0.01`, `0 < α*_spl < 0.01`;
   - **округление до 3 значащих** (обе величины) — публиковать рядом с full-precision
     (3 значащих: 0.00371 / 0.00555 — по факту расчёта, не по предположению).
4. **Монотонность:** `kl_monotone_on_grid` = `all(kl[i+1] >= kl[i] for i in 0..9)`
   (строгое сравнение, без tolerance); публиковать `monotone_violations` — список пар
   `(α_i, α_{i+1})` с нарушением (ожидаемо `[[0.9, 1.0]]` — по факту расчёта).
5. **Заметка grid vs gate** (чтобы читатель не путал числа): конечная точка сетки α=1 —
   это `V_new_perp` (ортогонализированный endpoint, NO QR), `kl_t1 = 6.7276`;
   `gate.value = 6.3146` — **raw V_new** full surgery. Цитировать дословно
   `alpha_blend_sweep.endpoint_note` из артефакта (не перефразировать).
6. **Артефакт + сводка** (разделы 3–4).

## 3. Артефакт `results/exp39c_pre_recalc.json` (через `tools/artifact_io.dump_json_atomic`,
`allow_nan=False`; схема — самообъясняющая, AGENTS p.10)

```
{
  "meta": {
    "script_sha256": "...",
    "source_sha256": "<sha256 results/exp39c_pre_kl_surgery.json>",
    "sources": ["results/exp39c_pre_kl_surgery.json",
    "docs/ref-exp.md (E-39c_pre, :1500-1523)"], "git_head": "...",
    "started_at": "ISO", "finished_at": "ISO", "status": "ok",
    "machine": "exp39c_pre_recalc", "machine_subrevision": "r1",
    "machine_note": "r1 (первый прогон); disk-only реанализ (без форвардов, без trackio —
                     прецедент TZ C2/S2 §: «реанализ, trackio не обязателен»); PCHIP —
                     scipy.interpolate.PchipInterpolator (версия — в meta.scipy_version)"
  },
  "scipy_version": "...",
  "alpha_star": {
    "linear": {"full": <float full precision>, "sig3": <float, 3 значащих>},
    "spline": {"full": <float full precision>, "sig3": <float, 3 значащих>}
  },
  "alpha_star_method": "корень KL(α) − 0.05 на [0, 0.01]: linear — интерполяция между
    сеточными точками α=0 (KL=0) и α=0.01 (KL=0.13465984165668488); spline — PCHIP по всем
    11 точкам сетки + brentq",
  "kl_budget": 0.05,
  "kl_grid": [[α, kl_t1], ... 11 пар full precision],
  "kl_monotone_on_grid": <bool, по факту>,
  "monotone_violations": [[α_i, α_i+1], ...],
  "gate_vs_grid_note": "<цитата endpoint_note дословно> — grid = V_new_perp path (NO QR);
    gate = raw V_new full surgery",
  "sources": ["results/exp39c_pre_kl_surgery.json"]  // топ-уровень — поле runbook; meta.sources
    // — полная провенанс (включая карточку); дубль намеренный
}
```

Скрипт: `experiments/_audit_checks/c3_alpha_star.py` — **новый файл, создаётся исполнителем**
(до C3 на диске версии не было).

## 4. Сводка `docs/dynamic/STRAYED_C3_RESULT.md`

- Шапка: скрипт (путь + sha256), git head, машина `exp39c_pre_recalc` r1, источники.
- **α\***: обе величины (sig3 + full), метод; интерпретация в рамках карточки:
  «бюджет 0.05 пробивается при α ≈ 0.0037 (линейно) / 0.0055 (сплайн) — при ~0.4–0.6 %
  ротации V_top; согласуется с вердиктом E-39c_pre: infeasibility — tension, не тонкий
  margin» (без новых механизмов; α* — интерполяция ИЗМЕРЕННОЙ сетки, не новое измерение).
- Таблица сетки: α | KL (t≥1) — 11 строк (full precision).
- Монотонность: `kl_monotone_on_grid` + `monotone_violations` (0.9→1.0: Δ = −0.0273;
  объяснение из blend_diagnostics: не-монотонность KL на краю — остаточный эффект,
  blend-чистота (per-column perturbation) при этом верифицирована `clean_rotation_verified`).
- Заметка grid vs gate (цитата endpoint_note).
- Провенанс: untracked-файлы (свои), staged-изменений от C3 — нет, канон не тронут.
- **Последняя строка: `C3_DONE`** (RC=0 без маркера = не выполнено).

## 5. Машина и протокол (AGENTS.md)

- Машина: `exp39c_pre_recalc` r1; store = артефакт E-39c_pre (не пересчитывается, только
  читается).
- Само-аудит (чек-лист p.1–9) ПЕРЕД запуском: статистика на сторонах (здесь — одна сторона:
  дискретная сетка; assert'ы §2), ветки/guard'ы (STOP-ветки — проверить exec-ом), каскад
  фиксов, json.dump (allow_nan=False, float-касты), json — только через dump_json_atomic.
- Запуск: **только** `./run_one.sh` (flock = BUSY → читать лог, не перезапускать):
  `cd /home/survivor/work/prism && setsid nohup ./run_one.sh exp39c_pre_recalc_r1 ".venv/bin/python experiments/_audit_checks/c3_alpha_star.py" &`
  (реанализ — секунды; оценка: < 1 мин).
- После прогона: само-ревью артефакта → ВНЕШНЕЕ ревью артефакта (файл) → коммит.
- **Канон не трогать** (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`,
  `docs/strayed_experiments_TZ.md` — read-only).

## 6. STOP-критерии (→ `C3_STOP` + сводка с блокером, без правки исходников)

- артефакт-источник отсутствует/не читается как JSON;
- сетка ≠ 11 точек / α-множество differs / `kl_t1(0) ≠ 0` / не-конечные значения;
- cross-check `gate.value == kl_full_nats_per_token.mean_real_tokens_t_ge_1` не сходится (1e-12);
- scipy отсутствует (метод не менять);
- корень вне (0, 0.01) — смена знака на [0, 0.01] не подтвердилась (значит, сетка
  изменилась — не интерполировать в другую точку без ревью).

## 7. Оценка времени и ресурсов

- Скрипт + само-аудит + смоук: < 15 мин. Прогон: < 1 мин (загрузка 20 КБ JSON).
- Память: пренебрежимо (артефакт 20 КБ); CPU: один поток, секунды.
- Ревью-луп: TZ R1 (≈20 мин) → фиксы → R2 при необходимости; артефакт-ревью (≈15 мин).
