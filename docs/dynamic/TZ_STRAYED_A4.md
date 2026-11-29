# TZ STRAYED A4 — E-34/E-30: PR по |Δoff²|/Σ|Δoff²| и срез all vs sentinel

Runbook: docs/dynamic/STRAYED_RUNBOOK.md §A4. Машина: `e30_pr_abs` r1.
Диск-only реанализ кэша exp27b (без модели).

## 1. Факты (входы)

1. **Кэши** (5 слоёв E-30): `/data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,22,23}.pt`.
   Все 5 содержат `P128_RAW` (проверено 2026-11-29; единственный без RAW — оригинальный L19,
   в E-30 не участвует). Провенанс (C9, TZ §1): L19 — оригинал 2026-10-02; L6/12/18/22/23 —
   ребилд 2026-10-06 (local-cpu-injection from exp27b_pool_ids_L23.pt). Артефакт E-30
   (mtime 2026-11-10) посчитан НА ЭТОМ (ребилд) кэше → воспроизведение ожидается точное.
2. **Опубликованные числа E-30** (`results/exp30_mode_decomposition.json`, полный спектр
   L18/L22 — `results/exp30_full_spectrum.json`): PR_modes med =
   L6 14.91827617808877 / L12 21.94614675498021 / L18 9.368355912300515 /
   L22 4.553373745417885 / L23 20.516983635452007; rho_gf(r=128) med =
   L6 0.06405500134763734 / L12 0.06098893168644496 / L18 0.05739533086233237 /
   L22 0.055879694745699794 / L23 0.05892504130120366 (значения из JSON, не
   округление карточки; G1 читает JSON в рантайме). Вердикт карточки:
   «PR_modes L22 = 4.6 ≤ 5 — структура в топ-модах» (4.6 — округление
   карточки; JSON med = 4.5534) (при ratio(1) = 0.48 < 1 — топ-моды
   L22 не несут сигнала; аутлайер-слой).
3. **Нуль N3** (`results/_audit_checks/null_registry.json`, id
   `N3_rho_gf_operator_random_J`, читать ПЕРВЫМ, p.6 AGENTS):
   `p_dirichlet = 0.020055348547548767`, `p_uniform = 0.03222620331167561`
   (mean по 50 дро; statistic: rho_gf(r=K) оператора P(JJᵀ)P, K=128, D=1024).
4. **Формулы — из `experiments/e21_30/exp30_mode_decomposition.py` (import, не копия):**
   `decompose_batched` (off²(1..K) через Gram-трюк, 16-Q null per-position, E34.make_Qs(16,
   seed=42)), `per_sample_stats` (E-34: медиана по позициям в блоке (dom,si), затем
   медиана/IQR по блокам), `SENTINEL_SUM = 0.5` (exp34). NEW quantity (A4, нет в E-30):
   `w_abs_r = |Δoff²(r)| / Σ|Δoff²(r)|`, `PR_abs = (Σ w_abs)²/Σ w_abs² = 1/Σ w_abs²`
   (Σ w_abs ≡ 1; guard: Σ|Δ| < 1e-30 → inf — аналог guard'а PR_modes в E-30
(Σw² < 1e-30 → inf); для PR_abs guard нов).
5. **Sentinel (конвенция E-30/E-34):** sentinel = позиция с `sum(P128_RAW) < 0.5`
   (пул 128 токенов не покрывает ≥50% raw-массы); `mask = ~sentinel` — позиции, на которых
   E-30 должен был быть посчитан после фикса. Срезы A4:
   - `all` — все 4096 позиций (4 домена × 8 доков × 128);
   - `nonsent` — sum(P128_RAW) ≥ 0.5 (протокольный срез E-30 после фикса);
   - `sent` — sum(P128_RAW) < 0.5 (сентинлы сами — вторичная диагностика).
   L6: sent_frac = 0.507 (2077/4096) — срез недегенеративен (проверено).

## 2. Метод (disk-only)

На каждый слой L ∈ {6,12,18,22,23}:
1. load кэш; keys = (dom,si,t) — 4096.
2. `E30.decompose_batched(JR_all, P128_all, E34.make_Qs(16, 42))` → per-position:
   `off2_full [N,128]`, `rho_gf_r` (r=128 индекс = 9), `rho_null_r` (16-Q, per-position).
   `torch.set_num_threads(1)` (обязательно — oversubscription, док E-30).
3. Per-position (из off2_full): `Δ(r)` consecutive (Δ(1) = off²(1)), `w = Δ/off²(K)`,
   `PR_modes_pos = (Σw)²/Σw²`, `w_abs = |Δ|/Σ|Δ|`, `PR_abs_pos = 1/Σw_abs²`.
4. Aggregation per slice:
   - `all`: `E30.per_sample_stats` (32 блока × 128 — дословно E-30, воспроизводит
     опубликованный артефакт, G1);
   - `nonsent`/`sent`: ragg — per (dom,si) медиана по имеющимся позициям, блоки с 0
     позиций пропускаются, n_blocks_used публикуется; затем медиана/IQR по использованным
     блокам. Применяется к: PR_modes_pos, PR_abs_pos, rho_gf_pos(r=128), rho_null_pos(r=128).
5. `ratio_vs_null{N3}` per (слой, срез): rho_gf(r=128) med / N3.p_dirichlet и
   / N3.p_uniform (значения — из реестра, assert |diff| < 1e-12, не хардкод).
   Дополнительно (вторично): `ratio_vs_null_empirical` = med(gf)/med(null) per (слой, срез)
   (16-Q — протокол E-30; для воспроизведения опубликованного `rho_gf_over_null_r["128"]`).
6. `top_mode_verdict_change`: факт — PR_abs(all) L22 > 5 ? (порог 5 — карточка E-30;
   PR_modes(all) L22 = 4.5534 ≤ 5 = «топ-моды» вердикт (JSON med; 4.6 — округление карточки)). Публикуется значение + bool.

## 3. Гейты (пре-рег)

- **G1 REPRO**: per слой: |PR_modes(all) − published_PR_modes[0]| ≤ 1e-4 И
  |rho_gf(128)(all) − published_rho_gf_r["128"][0]| ≤ 1e-4 (published — из
  `results/exp30_mode_decomposition.json`; детерминизм: тот же кэш, seed 42, threads=1).
  Нарушение = машина не воспроизвела артефакт → STOP + разбор (не «шум»).
- **G2 NULL_CONSISTENT**: N3 из реестра, assert |N3 − 0.020055348547548767| < 1e-12
  (dirichlet) и |N3 − 0.03222620331167561| < 1e-12 (uniform); ratio_vs_null посчитан из
  реестра.
- **G3 SLICE_CONSISTENT**: per слой 0 < sent_frac < 1 (и nonsent_frac = 1 − sent_frac);
  на этом кэше все 5 слоёв = 0.5071 (2077/4096 — общий token set, проверено
  2026-11-29); дегенеративный слой (0 или 1) — STOP (громко): срез сравнения
  неопределён.
- **VERDICT** = G1 ∧ G2 ∧ G3 → `pr_abs_recalculated`; иначе `GATE_FAIL: ...` + STOP.

## 4. Формат артефакта

`results/e30_pr_abs_recalc.json` (через `tools/artifact_io.dump_json_atomic`,
allow_nan=False — dump ПАДАЕТ (ValueError) на inf/NaN, а не заменяет; inf возможен
только при Σ|Δ| < 1e-30 (дегенеративная позиция) — не ожидается на реальном кэше
(off²(K) ~ O(1)); если случится — громкий STOP, не тихий null):
```
{
 "params": {layers: [6,12,18,22,23], K: 128, N: 4096, seed: 42,
            sentinel_sum: 0.5, sentinel_mask: "sum(P128_RAW) < 0.5"},
 "slices": {L: {slice: {n_positions, n_blocks_used,
      "PR_modes": [med,q1,q3], "PR_abs": [med,q1,q3],
      "rho_gf_r128": [med,q1,q3], "rho_null_emp_r128": [med,q1,q3],
      "ratio_vs_null_empirical": med(gf)/med(null),
      "ratio_vs_null_N3": {p_dirichlet, p_uniform}}}},
 "top_mode_verdict": {"PR_modes_L22_all": x, "PR_abs_L22_all": y,
   "threshold": 5, "changed": bool,
   "note": "изменён ли вердикт «топ-моды» L22 = 4.6 и на каком срезе"},
 "sentinel_stats": {L: {sent_frac, nonsent_frac}},
 "published_comparison": {L: {PR_modes_published, PR_modes_recalc, diff,
   rho_gf128_published, rho_gf128_recalc, diff}},
 "meta": {machine: "e30_pr_abs", machine_subrevision: "r1", machine_note,
   started_at, finished_at, script_sha256, git_commit,
   sources: {кэш×5: path+sha256, exp30 json: sha256,
             exp30_full_spectrum json: sha256 (вход runbook; cross-reference —
             A4 пересчитывает полный спектр сам),
             null_registry: sha256, exp30 script: sha256, exp34 script: sha256}},
   (exp38c* — входы A6, не A4)
 "verdict": {G1_repro, G2_null_consistent, G3_slice_consistent, verdict}
}
```
Сводка `docs/dynamic/STRAYED_A4_RESULT.md`:
таблицы PR_modes/PR_abs × 3 среза × 5 слоёв, ratio_vs_null N3, sentinel stats, ответ на
приёмку (меняет ли PR_abs вердикт «топ-моды» L22 и какой срез использован — all/nonsent/sent
все показаны, основной — all, т.к. опубликованный вердикт по all).

## 5. Приёмка (runbook)

4 числа (PR_modes, PR_abs, rho_gf, ratio) × 5 слоёв × 3 среза; вердикт подписан числом
(top_mode_verdict.changed + значения); назван ли срез (all/nonsent/sent).
Стоп-условия: кэш без P128_RAW / N3 не найден / import E-30 сломан → STOP + NOTES.

## 6. Протокол

- Запуск ТОЛЬКО `./run_one.sh a4_e30_pr_abs "python3 experiments/trackio_run.py
  a4_e30_pr_abs_r1 --rev r1 --seed 0 --device cpu --model none -- .venv/bin/python
  experiments/_audit_checks/a4_e30_pr_abs.py"` (setsid nohup; память ≥10G до лонча;
  1 CPU-задача за раз; ~8–12 мин).
- Trackio: run `a4_e30_pr_abs_r1`, stage-маркеры [A4] STAGE <имя> (start, per-layer ×5,
  artifact, finish), первая/последняя точка со started_at/finished_at.
- Само-аудит ДО запуска (чек-лист AGENTS): одинаковая статистика срезов (per_sample_stats
  vs ragg — проверить на all: ragg(all) должен = per_sample_stats(all), self-test в
  смоке); ветки/guard'ы (Σ|Δ| < 1e-30; блоки с 0 позиций); json.dump (inf →
  dump_json_atomic allow_nan=False падает — проверено смоком, что inf не возникает на
  реальном кэше); калибровки первыми (N3, published JSON).
- Смоук: `--smoke` на 1 слое (L6, sample-cap 2 дока): stdout только, проверка
  ragg(all)=per_sample_stats(all) + PR_modes vs published (tol 0.5 на малой выборке —
  только sanity, не гейт) + маркер A4_DONE.
- Порядок: TZ-ревью → фиксы → скрипт → само-аудит → смоук → run_one.sh → само-ревью
  (независимый пересчёт 1 слоя) → внешнее артефакт-ревью → коммит (git add -f артефакт,
  явные пути).
