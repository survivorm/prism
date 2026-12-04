# Внешнее ревью R3-B — КОД `experiments/e16/e16s_sb4_mlp.py` (r3-машина)

Роль: независимый ревьюер кода (до прогона; exec-проверки разрешены, read-only для чужих
файлов). ТЗ НЕ ЧИТАТЬ целиком — только §3/§4/§5/§6 `docs/TZ_E16S_SB4.md` (r3, sha256
`acb52e6d…`) как спека.

## Читай (после каждого файла — ответ ≤ 2 строк)
1. `experiments/e16/e16s_sb4_mlp.py` (sha256 `a7d285ab459e6635164493ec8e2049a843168130d6952624633a375a5d42e37e` — сверь).
2. `docs/TZ_E16S_SB4.md` — только §3 (классы), §4 (гейты), §5 (метки), §6 (артефакт/trackio).
3. `tools/artifact_io.py` — подпись dump_json_atomic.
4. `experiments/e16/e16s_sb2_sweep.py` — Trackio (finish-guard), kfold/doc_slices/solve_ridge.
5. `experiments/e16/e16s_sb3a_layers.py` — loo_select/fold_grams/sse_gramm (L1-импорт).

## Ключевые проверки (сам аудит, exec-проверки обязательны)
1. **Конвенция σ (критично)**: `fold_sigma` — rms = ‖x‖/√n (НЕ ‖x‖.√/√n; в r2 было
   лишний sqrt — поймано мини-тестом: σ=0.0336 вместо ≈1). Проверь формулой + exec на
   randn(1024,1024) (σ ≈ 1.0). Где σ считается (train? тест не смотрит?)? x/σ — в фите И в
   предикте (l2_fold_sse, g_noise_real, preflight)?
2. **fit_g (чанковый путь)**: масштаб C/n — градиент = полному full-batch (exec-проверь:
   два fit'а — чанковый и полный — diff < 1e-5). Оптимизатор-степ на эпоху — один?
3. **Ветки/guard'ы**: каждый return; `devs` — нет дублей гейтов; `nr` (G-noise-real) —
   определён ДО diagnostics/claim? `l2_models` — 16 моделей (2 wd × 8 фолдов),
   g_stats использует best_wd? Partial-публикации — все содержат gates/l1?
4. **G-noise-real**: δ = 0.1·rms(r_train) (rms = ‖r‖/√n); фит на r*_train (включая
   внедрённую нелинейность), оценка r*_test; STOP (devs.append) при провале; до L2-сетки?
5. **Импорт L1**: l1_machine — A_k строится из fg (не из folds — в folds нет ключа "G"!) —
   проверь; loo_select-конвенция = SSE_L1 (A = W+I, W=(G_tr+λI)⁻¹(B_tr−G_tr));
   G-consistency: rel_diff < 1e-9 vs артефакт (exec-пересчёт на сторе, 1 слой, threads 12).
6. **Сам-аудит по AGENTS.md чек-листу**: (п.1) одинаковая статистика на сторонах
   (L1/L2: та же цель H_F, тот же input h_Q, те же фолды, SSE на одном тесте); (п.3)
   каскад: return_model=(sse,g,sig) — все потребители; (п.4) json: NaN-пути
   (sc_nl_a=None → строка; v_k деление; round() float'ов); (п.7) trackio: двойной
   finish (Trackio.finish guard self.done — проверь в e16s_sb2_sweep.py); main: tr создаётся
   ДО self_check (MINOR 4c), self_check(tr) — tr.stage("self_check")?
7. **Метки (§5)**: verdict = YES ⇔ nl_effect > max(2·nl_se, 0.05); иначе NO; nl_se =
   stdev(v_k)/√8; claim — скоуп + next_step + budget (обе ветки).
8. **Синтетика (b)**: _syn_data(scale) — x = scale·randn; y = x + 0.3·tanh(0.5x) +
   0.05·scale·eps — шум масштабируется? (В r3-ТЗ: «шум 0.05·4.02·ε».)
9. **Константы/имена**: CHUNK=1e6; EPOCHS=60; WDS=(0.0, 1e-2); T_BUDGET=3.5h;
   T_PREFLIGHT_STOP=3.2h; TH/INJECT/SYN_SCALE_B — совпадают с ТЗ r3?

## Формат (ФАЙЛ: `docs/dynamic/SB4_TZ_REVIEW_R3B.md`)
- Шапка: файлы + sha (скрипт, ТЗ, artifact_io, sb2_sweep, sb3a).
- `VERDICT: PASS | REVISE | FAIL`.
- `[MAJOR] n:` / `[MINOR] n:` / `[ОК n]` — где (строка)/что/почему/серьёзность.
- Итог 1–2 строки.
- **Пиши файл ЧАСТЯМИ**: первый `write` ≤ 25 строк, далее `cat >> ... <<'EOF'` блоками
  ≤ 20 строк. После каждого чтения — ≤ 2 строки в чат. Финальный ответ ≤ 3 строки.
- ПОСЛЕДНЯЯ СТРОКА файла И вывода: `SB4_TZ_REVIEW_R3B_DONE`.
## Ограничения
- Писать только в `docs/dynamic/SB4_TZ_REVIEW_R3B.md`. Числа — только из файлов/замеров.
- exec-проверки (python3) — разрешены, read-only для чужих файлов; стор
  /data/e16s_sb3a/sb3a_layers.pt — не трогать (можно torch.load read-only).
- Сомнение → [MINOR] с вопросом.
