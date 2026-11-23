# КОД+артефакт-ревью AT0_3 SYCL (r3): дельта vs HEAD df81a26

Роль: НЕЗАВИСИМОЕ внешнее ревью (round 3) экспериментального стрима AT0_3
(sycl_prism — SYCL-библиотека на iGPU). Репо: /home/survivor/work/prism.
**Только чтение: ни один файл репо не менять.** Вывод — ОДИН файл:
`docs/dynamic/AT0_3_CODE_REVIEW_r3.md` (только он; ничего другое не писать в репо).
Финальный маркер в конце файла и в конце вывода: `AT03R3_REVIEW_DONE`.

## Предыстория
- r1 (REVISE, C1–C4) и r2 (PASS, C5–C6 NIT) — `docs/dynamic/AT0_3_CODE_REVIEW_r{1,2}.md`
  — закрывали состояние на коммите b389d5c (eigjac v5.3, fill-фикс, тесты m-28/curve/zero).
- С r2 по текущее рабочее дерево НАКопилась новая дельта (незасмотренная):
  векторизованный eigjac (sycl::float4), gemm N-чанкинг-переписывание, NaN-resid,
  перетюнинг EIGJAC_CHUNK, все сегодняшние py/test-фиксы. Это и есть предмет r3.
- Полный прогон сьюта (19 тестов, iGPU, Level-Zero): **19/19 PASSED, RC=0,
  253.6s** — лог `/tmp/AT0_3_suite_final.log` (свежий, от финального состояния).
- TZ: `docs/TZ_sycl_new_ops.md` (v5.3) — контракты операций §2.1–2.6, тесты §2.7.
  АГENTS.md (корень) — чек-лист само-аудита (ревью не заменяет его, но сверяется
  с теми же ловушками).

## Предмет ревью (дельта vs HEAD df81a26)
`git diff HEAD -- sycl_prism/` — 4 файла:
1. `sycl_prism/src/prism_sycl.cpp` (+115/−47):
   - gemm N-чанкинг: `gemm_tile(..., Nfull, Nc, c0)` — B-чтение `B[(k0+rb)*Nfull + col0+cb]`,
     C-запись `C[row*Nfull + c0+col0+lc]` (раньше: B со смещением `c0*K` и Nc-стрейдом —
     баг wide-gemm); чанкинг `N_chunk = floor_to_tile(32e9/(2*M*K), TC)`.
   - `eig_postprocess`: NaN→NaN в resid: guard `(nrmA != 0.0)` вместо `(nrmA > 0.0)`
     (NaN > 0 = false ⇒ NaN глушился в 0.0).
   - eigjac: векторизованный sweep (sycl::float4-ветка) — проверить против скалярной
     математики ротации (целые формулы — в r1-ревью чек-лист Б, они не должны меняться).
   - `EIGJAC_CHUNK = 64` (было 256) + комментарий перетюнинга; `chunk_max =
     (n>128) ? EIGJAC_CHUNK/16 : EIGJAC_CHUNK` (n=256: чанк 4).
2. `sycl_prism/py/prism_sycl.py` (+39/−8):
   - `eigbot`: `_eig_check_args` ДО host-Cholesky (r≥n ⇒ PS_ERR_ARG, не
     «Matrix is not positive definite»); helper + дублирующий guard в `_eig_call`
     (и в C++ eig_impl) — оценить дублирование.
   - `svd_top`: (а) вход — любой f32-расклад (`np.ascontiguousarray(_f32(A))`,
     не строгий `_contig32` — тест TZ §2.7 передаёт Hc32.T); (б) обе ветки
     `gemm(…, np.ascontiguousarray(U_r/V_r[:, nz]))` — np 2.5 даёт T-view при
     маска-индексации по не-contiguous слайсу; (в) σ=0 ⇒ явные 0-векторы в ОБАХ
     выходах (m<n: U0, m≥n: V0).
3. `sycl_prism/py/test_new_ops.py` (+106/−40ish):
   - `_rel_eig`: f64-эталон по блокам колонок (BLK=8192) — память wide-форм (TZ n-17).
   - `test_eigjac_sweep_time_guard`: TЮНИНГ-луп с hang-check-гардом (монотонность:
     4·t(prev)−0.3с > 4с ⇒ пропуск), C_FIXED=64, гейты «n128_c64 ≤ 4с»,
     «n256_c(C/16=4) ≤ 4с», «C_measured == C_FIXED».
   - `test_gagg_composition`: (а) `assert d[j] < 1e-3` (было `d` — массив ⇒ ValueError);
     (б) S5b — масштабно-инвариантный остаток ‖Gv−λv‖/(‖G‖·‖v‖) ≤ 1e-4 (было
     /|λ| ≤ 1e-5 — недостижимо на f32-данных, weak λ; обоснование в комментарии).
   - `Gsmall = ps.gemm(Jagg32, np.ascontiguousarray(Jagg32.T))`.
4. `sycl_prism/run_local.sh` (+9): шаг 3b — pytest new-ops с DEVICE_OK-guard.

Артефакты прогона (все `results/AT0_3/`): `eigjac_tuning.json` (n128_c1=0.312,
c16=0.464, c64=1.364, n256_c4=2.708; c256 в этом прогоне не запускался —
монотонный пропуск), `eigjac_jcache.json`, `eigjac_convergence.json`,
`eigtop_eigbot_jcache.json`, `gagg_composition.json` (s5b_rel_max ≤ 4.8e-6,
subdist ≤ 6.6e-4), `svd_top_hdocs.json` (σrel ≤ 8.6e-7). Лог: `/tmp/AT0_3_suite_final.log`.

## Обязательные проверки (по приоритету)
1. **gemm N-чанкинг (C++)**: индексация B-чтения/C-записи/граней (OOB) —
   Nfull vs Nc vs c0 во всех местах gemm_tile; чанк-луп в gemm_impl (покрытие всего N,
   непересечение записей, детерминизм порядка). Связь с тестами test_gemm_wide/oob/determinism.
2. **eigjac float4-ветка**: формулы ротации идентичны скалярным (r1 чек-лист Б —
   th/c/s, x-обновления, V-блок, fudge-guard) — сравнить построчно; ветвление
   float4/скаляр (n кратно 4? хвост?); offdiag-редукция; fill curve (r1/r2 —
   k=(stop_sw>0)?stop_sw:max_sweeps — не сломан ли при векторизации).
3. **EIGJAC_CHUNK=64**: согласованность C++-константы ↔ test C_FIXED ↔ комментарии;
   chunk_max для n=256 (=4); обоснование перетюнинга в комментарии (замеры 19.11).
   Гейт 4с в TZ §2.7 сохранён?
4. **svd_top**: контракты TZ §2.4 (S descending torch-конвенция, σ=0 ⇒ 0-векторы
   в обоих выходах, конвенция Vh); ветки m<n и m≥n симметричны; ascontiguousarray —
   все пути gemm; вход-расклад: допустимо ли отклонение от strict-контракта gemm
   (TZ-позиция, аргументация в комментарии).
5. **eigbot guard**: порядок (args → Cholesky → _eig_call); дублирование
   (py helper / _eig_call / C++) — избыточно ли, ломает ли что-то; сообщение
   PS_ERR_ARG.
6. **NaN-resid** (eig_postprocess): семантика «NaN во входе → NaN в resid» vs
   TZ §2.2/README; guard (nrmA != 0.0) — нулевая матрица (0.0, не NaN)?
7. **Тесты §2.7**: S5b-метрика — масштабно-инвариантность, граница 1e-4 vs
   замеры (max 4.8e-6); d[j]-фикс; tuning-гейты (монотонный пропуск — корректна ли
   логика: не пропускает ли он валидный C? C_measured при skip); m-28/curve/zero —
   не затронуты дельтой (сверка с r2).
8. **run_local.sh 3b**: шаг не ломает остальные (|| echo), DEVICE_OK-guard,
   порядок шагов.
9. **Артефакты vs лог**: числа в json ↔ печатные/фактические (tuning, gagg, svd,
   jcache, convergence); ничего лишнего в results/AT0_3.
10. **AGENTS.md-ловушки** (чек-лист): одинаковая статистика на сторонах сравнения;
    guard'ы протестированы (fudge — r1, tot>0 — zero-тест, Cholesky/args —
    degradation-тест, curve-size — zero-тест); json.dump (numpy/NaN —
    float()/round, None→null); дедуп/мёртвый код в дельте; «мелочи».

## Формат
- sha256sum ключевых файлов (sycl_prism: 4 файла дельты + 6 артефактов) — в начало.
- `VERDICT: PASS | PASS_WITH_MINORS | REVISE | FAIL` + нумерованный список находок
  (severity MAJOR/MINOR/NIT, файл:строка, что не так, как исправить).
- Числа — ТОЛЬКО из файлов/логов, не домысливать.
- Финальный маркер: `AT03R3_REVIEW_DONE` (в конце файла И в конце вывода).
