# Ревью ПРЕРЕГА T0.8 (AT0_8, r2) — строгое, точка в точку

Ты — независимый ревьюер ПРЕ-РЕГИСТРАЦИИ клетки T0.8 (AT0_8 r2). Найди ВСЕ ошибки ДО
прогона. НЕ доверяй тексту — сверяй каждое число с артефактами. Каждый пункт: где/что/
почему (с вычислением)/чинить/серьёзность (БЛОКЕР|ПРАВКА|КОСМЕТИКА).

**Важно (бюджет):** пиши файл РЕЗУЛЬТАТА ИНКРЕМЕНТАЛЬНО — после КАЖДОГО раздела
перезаписывай файл целиком (молчаливая смерть с RC=0 уже съедала предыдущий раунд).
Бюджет: ≤18 tool-вызовов. Приоритет: (1) численные сверки, (2) щели партиции, (3) остальное.
Не читай лишнего — только список ниже.
**Если какой-либо sha НЕ совпадает — это БЛОКЕР: запиши его в файл результата и стоп.
НЕ копать git-историю (прошлый запуск потратил весь бюджет на это).**
Примечание: pin field.py в пре-реге актуален (bcc607c5…, гейт G5b в скрипте).

## Входы
1. `/home/survivor/work/prism/docs/AT0_8_prereg.md` — ОБЪЕКТ РЕВЬЮ (r2).
2. `/home/survivor/work/prism/results/AT0/store/1af1e9f3c1f14ba8.json` — T0.1 store:
   `per_doc` (96 доков; layers/23/{h_raw,du_unit,v_tangent}/{mean,median}: поля
   rho, rho_Tk, f_dc, r, N, K, D) + `prereg/4_plateau_vs_fDC/v_tangent` (анкор P4).
3. `/home/survivor/work/prism/results/AT0/AT0_3_AREA.json` — T0.3 frozen:
   `results.period_structure.per_doc` (loopy 41 / clean 53 / remainder 2; p-мапы).
4. `/home/survivor/work/prism/experiments/at0/AT0_1_accounting.py` — p4_plateau,
   _perm_stat, null_permutations, _p_perm_two_sided, boot_diffs (конвенции null/бута).
5. `/home/survivor/work/prism/experiments/at0/AT0_3_area.py` — detect_period (~стр 405).
6. `/home/survivor/work/prism/experiments/at0/AT0_8_vtanp.py` — СКРИПТ (r2; сверка
   «пре-рег → код»: estimand'ы, сиды, гейты, вердикты).
7. `/home/survivor/work/prism/prism/field.py` — acf_moments (смысл rho vs rho_Tk), f_dc.

## Проверки (приоритет)
A. **Числовые сверки (обязательные, с вычислениями):**
   1. P4-анкоры r2-пре-рега §5 == T0_ACCOUNTING.json (est_median/CI/null_E/p_perm/n_docs)
      — точные биты (store-null — старый r4-снимок, не путать).
   2. G1-воспроизводимость: per-doc S_doc = mean(rho_Tk[8:96]) − f_dc (51 док, store
      per_doc) → boot-медиана (np.array! seed 117, B=1000, rng.integers(0,51,51) —
      вербати boot_diffs) == anchor до 1e-12? (супервизор получил diff 0 — перепроверь.
      Осторожно: python-ЛИСТ + ndarray-индекс = TypeError; T0.1 делает np.array(diffs).)
   3. T0.3 p-map: в AT0_3_AREA.json ровно 30 det p∈7..32; remainder = {own_w0, own_w4}
      (поимённо); arm A ∩ arm B = ∅ (arm B — clean∩K96).
   4. (опционально) v_tangent ACF store == пересчёт vpath/acf_moments (G3 — супервизор
      НЕ проверял бит-eq ACF, только S_doc; если есть время — 1 док).
B. **Щели партиции вердиктов (пре-рег §6):** найди комбинации (A_sig, B_sig, lrA, lrB),
   которые не покрываются (a)/(b)/(c) и не упали в NOT_RESOLVED-логику кода
   (AT0_8_vtanp.py: блок «вердикт»). Для каждой: это заявленная щель или баг?
   Проверь граничные: fA=5.0 (>=5 vs >5), fA=None при A_sig (возможно? line_ratio None
   у всех детект-доков — при S_doc ≤ 0: реалистично?), fdr=0 → p=0 (n_det≥1).
C. **Код ↔ пре-рег (AT0_8_vtanp.py):** сиды dir-matched (2026 + doc_idx·1009 + s,
   sorted(81)) и pair-block ((s+1)·1009+i, i — индекс в sorted(53 nondegen), как в T0.1
   main flow стр ~893–907: pool5 = list(nong), nong = sorted(nondeg)); detect_period
   вербати T0.3 (сравни строка в строку с AT0_3_area.py); s_doc/perm_stat вербати T0.1;
   binom_two_sided: формула 2·min(P≤k, P≥k) — корректна для p0=0/1?; line_ratio —
   guard S>0; G1b: bn = median по строкам (pool) per seed — как в T0.1
   (_null_sel + np.median(axis=0))?; est в G1b — тот же est что в G1 (boot
   медиана 51)?; smoke-ветка не ломает гейты (G1–G3/G5 пропущены — declared?);
   trackio: name at0_8_vtanp_r2, crash-finish, config (device/model/revision/script_sha/seed);
   _clean: non-finite → ValueError (не NaN в JSON).
D. **Null'ы и статистика:** dir-matched (unit-нормы, направления rандом) — содержательный
   null по paper §6 п.23 (content-matched; operator-null неприменим — обоснование в
   пре-реге достаточно?) — перепроверь логику; per-doc первичный уровень, B=199,
   p=(1+#≥)/(B+1) — согласованно с T0.1 (NNULL=199)?; мультипликативность: 2 per-doc
   p-канала (p_S, p_Rk) + 2 arm-канала — пре-рег «мультипликативность не заявляется» —
   достаточно?; line_ratio_null — тот же функционал что line_ratio реального?

## Формат результата
Файл `/home/survivor/work/prism/docs/AT0_8_review_r1.md` (инкрементальные перезаписи):
```
# Ревью пре-рега T0.8 (AT0_8 r2)
## Вердикт: PASS | REVISE | FAIL
## Числовые сверки (таблица: объект, пре-рег/код, артефакт, совпадает?)
## Пункты (F1, F2, …):
F1. [БЛОКЕР|ПРАВКА|КОСМЕТИКА] <место>
   что: ...
   почему (число/цитата): ...
   чинить: ...
## NOTES (сомнение без разрешения → STOP-запись)
AT0_8_PREREG_REVIEW_DONE
```
Финальная строка файла И финальная строка вывода: AT0_8_PREREG_REVIEW_DONE.
Чужие файлы НЕ менять. Python: /home/survivor/work/prism/.venv/bin/python (read-only,
/tmp). Критерий STOP: неразрешимое сомнение → STOP + NOTES (не додумывать).
