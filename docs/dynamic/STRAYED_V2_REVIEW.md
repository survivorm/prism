# STRAYED V2 — внешнее ревью артефактов и статусов итерации 2, попытка 2 (сжатый скоуп)

Ревьюер: внешний (prism-reviewer). Промт: `docs/dynamic/V2_review_prompt_r2.md`.
Объект: 23 новые статусные строки в `docs/strayed_experiments.md` (итерация 2) + артефакты.
Бюджет: ≤45 bash / ≤20 мин — использовано 22 bash-команды, ~15 мин.

## Проверки

**1. Статусные строки (23 записи)**

A-записи (7):

1. **E-0.1** (строка 228) — PASS. `results/e01_labels_F3F.json` (TRACKED): `F.value = 0.005804543252657151` — совпадает с N1(28) в строке бит-в-бит; `meta.machine = e01_labels_F3F`, `machine_subrevision = r1` — совпадает; `verdict.verdict = e01_F3F_labels_assigned` — совпадает; `cos_p_producer.line = 263` (продюсер L263 ✓) + `G3_cos_p_broadcast = true` (scalar_broadcast ✓).
2. **E-4** (строка 517) — PASS. STOP без артефакта — допустимо по runbook: спека `docs/dynamic/STRAYED_A2_RESULT.md` существует (входы/контроли i–iii/приёмка/артефакт), провенанс: `sha256sum results/exp4_k_sensitivity.json = 3e1f761c62f5…d128d` — совпадает со спекой. См. NIT-3.
3. **E-6** (строка 556) — PASS. `results/e6_nulls_power.json`: `power_count = 21` ✓, `ρ = 0.6617647` (строка 0.662 ✓), CI `[0.24712, 0.87156]` (строка [0.247, 0.872] ✓), `ρ_excl = 0.099999…` (0.100 ✓), CI `[−0.85797, 0.90264]` ([−0.858, +0.903] ✓), per_layer `0->0 c_mean = 0.435014` (0.4350 ✓), `21->16 c_mean = 0.095735` (0.0957 ✓), `null_informative = true` ✓, machine `e6_nulls_power r4` ✓.
4. **E-34/E-30/E-30b** (строка 896) — PASS. `results/e30_pr_abs_recalc.json`: `top_mode_verdict.PR_abs_L22_all = 4.965846` (4.966 ✓, threshold 5.0, `changed = false` — «топ-моды» (≤5) не меняется ✓); nonsent L22 `PR_modes = 2.4016 / PR_abs = 2.4263` (2.40/2.43 ✓); `published_comparison`: 5 слоёв {6,12,18,22,23}, все `*_diff = 0.0` (G1 бит-в-бит ✓); machine `e30_pr_abs r3` ✓; verdict `pr_abs_recalculated` ✓.
5. **E-32r.2/3/3.1** (строка 950) — PASS. `results/exp32r_hc3_v2.json`: `n_B_sig = {old_buggy: 0, new_hc3: 5, cluster: 4}` (0/6, 5/6, 4/6 ✓), `old_verdict_status = "WITHDRAWN in revision v2"` ✓; L23 `alpha_p_new = 0.0129342` (p = 0.0129 ✓) vs `alpha_p_cluster = 0.0806217` (p = 0.0806 ✓); `n_docs = 32` (G = 32 ✓), `cluster_df = 31` (df = 31 ✓); machine `hc3_sandwich v2` ✓; «окончательный» — совпадает с summary артефакта («окончательный вердикт по (B) — по cluster-SE»).
6. **E-38c** (строка 1166) — PASS. `results/exp38c_gate_v2.json`: observed `min_ratio_t_old` = 0.07141…0.08937 («0.071–0.089» ✓) < `N4_published.q01 = 0.151221` (0.151 ✓); local-гейт `min_ratio_t_local` = 0.45331…0.92747 («0.45–0.93» ✓) > `N4_local_MC.q01 = 0.088835` (0.0888 ✓) на 6/6 слоёв; machine `exp38c_gate_v2 r2` ✓; verdict `gate_v2_recalculated` ✓; `G1_repro_old = true` (tol 1e-4; «diff ≤ 6.6e-6» в строке не хранится в артефакте, но совместимо).
7. **E-38g** (строка 1878) — ЧИСЛА PASS, ПУТЬ FAIL. См. MAJOR-1 (указанный файл не существует) и MINOR-2 (нет machine-поля). Числа в реальном файле `results/exp38g_null_recalc.json` (TRACKED): `mc.mean = 0.09952298` (0.099523 ✓), `mc.sd = 0.00382743` (0.003827 ✓), `mc.q01 = 0.09083242` (0.090832 ✓), `threshold.mu3sigma = 0.08804071` (0.088041 ✓), `observed.value = 0.05959701` (0.0596 ✓), gap = 0.028444 (строка 0.0284 ✓); verdict `anti_correlated_at_mu3sigma` = «хвосты антикоррелированы» ✓. «−10.6σ» — см. NOTES-1.

B/C-записи, spot-check 5 (E-2, E-3, E-17, E-19, E-39c_pre):

8. **E-2** (354) — PASS. `results/e2_argmin_stability.json`: machine `e2_argmin_stability r4` ✓, `verdict.status = argmin_stable` ✓, `cross_check.vs_official_jacobian_gap = 8.940697e-08` (8.94e-08 ✓), якоры stability(K=64) `{6:1.0, 12:1.0, 18:1.0, 22:0.933, 23:1.0}` ✓, `n_layers_pass_flip = 5` ✓, `n_layers_pass_floor = 3` (3/5, floor 0.9100/0.9950 на L22/L23 не превышен ✓).
9. **E-3** (393) — PASS. `results/e3_scope_identity.json`: machine `e3_scope_identity r3` ✓, `verdict.status = scope_identity_learnedW_removed` ✓, `random_orthogonal mean = 1.001685, std = 0.007018` («1.002±0.007» ✓).
10. **E-17** (1615) — PASS. `results/exp17_fd_gate_v2.json`: machine `exp17_fd_gate_v2 r4` ✓, `gate.fd_central = −0.0913607946` (−9.136079e-02 ✓), `analytic = −0.0913811624` (−9.138116e-02 ✓), `rel_central = 0.0002228883` (2.229e-04 ✓), `gate_passed = true` (PASS ✓), `on_fail = "warn (rc=0, no os._exit)"` (FATAL→WARN ✓), `eps = 0.01` ✓, `pool_fp = 58d0612d6a2f3b27` ✓; «было: rel 0.164 FATAL» — `previous_run.rel_fwd = 0.1639, run_rc = 3` ✓.
11. **E-19** (1670) — PASS. `results/exp19_provenance.json`: machine `exp19_provenance r1` ✓, `commit = 72a50df…` (72a50df ✓), `baseline_gate.ref = 0.5999650210142136` ✓, `delta = 1.7717481e-05` (1.77e-05 ✓), `gate = "pass"` ✓, `params_base_bridge = 0.75 → "fail"` (explanation: 0.75 = финал exp16 v1 = 0.7543 ✓), `artifact_exp19.sha256 = 3e2d64bd…` (строка «3e2d64bd…» ✓).
12. **E-39c_pre** (2037) — ЧИСЛА PASS, ПУТЬ FAIL. См. MAJOR-2. Числа в реальном файле `results/exp39c_pre_recalc.json` (TRACKED): `alpha_star.linear.full = 0.00371306` (0.00371 ✓), `alpha_star.spline.full = 0.00554764` (0.00555 ✓), `kl_monotone_on_grid = false` ✓, `monotone_violations = [[0.9, 1.0]]` («нарушение монотонности 0.9→1.0» ✓).

Честность формулировок (3 grep'а):

13. **(i) clean-маркеры** — PASS. `grep -c` по `docs/paper.md` и `docs/ref-exp.md` для 7 маркеров, объявленных снятыми без pending-пометки («лучшая пара слоёв», «обратная перестановка восстанавливает», «P0 закрыт», «только rank-permutation», «инвариантна к слою», «сферная гипотеза», «на уровне random»): **0 совпадений в обоих файлах**. «4 пика при Δ = 1/8/16/64» (E-31, строка 1072): ref-exp.md:819 теперь формулирует это как «утверждение … **не воспроизводится**» — снимание подтверждено; единственный хит «4 пика» в ref-exp:3063 — другой контекст (pre-flight dP/границы).
14. **(i) E-38h** — PASS с NIT. Хитов `E-38h` в `docs/paper.md` = 1 (paper.md:411: «(E-38h/i — cached-h, не fixP)») — указатель на карточку, не цитирование BLOCKED-результата; «больше не цитирует» в строке 1294 слегка завышено (NIT-1).
15. **(ii) pending-маркеры из STRAYED_V1_AUDIT.md** — PASS. Все проверенные маркеры реально в каноне: «Нужен полный ранг» (ref-exp, 1 хит, :443), «flattening» (ref-exp, 6 хитов, вкл. :1457/:1468/:3083), «at_random, lens_validity_suspect» (ref-exp.md:1108 — дословно), «KL(dr4) = KL(dr32) bitwise» (ref-exp, 1 хит, :1227), «logit-KD-контроль подтверждает» (paper.md, 1 хит, :84), «46 флипов» (paper.md, 1 хит, :677 — D-плита E-94a–i, не в 23).

**2. §9-команды** — PASS (все 5):

16. `bash tools/gate_all.sh` → **RC=0** (total=56s; gate_paths rc=0, gate_artifacts rc=0, invalid=1/nonfinite=5 — allowlisted).
17. `.venv/bin/python tools/artifacts.py verify` → **RC=0** («58 записей, проблем 0»).
18. `grep -c "Статус (итер. 2)" docs/strayed_experiments.md` → **47** ✓.
19. CJK-гейт: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" docs/strayed_experiments.md docs/dynamic/STRAYED_V1_AUDIT.md | wc -l` → **0** ✓.
20. `jq 'keys | length' results/_audit_checks/null_registry.json` → **11** (≥6 ✓; дополнительно `jq '.nulls | length'` = **8 nulls**, совпадает с V1 «8 nulls ≥ 6»).

**3. Спот-проверка машин (5)** — PASS:

21. E-6: `machine = e6_nulls_power / r4` ✓; `script_sha256 = e59ce8f7…786c` = `sha256sum experiments/_audit_checks/a3_e6_nulls_power.py` ✓; артефакт TRACKED ✓.
22. E-38c: `exp38c_gate_v2 / r2` ✓; `script_sha256 = 71927d71…a195` = `sha256sum experiments/_audit_checks/a6_exp38c_gate_v2.py` ✓ (в артефакте `script_path = None` — NIT-2); артефакт TRACKED ✓.
23. E-19: `exp19_provenance / r1` ✓; sha = `sha256sum b6_exp19_provenance.py` ✓; TRACKED ✓.
24. E-2: `e2_argmin_stability / r4` ✓; sha = `sha256sum b1_e2_argmin_stability.py` ✓; TRACKED ✓.
25. E-3: `e3_scope_identity / r3` ✓; sha = `sha256sum b2_e3_scope_identity.py` ✓; TRACKED ✓.

**4. CJK на RESULT-файлах** — PASS:

26. `grep -lP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" docs/dynamic/STRAYED_*RESULT*.md docs/dynamic/STRAYED_V1_AUDIT.md | wc -l` → **0** ✓.

## MAJOR

- **M1. E-38g (docs/strayed_experiments.md:1878): путь артефакта указывает на несуществующий файл.** Строка: `results/_audit_checks/c6_exp38g_null.json` — файла нет на диске и никогда не было в git (`git log --all` по пути пусто). Реальный артефакт: `results/exp38g_null_recalc.json` (TRACKED, все 6 чисел строки в нём совпадают — см. проверку 7). Те же ошибки — в таблице STRAYED_V1_AUDIT.md (страница «запись → статус → провенанс»). Чинить: заменить путь в строке и в V1-таблице на `results/exp38g_null_recalc.json`.
- **M2. E-39c_pre (docs/strayed_experiments.md:2037): путь артефакта указывает на несуществующий файл.** Строка: `results/exp39c_pre.json` — нет на диске и в git. Реальные файлы: `results/exp39c_pre_recalc.json` (TRACKED; числа α*, kl_monotone_on_grid, violations — все совпадают) и `results/exp39c_pre_kl_surgery.json` (исходный прогон). Чинить: указать `results/exp39c_pre_recalc.json`.
- **M3. E-13 (строка 711) + E-38d (строка 1243): общий путь артефакта указывает на несуществующий файл.** Строки: `results/_audit_checks/c8_e13_e38d_null_ci.json` — нет на диске и в git. Реальный артефакт: `results/exp13_e38d_null_ci.json` (TRACKED, `machine = exp13_e38d_null_ci r5` — совпадает со строками). Чинить: обе строки + V1-таблица.

Общий корень M1–M3: систематический паттерн именования в строках воркера (префикс `results/_audit_checks/cN_` / отсутствие суффикаса `_recalc`); сами артефакты существуют, трекаются и числа в них сходятся — дефект только в провенанс-указателях. 4 строки из 23 затронуты.

## MINOR

- **m1. E-39a: артефакт не в git.** `results/e39a_identity_note.json` игнорируется `.gitignore:47` (`results/*.json`) и не force-added (`git ls-files` — не отслежен; `git check-ignore` подтверждает). Все остальные цитируемые артефакты TRACKED. Числа на диске проверены: `ratio = 54.6596` (54.66 ✓), `A_perp = 0.05256` (0.0526 ✓), `B_not_perp = 9.7529` (9.75 ✓), `C_noop = 10.3787` (10.38 ✓), machine `e39a_identity_note r2` ✓. Чинить: `git add -f results/e39a_identity_note.json` + коммит.
- **m2. E-38g: в артефакте нет `machine`/`machine_subrevision`.** В `results/exp38g_null_recalc.json` — только `meta` (experiment, script_sha256, git_head, sources); строка 1878 утверждает «машина exp38g_null_recalc r2», но machine-идентичность вычитается только из имени файла. Чинить: дописать machine/subrev в артефакт (конвенция остальных машин) или убрать claim из строки.

## NIT

- **NIT-1.** E-38h (строка 1294): «тег E-38h больше не цитируется» — в paper.md:411 остаётся одно вхождение «(E-38h/i — cached-h, не fixP)» (указатель на карточку, не цитата результата). Формулировку смягчить: «результаты E-38h больше не цитируются».
- **NIT-2.** E-38c: `script_path = None` в артефакте (sha есть, скрипт идентифицирован как `a6_exp38c_gate_v2.py`, sha совпал) — для единообразия с остальными машинами заполнить поле.
- **NIT-3.** E-4 (строка 517): «провенанс (sha256 exp4_k_sensitivity)» — в спеке A2 записан sha256 артефакта `exp4_k_sensitivity.json` (3e1f761c… — сверено по диску ✓), скрипт `experiments/e01_10/exp4_k_sensitivity.py` (sha на диске db4d61b4…) указан по имени без sha. Строка двусмысленна, но покрыта спекой.

## NOTES

1. **E-38g «−10.6σ»:** из хранимых `mc.mean = 0.09952298`, `mc.sd = 0.00382743` выводится (mean − observed)/sd = **−10.43σ**, не −10.6σ (отклонение ~1.6 %). Артефакт σ-величину не хранит, источник −10.6σ (возможно, рун r1 с другими mean/sd) не установить → сомнение зафиксировано, MAJOR не ставится. Gap = 0.0284 (0.028444) и порог 0.088041 сходятся точно.
2. **E-39a «ρ_noise = 2e-4»:** артефакт сам формулирует остаток 0.000297 как «≈2e-4» (identity/claim); строка повторяет формулировку артефакта — расхождением не считается.
3. **Непроверено (бюджет):** числовые детали b/c-строк вне 5 spot-check (E-8, E-18, E-36, E-37, E-11a — машины/пути не сверялись с артефактами; для E-28/E-29 проверено только существование артефакта `results/e28_e29_angles_nulls.json`); D-плиты 2026-11-24/27 (E-1, E-5, E-9/E-14, E-10a-c, E-11b/c, E-12c, E-27.5/27.6, E-31, E-38h/i, E-45, E-39b, E-39f, E-39m, E-39j, E-39-suppl, E-46, E-94a–i, E-38e) — вне скоупа 23; E-31 sentinel 50.7 % / 77.6 % пар; sha-сверка скриптов e39a/e30/e01/e32r/e38g (только 5 по заданию §3); рабочая копировальная ветка `results/` в git dirty (много `M`) — не в скоупе.
4. Канон-правки «заказчик правит» (pending-маркеры) на момент ревью действительно ещё в каноне — согласовано с строками и с таблицей pending V1-аудита; это ожидаемое состояние, не дефект.
5. §9-гейты и CJK-гейты зелёные; `null_registry` содержит 8 nulls (≥6).

## VERDICT: REVISE

4 статусные строки из 23 (E-13, E-38d, E-38g, E-39c_pre) ссылаются на несуществующие пути артефактов (MAJOR-1…3, один систематический паттерн именования); плюс 2 MINOR (артефакт E-39a не в git, в артефакте E-38g нет machine-полей). Все 47 статусных строк на месте, §9-гейты зелёные, все сверенные числа совпадают с артефактами, машины/вердикты/sha-скриптов подтверждены, честность формулировок (clean/pending маркеры) подтверждена. Не FAIL: дефекты — в провенанс-указателях, а не в числах, гейтах или каноне; фикс механический (правка 4 путей + 1 force-add + 1 дописанное поле).

STRAYED_V2_DONE

## Резолюция (исполнитель, 2026-11-29, post-REVISE)

- **MAJOR-1/2/3 — закрыты:** 4 статусные строки исправлены (`docs/strayed_experiments.md`: E-13, E-38d → `results/exp13_e38d_null_ci.json`; E-38g → `results/exp38g_null_recalc.json`; E-39c_pre → `results/exp39c_pre_recalc.json`) + та же правка в таблице `STRAYED_V1_AUDIT.md`. Все 3 пути — tracked в git, файлы существуют, числа в них (z = −10.43, α* = 0.00371/0.00555, machine-поля) сверены с строками.
- **N-1 (−10.6σ) — закрыто:** строка E-38g и таблица аудита — z = −10.43 (из `results/exp38g_null_recalc.json`, meta.observed.z = −10.431549490315732).
- **MINOR-1 — закрыт:** `results/e39a_identity_note.json` force-added в git (`git ls-files` подтверждает).
- **MINOR-2 — снят как false positive:** machine/machine_subrevision ЕСТЬ в артефакте E-38g — вложенные в `meta` (meta.machine = "exp38g_null_recalc", meta.machine_subrevision = "r2"); ревьюер смотрел только top-level keys. Для единообразия с другими машинами поле продублировать в top-level при следующем перепуске (NIT, не блокер).
- **NIT-1 (E-38h «тег не цитируется» → paper.md:411)** — принят как NIT: формулировка «результаты E-38h больше не цитируются» точней; правка строки — в следующий док-проход (не блокер).
- **NIT-2/3** — зафиксированы, не блокер.

## Re-verify: см. `docs/dynamic/STRAYED_V2_REVIEW_R2.md`
