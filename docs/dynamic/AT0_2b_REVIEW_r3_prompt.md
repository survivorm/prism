# Ревью AT0_2b r3: минимальный патч F1–F4/M1–M3 (код + артефакт)

Роль: внешнее ревью (round 4) экспериментальной клетки AT0_2b (T0.2b R/A-split).
Предыстория: r1 (C1–C7/M1–M3) → r2 (pre-run PASS_WITH_MINORS) → v2/v2.1 прогон →
r3-ревью (docs/AT0_2b_review.md, пользователь, НЕ менять): **ACCEPT по всем заявленным
фиксам + «минимальный патч»** (6 пунктов, §8 ревью). Задача: независимая верификация,
что r3-патч закрывает все 6 пунктов, и свой независимый аудит. **Только чтение: ни один
файл не менять.**

## Контекст r3 (что должно быть в артефактах)

1. **F1** — reachability-декларация в `claim.prereg.reachability`: RADIAL/ANGULAR_CARRIER
   недостижимы (dh_frac_dc = 0 в 15/15, r(Δh) ≈ 0.003–0.008 ≪ 1), реализован
   CANCELLED_GEOMETRY 15/15 (после F3-фикса — НЕ NO_DH_DC), scope-коррекция (плато T0.1
   — в v_tangent, не в mean-drift Δh).
2. **F2** — `claim.summary` (primary): радиальная диссоциация (loopy-специфичность
   радиального дрейфа; угловой дрейф 0 везде), таблица компенсации, forbidden-список
   (§7 ревью).
3. **F3** — `CANCELLED_GEOMETRY` (med cross < −0.5 ∧ обе med shares > 0.5, БЕЗ требования
   DC) поднят ДО dh-гейта; старая CANCELLED-ветка убрана; величина компенсации
   `1 − share_cross` (= sr + sa точно) per cell + пул-медиана + bootstrap-CI95.
4. **F4** — per-cell `identity_resid = |sr+sa+sc−1|`, fail-loud гейт ≤ 1e-12,
   gate_max.identity; рядом с медианами — mean shares (сумма = 1); shares_note про
   неаддитивность медиан ([L-triple]).
5. **M1** — null_note: radial-медиана sign-flip null 20–35% ниже 1/N — ожидаемо
   (skewed; p по эмпирическому распределению — корректно).
6. **M2** — `p_anti = (#{null ≤ obs}+1)/(B+1)` per cell (radial/angular/dh) — descriptive
   («значимо ниже нуля»). Требовал детерминированного re-run null (выборки в store не
   хранились) — cells обязаны остаться bit-identical.
7. **M3** — bootstrap ratio только при CI_low(знаменателя) > 0 (иначе None).

Артефакты (все — results/AT0/):
- `AT0_2b_RA.json` — claim, **round 3**, file sha 48be487288aa3d3d…
- `store/623ba0494dca5c32.json` — store r3 (4.4M, canonical sha = имя 623ba0494dca5c32…).
- `AT0_2b_manifest.json`, `AT0_2b_run.log` (RC=0, «AT0_2b gates: ALL PASS»).
- Код: `experiments/AT0_2b_ra_split.py` (r3-патч); пре-рег: `docs/AT0_2b_prereg.md`
  (addendum §9 — текст v2 не должен меняться); ответка: `docs/AT0_2b_review_r3_answers.md`
  (вкл. спор про перепутанные лейблы в таблицах r3-ревью и исправленные таблицы).
- Superseded stores (для сверки клеток): `store/15ad06bdae5c14c5.json` (v2/v2.1),
  `store/b7e90c9366d9bbad.json` (v2).

## Обязательные проверки (минимум)

1. **Клетки bit-identical:** все 480 клетки r3-стора vs v2/v2.1 стор (15ad06bdae5c14c5):
   КАЖДОЕ старое поле равно (включая radial/angular-субполя); новые поля — ровно
   {p_fdc_anti (radial/angular), p_fdc_dh_anti, identity_resid, compensation}.
2. **F1:** reachability в claim — числа согласуются с агрегатами (fdc_dh-медианы
   8.2e-6–2.0e-5; p_fdc_dh_med = 1.0 во всех 15; r = N·f_dc).
3. **F2:** summary — пересчитай НЕСАМОСТОЯТЕЛЬНО из агрегатов: (a) loopy L1 38/41,
   fdc/null 8.2×, p_med 0.015; primary 4/37–13/37, 1.5–2.6×, p_med ≥ 0.065; angular
   0/94–96 везде; (b) compensation-таблица (med + CI95) — совпадает с агрегатами;
   (c) headline-числа (fdc_dh-диапазон, vt-диапазон 0.046–0.120, комп-диапазоны по слоям)
   — пересчитай; (d) forbidden-список = §7 ревью.
4. **F3:** (a) порядок веток в `_carrier_verdict` = пре-рег §9.1 = claim.verdict_rule
   (BIT-точно: not_testable → CANCELLED_GEOMETRY → NO_DH_DC → carriers → INCONCLUSIVE;
   пороги sc < −0.5, sr/sa > 0.5); (b) старая CANCELLED-ветка действительно убрана
   (grep «CANCELLED» — только CANCELLED_GEOMETRY); (c) пересчитай med shares для всех
   15 pool×layer из клеток r3-стора — сколько дадут CANCELLED_GEOMETRY (ожидается 15/15,
   но пересчитай сам: primary L23 — sr_med 0.574 > 0.5, на грани); (d) per-cell
   compensation = 1 − share_cross И = share_rad + share_ang (0 нарушений); (e)
   bootstrap-сид компенсации = seed_ci = 9001 + pool_idx·1009 + L (пересчитай CI для
   loopy L1 — bit-eq с claim?).
5. **F4:** (a) identity_resid в каждой клетке: пересчитай для 5 клеток из клеток
   (sr+sa+sc−1); max по store ≤ 1e-12; gate_max.identity в claim; (b) mean shares:
   share_rad_mean + share_ang_mean + share_cross_mean = 1 (rel < 1e-9) во всех 15
   pool×layer; (c) shares_note — текст есть в каждом пул×layer.
6. **M1:** null_note содержит skewed-null-строку.
7. **M2:** (a) p_anti-поля есть в radial/angular/dh; (b) p_fdc_dh_anti = 0.005 (= 1/(B+1))
   в 478/478 present-клеток — пересчитай для 2–3 клеток: загрузи npz через
   AT0_1_accounting.load_source, ra_split из field.py (тот же пин-импорт, что в скрипте),
   sign-flip с seed = 2026 + doc_idx·1009 + s, B=199 — p_fdc, p_anti, fdc bit-eq со
   store (doc_idx — ГЛОБАЛЬНЫЙ по 96, отсортированный список доков); (c) для клеток, где
   radial dc_present, p_anti > floor (логика).
8. **M3:** (a) код `_boot_ci_joint` — ratio None, если CI_low(med_a) ≤ 0; (b) на данных:
   boot_ci_fdc.ratio и boot_ci_contrib.ratio — совпадают с v2/v2.1 (правило не сработало);
   (c) проверка границы: сфабрикуй vals_a, пересекающие 0 → ratio = None (exec-тест).
9. **Цепочка provenance:** manifest.claim_file_sha256 = sha256(claim файла);
   manifest.store_sha256 = canonical store sha (пересчитай сам: canonical JSON sort_keys,
   store_sha256=None); store_file_sha256 = sha256 файла; script_sha256 = sha256
   experiments/AT0_2b_ra_split.py; field_sha256 и data_sha256 — НЕ изменились vs v2/v2.1
   claim (сравни с store/15ad06bdae5c14c5.json → meta).
10. **Пре-рег:** §9 добавлен, текст §1–8 v2 НЕ изменён (сравни с git:
    `git show HEAD:docs/AT0_2b_prereg.md` — если файл не в git, сравни с
    docs/dynamic/AT0_2b_REVIEW_r2.md-контекстом или просто проверь, что §1–8 читаются
    как оригинал v2 без r3-маркеров).
11. **Ответка (docs/AT0_2b_review_r3_answers.md):** спор про лейблы — перепроверь
    НЕСАМОСТОЯТЕЛЬНО по v2/v2.1 store: (a) «all_96 L11 24/43» — это loopy L11? (b)
    «all_96 L23 51/94» — это all_96 L1 (n=94 из-за 2 absent)? (c) «38× на L23» — это
    all_96 L1? (d) F1-таблица: «all_96 L1 1.676e-5» — это all_96 L17? Если ответка
    в чём-то из этого неправа — MAJOR.
12. **Ничего лишнего:** в r3-горе нет новых форвардов (лог: данные загрузились, клеток
    480, n_absent = 2, primary = 37); gates: closure/add/orth/energy/gram — те же
    значения, что в v2/v2.1 (сравни gate_max); decode_probe_status = ok.

## Формат вердикта

`VERDICT: PASS | PASS_WITH_MINORS | MAJOR` + нумерованный список находок (каждая:
severity MAJOR/MINOR/NIT, файл:строка, что не так, как исправить). Числа в находках —
с точностью до 3 значащих. Если всё чисто — PASS и «0 MAJOR, N MINOR/NIT».
