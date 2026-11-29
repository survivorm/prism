# АРТЕФАКТ-РЕВЬЮ STRAYED M3 (гейт CL6, machine strayed_dead_links r1)

Ревьюер: prism-reviewer (внешний). Дата: 2026-11-30. Режим: только чтение + exec
(read-only git/grep/python). Объект: `results/_audit_checks/m3_dead_links.json`
(machine strayed_dead_links **r1**), `experiments/_audit_checks/m3_strayed_dead_links.py`,
`docs/dynamic/STRAYED_M3_RESULT.md` (сводка, M3_DONE). TZ: `docs/dynamic/TZ_STRAYED_M3.md`
(v1.0; TZ-ревью `TZ_STRAYED_M3_REVIEW.md`: PASS 0 MAJOR/3 MINOR/3 NIT).

## VERDICT: PASS (0 MAJOR / 0 MINOR / 2 NIT)

Все 11 пунктов чек-листа ✓; все числа замкнуты независимым exec-пересчётом; закрытие
MINOR-1/2/3 и NIT-2/3 подтверждено в TZ, скрипте, артефакте и сводке. Два NIT — опечатки
в provenance-блоке сводки (не в артефакте).

## Чек-лист (1–11)

1. **Машина/провенанс — ✓.** `machine="strayed_dead_links"`,
   `machine_subrevision="r1"` (артефакт). `script_sha256` = `2bae8591e4e0c94e…677f66db4`
   (артефакт) == `sha256sum` скрипта на диске (exec). `source_sha256` =
   `bedcb14ad6792d47…29799e1d` == `sha256sum docs/strayed_experiments.md` (exec).
   `git_commit` = `a65af05` — существует (`git cat-file -t` → commit) и == текущий HEAD
   (`git rev-parse --short HEAD`). `started_at` 2026-11-29T22:32:25+0300 ≠
   `finished_at` 22:32:26+0300 ✓.
2. **Замыкание чисел — ✓ (независимый пересчёт по диску).** exec: сырых ссылок
   `grep -oE` = **94**, уникальных `sort -u` = **74** (naive==stripped, нормализация
   rstrip сегодня no-op); минус 1 dir (`results/e94/`) = **73** = `total_refs` ✓.
   Пересчёт по файлам: **exists 68 + prefix 4 + missing 1 = 73** ✓; из 68: **.json 63**
   + nonjson 5; из 63: **self_meta 14 + params_only 22 + no_self_meta 27 = 63** ✓ —
   все совпадают с артефактом (`dead_links=[results/jcache]`, `dir_refs=[results/e94/]`,
   `unparseable=[]`, prefix 4).
3. **MINOR-3 закрыт — ✓.** Скрипт L19: `SELF_META = ('meta', 'sources', 'machine',
   'provenance')  # params — НЕ self-meta (TZ §2)` — params отсутствует в наборе (exec
   grep). Артефакт: `params_only` = 22 (свой список). TZ: §0 «params-only — НЕ self-meta
   (MINOR-3)», §2 «params НЕ маркер self-meta (MINOR-3) + отдельный список», §3
   «params_only: list (— MINOR-3)». Сводка: отдельный список «params_only: 22»,
   49 = 27+22.
4. **MINOR-2 (ложная ссылка) — ✓.** exec `grep -n 'results/jcache'
   docs/strayed_experiments.md` → ровно строка **1688**: `` `ls results/jcache` →
   каталога нет `` (цитата-absence в карточке E-24). Сводка помечает: «Ложная ссылка-
   ловушка (MINOR-2)» + «ручная триажа заказчика по строкам md обязательна» + «реального
   артефакт-ссылается-на-несуществующий — 0». Артефакт честно фиксирует `missing`
   (механический инструмент — по TZ §1).
5. **MINOR-1/NIT-2 — ✓.** TZ §0: «Out of scope (MINOR-1): M3-обозначение в
   strayed_experiments_TZ.md §5 (smoke-run) не покрывается этим TZ». Скрипт L55:
   `if p.endswith('/') or os.path.isdir(...)` — isdir-чек (NIT-2, с комментарием).
   `dir_refs = ["results/e94/"]` (exec-подтверждено: единственный dir). NIT-1 (мёртвая
   клауза `…`) — убран из TZ §1, заменена общей декларацией (rstrip в скрипте — безвредная
   двойная страховка).
6. **Spot-check (сид = первые 3 в сортированном порядке, NIT-3) — ✓.**
   (a) `results/_audit_checks/audit_checks.json` — exists; keys: `checks/duration_s/meta`
   → self_meta **True (meta)** ✓ совпадает с артефактом. (b)
   `results/_audit_checks/e45b_blocknull.json` — exists; keys: `acf/audit/block_original/
   degeneracy/experiment/n_perm/null_calibration/per_block/source_artifact` — нет
   meta/sources/machine/provenance (ключ `source_artifact` ≠ `sources` — точное
   совпадение) → **False** ✓. (c) `results/_audit_checks/null_registry.json` — exists;
   keys содержат `machine/machine_subrevision/…` → **True (machine)** ✓. Dead link:
   `ls results/jcache` → «No such file or directory» ✓.
7. **Sweep (первые 5 из каждого списка) — ✓.** no_self_meta (e45b_blocknull,
   paths_resolve, paths_sym_scan, e83/GEN_KERNEL, exp10c_coverage): ни в одном нет
   meta/sources/machine/provenance и нет params. params_only (esg_data, exp01_coherence,
   exp01_coherence_v6.pinned, exp10a_gauge_audit, exp10b_gauge_bridge): params есть,
   остальные 4 отсутствуют — в каждом ✓.
8. **Trackio — ✓.** `.trackio/prism.db` (exec, sqlite read-only): run
   `strayed_dead_links_r1` — finish-metric `status: "ok"`, `rc: 0`; config:
   `revision: "r1"`, `seed: 0`, `device: "cpu"`, `model: "none"`, `script_sha:
   2bae8591e4e0…` (== артефакт == диск), `git_commit: a65af05`; trackio
   `finished_at` 2026-11-29T19:32:26Z == 22:32:26+0300 = `finished_at` артефакта
   → артефакт произведён именно этим прогоном r1 ✓.
9. **Скрипт-качество — ✓.** exec: `wc -l` = **142 ≤ 150**; CJK-гейт: `grep -P` по
   CJK-диапазонам — 0 совпадений (кириллица только в docstring/комментариях — не CJK);
   `grep -nE 'numpy|torch'` — только декларация в docstring L5, импортов нет;
   `dump_json_atomic` из `tools/artifact_io` (L116/118); только чтение внешних файлов,
   пишет один свой отчёт; `return 0` всегда (отчёт, не блокер) ✓.
10. **Канон не тронут — ✓.** `git status --short docs/paper.md docs/ref-exp.md
    docs/strayed_experiments.md docs/strayed_TZ.md` → пусто (exec).
11. **Сводка — ✓.** Последняя строка — `M3_DONE`. Вердикт
    `dead_links_1_49_no_self_meta` согласован с артефактом: 1 dead + (27 no_self_meta +
    22 params_only) = 49 ✓. «Таблица для заказчика» — ровно 3 пункта (карточки / CL6-
    кандидаты 49 / prefix 4) ✓. Spot-checks §7.3 — есть ✓. Git-блок: provenance
    (git_commit) + «Отчёт о диффе (runbook п.10): канон не тронут» ✓. — но 2 NIT ниже.

## Замечания

- **NIT-1 (правка, сводка):** `STRAYED_M3_RESULT.md`, провенанс: «started/finished:
  2026-11-29T22:32:24+0300 / 22:32:26+0300 (0.7s)». `started_at` **22:32:24 не
  совпадает ни с артефактом (22:32:25, duration 0.55), ни с trackio (19:32:23Z =
  22:32:23+0300, duration 0.7)**. Duration 0.7s — время trackio-обёртки (объяснимо:
  wrapper против скрипта), а 22:32:24 — опечатка. Чинить: взять значения из артефакта
  (22:32:25/22:32:26, 0.55s) или пометить строку «время trackio-запуска». Серьёзность:
  NIT (артефакт и trackio сходятся между собой; затронуто только повествование).
- **NIT-2 (косметика, сводка):** «68 (63 .json + 5 nonjson: .pt/.md)» — в 5 nonjson
  на самом деле .pt×2, .md×1, **.gz×2** (`exp45b_leaf_table.json.gz`,
  `exp46_frame_as_memory.json.gz`); перечисление «.pt/.md» неполное. Чинить:
  «.pt×2/.md×1/.gz×2». Серьёзность: косметика.
- **Наблюдение (не в счёт):** TZ §5 «(прецедент M1, TZ §6)» — кросс-ссылка, отмеченная в
  TZ-ревью как «вредно нет»: §6 данного TZ про сводку, прецедент — в результате M1.
  Не влияет на механику; оставить или поправить по вкусу.

## Итог

Машинный отчёт r1 корректен: все числа (94 сырых / 74 unique / 73 file-refs / 68 exists /
4 prefix / 1 missing / 63 json = 14+22+27) воспроизведены независимым exec-прогоном
до едина; провенанс (script_sha, source_sha, git_commit, времена) сходятся с диском и
trackio-run; закрытие MINOR-1/2/3 и NIT-2/3 видно в TZ, скрипте, артефакте и сводке.
Единственная «мёртвая» ссылка — осознанная цитата absence (md:1688), помечена в сводке
с требованием ручной триажа. Неблокирующих дефектов: 2 NIT в сводке.

M3_REVIEW_DONE
