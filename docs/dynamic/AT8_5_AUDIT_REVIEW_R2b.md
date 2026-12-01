# AT8_5_AUDIT — ревью R2b (код)

VERDICT: REVISE

sha: `AT8_5_audit.py = ae6befb8…cba9fef` (совпал с заданным), smoke `7f01ff5b…`.

## Блокеры (если есть)

**Б1. Машины изменены в рабочем дереве — проверка 3 НЕ пройдена.**
`git status --porcelain experiments/at8/AT8_5.py experiments/at8/AT8_5b.py` →
` M experiments/at8/AT8_5.py` + ` M experiments/at8/AT8_5b.py` (НЕ пусто).
`git diff`: `AT8_5.py` SUBREV `r2.2→r2.3`, сигнатура `doc_geometry(store, problems=None)`,
правка `got_sha→got` (NameError в ветке BuildError), `return 1 if verdict=="INSTRUMENT_DEFECT"`,
`if status != "ok"` → `if status == "crash"`; `AT8_5b.py` SUBREV `r3→r4` + снятие двойного
префикса `"S2: "`. Дельта-задача (`PROMPT_AT8_5_AUDIT_DELTA_R2.md` п.5 и раздел STOP) прямо
запрещает трогать машины. В комментариях правок — отсылка к `AT8_5_R2B_EXEC_NOTES.md`
(видимо, другая линия), mtime машин 15:12 против аудита 16:02, поэтому **авторство правок —
`NOT_VERIFIED`**: не сравнен `sha(рабочее дерево)` со `sha` машин в `artifact.inputs`
(исчерпан лимит вызовов). Что бы это ни было, состояние рабочего дерева ≠ ТЗ → требуется
(а) атрибуция + коммит/откат правок, (б) сверка sha машин в артефакте прогона с тем кодом,
который публиковал claim. Без этого прогон 16:04 не считается прогоном по зафиксированной машине.

**М2 (мажор, не блокатор результата). `ΣH` при всех неопределимых флагах → `SINGLE_PHENOMENON`.**
`sum_h = Σ(v is True)` (audit:1681), а при `flags` = все `None` получается `ΣH=0` → `label =
SINGLE_PHENOMENON`. Смоук это фиксирует как ожидаемое: лог 78 `[PASS] … undefined=['H1'..'H6']
ΣH=0 → SINGLE_PHENOMENON`. Содержательная метка при нулевых доказательствах; ТЗ §2E случай
`None` не описывает. В опубликованном прогоне `undefined_flags=[]` → на вердикт не влияет,
но правило надо зафиксировать (`any None → INCONCLUSIVE`) новой ревизией, а не молча.

## Проверки (5 строк: что проверено / строки кода / вывод)

1. **Исполняемость 5 элементов — исполняется, мёртвого кода нет.** `G_order`: `gate_order`
   2317-2340 (живые `assert` 2329-2330) → logline 2721 → `gates` 2789 → `HARD_GATES` 110 →
   `hard_ok` 2867; в артефакте прогона `G_order.ok=true`. `G_repro`: 2246-2295 — реальный
   `subprocess.run([sys.executable, __file__, "--repro-child", …])` (2258-2261), маркер
   `REPRO_CHILD_DONE` обязателен (2266, 2270), вход в ребёнка — `__main__` (последние строки,
   `repro_child_main` 2298-2313 заново делает `collect_at8_3/4` + `block_B`), побитовый
   `deep_diff`; это НЕ второй вызов в процессе. `G_zero`: 2342-2377 (magnitude ∉ summary-меток,
   ∉ `verdict_tree`, клетка `sign_blind` и без `p`/`theta`) → 2781 → гейт; `AGGS_MAGNITUDE =
   ("mean_abs",)` 311, в выводе `mean_abs` только в `magnitude_channels`/блоке C. `trackio`:
   `tr = trackio.init(...)` 152 (присваивание), `tr = init_trackio() if use_trackio else None`
   2707, `status="crash"` 2708, `finally: finish_trackio(tr, status)` 2913-2915, статусы
   `ok`/`gate_fail` проставлены перед каждым `return` (2874, 2905, 2908). `G_units_struct`:
   таблица сниппетов 744-842 → `build_structural_diffs` 849 → публикуется в
   `units.structural_diffs` 975 → `gate_units_struct` 2380-2420 (regex + сверка
   `script_sha256` + `published_ok` против опубликованных строк) → 2772 → гейт; в артефакте
   `ok=true`.
2. **H1–H6 дословно по ТЗ §2E — совпадает.** Константы 76-85: `H3/H4_RHO_MAX=0.20`,
   `H5_BC_MIN=0.555`, `H5_CENTRE_MAX=0.25`, `H6_ALL_NEG_MAX=0.80`, `H6_FEW_NEG_MIN=0.20`,
   `SUM_H_MIXED_MIN=3`, `SUM_H_SINGLE_MAX=1`; `heterogeneity_flags` 1599-1712: H2 требует
   `k_best≥2 и sil>sil_null95`, H5 — `BC>0.555 и frac_center<0.25 и BC_null95<0.555`,
   H6 — обе доли, ветвление `ΣH≥3 MIXED / ΣH≤1 SINGLE / иначе INCONCLUSIVE` (1683-1690),
   `next_step`+бюджет ≤2 ч (1696-1701). Литералов-порогов в глубине нет. Пороги попадают в
   артефакт ДВАЖДЫ: `blocks.heterogeneity.thresholds` (1704-1712) и `rules.thresholds`
   (2844-2845) — проверено в `/tmp/at8_5_audit_run/AT8_5_audit.json`:
   `{h1_alpha:0.05,h3:0.2,h4:0.2,h5_bc:0.555,h5_centre:0.25,h6_all_neg:0.8,h6_few:0.2,3,1}`.
   Но **ключа `constants.heterogeneity_thresholds` нет** (`constants` = b_edges, c_grid,
   n_null_ensembles, …) — по формулировке дельты это расхождение имени; числа опубликованы,
   так что это minor, а не подмена.
3. **Машины: аудит только импортирует/вызывает; правки в рабочем дереве — см. Б1.**
   Аудит не передаёт в `doc_geometry` второй аргумент (ветка `problems` машинами не используется
   из аудита), правок в машины из аудита не видно; **деталь вызова `decide()` (сборка `res` и
   `verdict=None` при неполном `res`) — `NOT_VERIFIED`**: тело `decide_verdict` прочитано быть
   не успело (лимит вызовов); косвенно закрыто смоуком (лог 58
   `decide_verdict: неполный res → verdict=None + причина (не подмена) :: … KeyError: 'gate_fail'`).
4. **Смоук: новые ветки на известном ответе + FAIL-ветки реально исполняются.**
   Известный ответ: лог 73 `ΣH=4 → MIXED (H1..H4)`, 74 `ΣH=0 → SINGLE_PHENOMENON`,
   75 `ΣH=2 → INCONCLUSIVE + next_step + budget`, 78 `undefined → None (не молчаливый False)`,
   69 `sil=1.0000 > sil_null95=0.8896 ⇒ k_best=2, H2=True`, 70 на чистом нуле
   `sil_max=0.4264 ≤ sil_null95=0.8917, k_best=1` (нет ложного MIXED из шума), 66 `ΣH` = число
   истинных флагов. Конкретная конструкция «3 затухающих + 3 плоских» — `NOT_VERIFIED`
   (читались greps, не тело кейса). FAIL-ветки: 134 `подменённый claim → rc=1,
   DONE НЕ напечатан, G_sha=[False,False], G_claim_script={AT8_5:False,AT8_5b:False}`,
   135 `отсутствие claim не роняет прогон`, 136 `G_nan: артефакт НЕ записан, rc=1,
   файл_создан=False`; гейт-FAIL-ветки 84/93/94/95/96/98/105; итог `checks_failed=0 []`,
   `AT8_5_AUDIT_SMOKE_DONE`, `RC=0`. Код: smoke 502-566 (правило на синтетике), 793-883
   (`main()` PASS на реальных сторах), 936-971 (FAIL-ветки `main()`).
5. **Мёртвый код — см. следующий раздел; грубого «grep>0 вместо вызова» не найдено.**

## Мёртвый код

- **audit:2353** (`gate_zero`): в сообщение `offenders` попадают `tag/zname/n` — переменные
  из уже отработавшего выше цикла (`for tag, zrec … for zname … for n …`), т.е. адресат
  «magnitude-свёртка вошла в метку» при FAIL будет указан неверно. Данные не портит (счётчик
  верный), но диагностика врёт → убрать интерполяцию или считать вложенным циклом.
- **audit:2328-2331** (`gate_order`): `geo_sorted` строится ИЗ уже отсортированного `docs`,
  поэтому `cond_geo`/`assert list(geo_sorted)==sorted(geo_sorted)` — тавтология после
  `docs == sorted(docs)`; содержательная часть — `docs == sorted(docs)` + assert в `_order_info`
  (681, 692: строки матриц = `sorted(geo)`). Требование ТЗ формально закрыто, дубль — кандидат
  на удаление.
- **audit:2285-2286**: `except OSError: pass` (чтение temp-каталога `G_repro`) — единственный
  except-pass в прогоне; допустимо для cleanup, но требует комментария/логирования.
- **artifact top-level `peak_rss_mb = null`** при `memory.peak_rss_mb = 291.82`
  (и `peak_rss_total_mb = 300.05`, `peak_rss_children_mb = 300.05`), значение также в манифесте
  и в логе: поле-пустышка в корне артефакта (заполняется как placeholder и не обновляется после
  `mem = peak_rss_mb()` на 2787). Требование ТЗ §6 численно выполнено, поле — мёртвое.
- Полный скан неиспользуемых параметров/дублирующихся констант — `NOT_VERIFIED`
  (pyflakes-вывод в пределах лимита вызовов не получен).

Прогон 16:04 (`/tmp/at8_5_audit_run/AT8_5_audit.json`): `status=ok`,
`gates` = все 8 `true` + `all_hard_pass=true`, `log_md5=512223162a65b784cfe25ba343945bfc` —
совместимо с исполняемостью пунктов 1-2, но НЕ является доказательством чистоты машин (Б1).

AT8_5_AUDIT_REVIEW_R2B_DONE
