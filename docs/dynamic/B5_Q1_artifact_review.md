# АРТЕФАКТ-РЕВЬЮ STRAYED B5 (E-18) + Q1 (E-33r)

Ревьюер: внешний (prism-reviewer), disk-only, только чтение + exec-проверки.
Дата: 2026-11-29, HEAD = c69fbcc.
Проверены актуальные файлы на диске (sha256 пересчитаны ревьюером):

| файл | sha256 (пересчитан) |
| --- | --- |
| experiments/_audit_checks/b5_exp18_incomplete.py | 8afd37d7271d746a32d77d7d58a7447480730b4f26b18144a329671c87164f74 |
| results/exp18_incomplete_manifest.json | 32df2f9740b6ba8718ab29b53e918bc751727758cd44e8269cffa0f7920a004b |
| docs/dynamic/STRAYED_B5_RESULT.md | 6bf5d48e026d22c77678901f448354549fe16b9190684ed25440259e3c9f056c |
| experiments/_audit_checks/q1_e33r_verdict_remark.py | 4eebbcd23cf80f9865da47bb22bdb4851116e272ae93da15baae958e648b3e75 |
| results/exp33r_fixp_L23_r2.json | c843196cc33b43d01d54dca7e585013b586dc852614e657cf612f0220810c519 |
| results/exp33r_fixp_L23_r2_note.md | 4f7b249693d9bd409b8a75ffb181cd180f04f7b014b4dc53124b613c72b724de |
| docs/dynamic/STRAYED_Q1_RESULT.md | 737bca5b632958cc256da2e9e363dbcd6d3cc04d19af0cec4f1c6d7dbb0940fa |
| источники: exp18_logit_kd / exp17_lora_distill / exp16_readout_pull | 4d5ca5fd… / fdfaa851… / b240ec27… (ниже, в провенансе) |
| results/exp33r_fixp_L23.json | 3d41c2b2b94fabe0b702b17f85e06bddf5d76e5891052fd61c6655a896aaefbb == `git cat-file -p HEAD:...` (blob 8dd79c37) |

# VERDICT: PASS (MAJOR 0, MINOR 1, NIT 3)

## B5 (E-18 — объявить незавершённым) — чек-лист

B5.1 ✓ Манифест `status="incomplete"`, все 3 факта в `reason` — каждый сверен exec с источниками:
- `comparison_with_exp17`: exec — `e18.get('comparison_with_exp17') is None` → True в
  `results/exp18_logit_kd.json` (ключ на месте, значение null). Факт верен.
- `missing_before_values`: exec — все 8 строк `per_layer` (28_21, 24_18, 20_15, 16_12,
  12_9, 8_6, 4_3, 0_0) имеют ровно ключи {pair, bridge_mean, KL_ed_orig} — «after»-значения,
  ключей «before» нет ни в одной строке (0 строк с лишними ключами). Факт верен.
- `degenerate_formula`: см. B5.2 (воспроизведено численно).

B5.2 ✓ `degenerate_check` воспроизведён ревьюером на фактических данных exp17/exp18:
- exp17: orders = [late_to_early, early_to_late], в каждом ровно одна пара `4_3` (pairs=['4_3']),
  она входит в exp18 → len(shared) = 1.
- late_to_early: bridge = sum(bridge_mean) − bridge[4_3] = 0.08273066766560078 − 0.08273066766560078 = 0.0;
  kl = kl[last] − kl[first] = 2.907152509123989e-05 − 2.907152509123989e-05 = 0.0; ratio = None (inf vs inf).
- early_to_late: bridge = 0.07356745656579733 − 0.07356745656579733 = 0.0;
  kl = 2.367871036312863e-05 − 2.367871036312863e-05 = 0.0; ratio = None.
- Манифест `degenerate_check` = {n_common:1, bridge_formula_value:0.0, kl_formula_value:0.0, ratio:null}
  для обоих orders — совпадает с вычислением ревьюера.
- Побочная проверка: в манифесте `before_values_available.exp17_per_order` взяты `per_layer[0]` —
  exec подтверждает, что `per_layer[0]` в обоих orders = пара 4_3 (значения 0.08273…/2.907e-05 и
  0.07357…/2.368e-05 совпадают с манифестом) — метка не вводит в заблуждение.

B5.3 ✓ Провенанс: sha256 в манифесте = фактические (sha256sum):
- exp18: 4d5ca5fd67e754f6af55175d594bdeac93028a84c6d169d824872c1c6200ffda ✓
- exp17: fdfaa8518eb9b501d8a4c206591e98a5735545b8187730e8d82d3c12beadb45b ✓
- exp16: b240ec2764f86c49ca47e55ad2ea8ea1a2bb1ddc23ef4874578ca4a041fff784 ✓
- script_sha256: 8afd37d7…4f74 = файл на диске ✓; git_commit c69fbcc = HEAD ✓.
- Факт «baseline exp16 step 0, bridge=0.5999650210142136» проверен exec: в
  `results/exp16_readout_pull.json` значение встречается ровно 2 раза — `curve[0]`
  ({step: 0, dose: 0.0, bridge: 0.5999650210142136, KL: 0.0}) и `baseline.bridge` — описание верное.

B5.4 ✓ Точные строки для заказчика (grep с номерами строк):
- docs/paper.md:84 — строка «P0, P1 и P2 — реализованные уровни; … (Exp 17–19) показывает,
  что bridge-лосс работает как causal-механизм …, при этом logit-KD-контроль подтверждает
  направленность движения, а детектор разрушения различает направления.» ✓ цитата точна.
- docs/paper.md:81 — строка таблицы P2: «⚠️ Частично: causal-механизм валидирован (E-16a,
  Exp 17–19) …» ✓; docs/paper.md:88 — «P2 реализован (Exp 17–19, §4.6): …» ✓.
- docs/strayed_experiments.md:1630 — ровно строка 1630 = заголовок карточки
  «### E-18 — Q1/Q5: сравнение, ради которого эксперимент сделан, в артефакте `null`…» ✓.
- docs/ref-exp.md — `grep -c -i "e-18|exp18"` = 0 ссылок ✓ («править нечего» — верно).

B5.5 ✓ Карточка/paper НЕ изменены скриптом: `git status --short` для
docs/strayed_experiments.md, docs/paper.md, docs/ref-exp.md, results/exp33r_fixp_L23.json,
results/exp18_logit_kd.json, results/exp17_lora_distill.json, results/exp16_readout_pull.json —
пусто (чисто от HEAD). Скрипт пишет только OUT (манифест) и SUMMARY (своя сводка) — мутации
канона в коде отсутствуют (проверено по тексту скрипта).

B5.6 ✓ Скрипт:
- assert-ы соответствуют фактам: каждый assert воспроизведён ревьюером (B5.1/B5.2) — None,
  keyset, shared==['4_3'], baseline найден — все проходят на фактических данных.
- `dump_json_atomic` — импортирован из tools/artifact_io.py (def на строке 15) ✓.
- Маркер: `print('B5_DONE', flush=True)` в конце main + строка «B5_DONE» в конце сводки
  (последняя строка docs/dynamic/STRAYED_B5_RESULT.md) ✓.
- store не перепущен: `store.repassthrough: false`, скрипт только json.load источников ✓.
- Сводка на диске = шаблон скрипта (шапки, факты, строки, провенанс, B5_DONE) — ручных
  правок не обнаружено; время в сводке (06:18:25) = meta манифеста.

## Q1 (E-33r — verdict-ремарка) — чек-лист

Q1.1 ✓ `results/exp33r_fixp_L23.json` НЕ ИЗМЕНЁН:
- sha256 на диске = 3d41c2b2b94fabe0b702b17f85e06bddf5d76e5891052fd61c6655a896aaefbb;
- `git cat-file -p HEAD:results/exp33r_fixp_L23.json | sha256sum` = 3d41c2b2… (git blob
  8dd79c37) — идентичны. `git status` по файлу пуст. Стор не перепущен.

Q1.2 ✓ `results/exp33r_fixp_L23_r2.json` = тот же контент, кроме verdict → новая пятёрка:
- exec deep-compare (python, json.load обоих файлов):
  - общие ключи (layers, meta, depth, negative_control, verdict_gains) — ПОБИТОВО идентичны
    (diff-список пуст);
  - удалён ровно ключ `verdict`;
  - добавлены ровно: verdict_original, verdict_current, verdict_remark, verdict_provenance,
    machine, machine_subrevision, store, meta_q1 — состав совпадает с требованием ТЗ
    (verdict_original + verdict_current + remark + provenance + machine/subrev + store + meta_q1).
- machine = "e33r_verdict_remark", machine_subrevision = "r1", store.repassthrough = false,
  store.source.sha256 = 3d41c2b2… (совпадает с диском и git-версией) ✓.

Q1.3 ✓ `verdict_original` — ДОСЛОВНО: exec `r2['verdict_original'] == src['verdict']` → True
(полная строка «L23: Δ_gain(1) = -1.2696 (сильный) → лист L23 живёт в gauge-компоненте; …
механизм (изменчивость p_t / фильтр P) — E-33r.2 (docs/Exp33r2.md)» — без изменений).

Q1.4 ✓ Числа verdict_current / verdict_provenance = фактическим полям источника (exec, точное
равенство float):
- Δ_gain(1)  = -1.269552230834961 (src layers.23.delta['1'].gain.med) ✓
- Δ_raw(1)   =  0.28923287987709045 (delta['1'].raw.med) ✓
- Δ_gf(1)    =  1.5665150880813599 (delta['1'].gf.med) ≈ π/2 (1.5708, |π/2 − 1.5665| = 0.0043) ✓
- Δ_fixP     =  0.15203875303268433 (diag.E_fixed_p['16']['1'].med) ✓
- p0_method = 'fix', N = 32 (src meta) ✓; все assert-ы скрипта (допуски 5e-3/5e-4) проходят
  на этих значениях.
- Порядок: 0.152 < 0.289 (Δ_fixP < Δ_raw) и 1.567 ≈ π/2 — арифметика вердикта верна.

Q1.5 ✓ `verdict_current` согласован с постскриптом E-33r.2 (docs/ref-exp.md, блок E-33r,
строки 950–952):
- постскрипт: «вывод v4.0 "лист живёт в gauge-компоненте" **отклонён** … Корректная
  формулировка: **структура J на L23 = (gauge-моды) × (per-position $p_t$)**» —
  verdict_current дословно воспроизводит эту структуру («Структура J на L23 = (gauge-моды) ×
  (per-position p_t)»), НЕ «лист в gauge» ✓;
- механизмы совпадают: «per-position вариация $p_t$ разрушает raw-лист (Δ_fixP = 0.152 <
  Δ_raw = 0.289), а не P-фильтрация (Δ_gf = 1.567 ≈ π/2)» — те же числа, тот же знак неравенства ✓;
- отметка «Δ_gain < −0.05 on 1/1 layers — вырождена (n = 1, только L23)» — корректна: в
  артефакте ровно один слой (meta.layers = [23], verdict_gains = {23: …}) ✓.
- `kill_frac 0.977–0.990` в verdict_remark — сверено с таблицей E-33r в ref-exp.md (колонка
  kill_frac: L6 0.985, L12 0.984, L18 0.989, L22 0.990, L23 0.977 → диапазон 0.977–0.990) ✓.
- «p0-зависимость (0.256/0.202)» — те же числа, что в постскрипте (pair_mean 0.256 /
  median-refit 0.202), и постскрипт прямо говорит «число не публикуется» — remark делает то же ✓.

Q1.6 ✓/MINOR note.md:
- содержит строки для заказчика (карточка E-33r, блок E-33r/postscript в ref-exp.md, paper) ✓;
- содержит факт «docs/Exp33r2.md отсутствует в репозитории» ✓ — проверено:
  `ls docs/Exp33r2.md` → «No such file or directory»; совпадает с postscript
  («docs/Exp33r2.md в репозитории **нет** — обещан скриптом, не закоммичен, аудит v6 F3»).
- MINOR: строка «docs/paper.md §18» — в актуальном paper.md (v6.0, 2026-11-24) разделов
  больше §0–§7 (exec: re.findall §N по файлу → [0..7]; «§18» — 0 вхождений). Утверждения v4.0
  в текущем paper не формулируются («gauge-компоненте» в paper нет; ближайшие — §5.1 п.3
  «Лист живёт на выходе» и п.4 «Gauge-анатомия … сохраняет фиксированный», которые уже
  пересогласованы с E-33r.2). Ссылка в note укажет заказчика на несуществующий раздел.
  (Дублируется устаревшей ссылкой в самой карточке E-33r: strayed_experiments.md:1740 —
  преэкзистентная, не вина воркера.)

Q1.7 ✓ Скрипт:
- assert-ы: 4 числовых (Δ_raw≈0.289, Δ_gf≈1.567, Δ_gain≈−1.2696, Δ_fixP≈0.152) + p0_method=='fix'
  + 'gauge-компоненте' in verdict — все воспроизведены на фактических данных (Q1.3/Q1.4) ✓;
- `dump_json_atomic` (tools/artifact_io.py:15) ✓; `res = dict(r)` — поверхностная копия, но
  вложенные объекты дальше не мутируются, только добавляются ключи — для записи в новый файл
  безопасно, источник на диске не тронут (Q1.1) ✓;
- маркер: `print('Q1_DONE', flush=True)` + строка «Q1_DONE» в конце note и в конце сводки ✓;
- сводка/ноты на диске = шаблоны скрипта (без ручных правок), время 06:24:49 = meta_q1 ✓;
- CJK-гейт по всем 7 файлам ревью: чист (grep -P [\x{3000}-\x{9fff}\x{3040}-\x{30ff}] → RC=1).

## Замечания

MAJOR: нет (0).

MINOR (правка):
1. где: results/exp33r_fixp_L23_r2_note.md, строка «Строки для заказчика» —
   «docs/paper.md §18: утверждения из v4.0 вердикта … снять/перевизировать».
   что: раздела §18 в актуальном docs/paper.md (v6.0, 2026-11-24) нет — exec: все §N
   в файле = [0,1,2,3,4,5,6,7], «§18» 0 вхождений; формулировок v4.0
   («лист живёт в gauge-компоненте», «структура J локализована в gauge-компоненте»)
   в текущем paper также нет — ближайшие места: §5.1 п.3 «Лист живёт на выходе» и п.4
   «Gauge-анатомия … сохраняет фиксированный» (уже пересогласованы с E-33r.2).
   почему: заказчик, выполняя строку, не найдёт раздела; по факту правки в paper, возможно,
   не требуется вовсе (v6.0 уже отражает перевизированное состояние).
   чинить: в ревизии note (r2) — либо убрать строку о §18, либо заменить на актуальные
   локации (§5.1 п.3/4); заодно пометить устаревшую ссылку в карточке
   (docs/strayed_experiments.md:1740 — преэкзистентная, правит заказчик).
   серьёзность: MINOR (правка) — строка для заказчика неточна, но ядро Q1
   (стор/вердикт/числа) выполнено полностью.

NIT (косметика):
1. где: experiments/_audit_checks/b5_exp18_incomplete.py, строка
   `assert set(x['pair'] for x in e18['per_layer']) == set(pairs18)` (pairs18 =
   [x['pair'] for x в том же списке]).
   что: тавтологический assert — всегда истинен, ничего не проверяет.
   почему: мёртвая проверка (AGENTS п.9 — вычищать в том же коммите).
   чинить: удалить строку.
   серьёзность: NIT (косметика).
2. где: docstring b5_exp18_incomplete.py («задача B5 (№25)») и
   q1_e33r_verdict_remark.py («задача Q1 (№22)»).
   что: номера задач расходятся с runbook: таблица STRAYED_RUNBOOK.md строка 76 =
   «24 | B5 | …», строка 81 = «29 | Q1 | …» (и промт ревью: B5 №24, Q1 №29).
   почему: фактическая неточность в провенансе собственных скриптов.
   чинить: поправить docstring (№24/№29).
   серьёзность: NIT (косметика).
3. где: results/exp18_incomplete_manifest.json, results/exp33r_fixp_L23_r2.json.
   что: оба новых артефакта под .gitignore:47 (`results/*.json`) — не попадают в VCS;
   провенанс = только sha256 в сводках docs/dynamic/STRAYED_{B5,Q1}_RESULT.md (они
   untracked, но не игнорируются — `!docs/**`).
   почему: инфо-пункт, не дефект: runbook не требует коммита, конвенция программы —
   store на диске (AGENTS п.10). Родителю знать при коммите/архивации.
   чинить: не требуется (опционально: git add -f при архивации итерации).
   серьёзность: NIT (инфо).

## Итог

- B5 (E-18): манифест status=incomplete с тремя assert-проверенными фактами, вырождение
  формулы воспроизведено численно (0.0/0.0, inf vs inf) на фактических данных exp17/exp18,
  провенанс совпадает, строки для заказчика точны (paper:81/84/88, strayed:1630,
  ref-exp — 0 ссылок), канон не тронут, маркер B5_DONE.
- Q1 (E-33r): store не перепущен (sha == git-версия), r2 = тот же контент с
  verdict_original (verbatim) + verdict_current + remark + provenance + machine/store/meta,
  все 4 числа — точные float-значения полей источника, вердикт согласован с постскриптом
  E-33r.2 (структура = (gauge-моды) × (per-position p_t)), note содержит строки для
  заказчика и факт об отсутствии docs/Exp33r2.md, маркер Q1_DONE.
- VERDICT: PASS — MAJOR 0, MINOR 1 (строчка «paper §18» в note), NIT 3.

B5_Q1_REVIEW_DONE
