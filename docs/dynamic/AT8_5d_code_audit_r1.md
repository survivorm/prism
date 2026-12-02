# AT8_5d код-аудит r1 (S2, независимый)

Аудитор: независимый код-аудит (не автор кода). Объекты — read-only; единственный
записанный файл — этот. Формат пунктов: где / что / почему / чинить / серьёзность.

## Шапка: sha256[:16] (диск)

| объект | sha256[:16] | git |
|---|---|---|
| docs/dynamic/TZ_AT8_5d.md | ad6ffa6d0c2367ec | untracked (??) — нет git-версии; sha == пину ТЗ ✓ |
| experiments/at8/AT8_5d.py | e23fb7c6fbe683ba | untracked (??) |
| experiments/at8/AT8_5d.sh | a78cc2e977105f32 | untracked (??) |
| docs/dynamic/AT8_5d_S1_report.md | af7cb0b1a9a03614 | untracked (??) |

Связанные фиксы: 5c-стор на диске = 6d207fca42840f12… == пину ТЗ §8 ✓ (ассерт
load_5c_store + независимый пересчёт tensor_sha256 пройдены).

## Раздел А — соответствие ТЗ (попунктно)

### §3 Новые вычисления — OK (1 отклонение в cost-stop, см. §11)
- Где: run_p2_forwards (строки ~268–375), build_p2_seq (~231).
- Что: ровно 128 форвардов (32 дока × {2,4,8,16}; preflight 4 форварда — часть тех же
  128 через `done`-set; финальный `n_fwd != n_total → стоп`). ctrl/loop/shuf/text/textB —
  только из 5c-стора (build_obs читает s5c["conds_ce"]; новых форвардов нет).
  A4.fwd параметры дословно: suffix_start = cut+9n, suffix_len = min(D+1, len(seq)−suffix_start) ✓.
- P2_IDS = [561, 6236, 668, 381, 5467, 303, 279, 13592, 13] дословно (A4 строка 124 +
  module-level ассерт в 5d) ✓.
- Почему: соответствует ТЗ §3.
- Серьёзность: нет.

### §4 Окна — OK
- Где: WINDOWS константа (строка ~75): W0[0,7], W_seam[8,23], W_tail[24,31], W_full[8,31].
- Что: константы, не вычисляются; в коде НЕТ ветки выбора окна по данным (K\*/0.5-правило
  ТЗ §4.1 не реализовано и не нужно — W_seam зафиксирован [8,23], совпадает с K\*=24 из §4.3).
- Почему: anti-double-dip ТЗ §4.2; holdout не используется в выборе окон.
- Серьёзность: нет.

### §5 Наблюдаемые — OK
- Где: build_obs (~408–483).
- Что: формулы 1-в-1 сверены с AT8_5c.build: ic = cut+arange(L)−1;
  s_i = max(mean(CE_ctrl[ic][8:]), 0.05); idx = cut+9n+arange(L)−1;
  dT=(loop−text)/s_i, dS=(loop−shuf)/s_i, nN=(text−textB)/s_i — идентичны 5c;
  добавлены dP2T=(P2−text)/s_i и dloopP2=(loop−P2)/s_i — как в ТЗ.
  Замечание: у 5c есть защитный `ic.max() >= ctrl.size` — в 5d его нет, но он
  доказуемо избыточен (D = T−cut−1 + d_com = min(D)−1 ⇒ ic.max() = T−2 < T−1).
- Серьёзность: нет (косметика F9 — см. раздел Б/В).

### §6 Нуль — OK
- Где: compute_stats «---- нуль» (~535–545), _winsor_doc (~493).
- Что: θ_robust = A5.flip_null_p95(winsor5(N̄_W_seam), B=2000, seed 0); θ_raw — то же без
  winsor, публикуется параллельно (в artifact + h1.theta_raw, в вердикт не участвует ✓).
  Winsor (doc-level 5/95) применяется к N̄ — к нулю, не к сигналу и не к паре ✓.
  flip_null_p95 = p95 |mean| центрированного sign-flip (AT8_5.py:143) — как в ТЗ.
- Серьёзность: нет.

### §7 Вердикты — OK (с учётом B1: в живом прогоне не достигаются)
- Где: compute_stats H1/H2/H3 (~547–620), decide (~627).
- Что: H1 — 4 условия дословно: (a) k_pos≤9 И binomtest p<0.05; (b) |macro|>θ_robust;
  (c) CI95 hi<0 (B=10000, seed 0, per-doc means); (d) median<0. CONFIRMED ≥3/4,
  MARGINAL ==2/4, NULL ≤1/4 ✓. Сторона sign-test проверена численно:
  sign_test считает k = #(v>0) (k_pos), p = двусторонний binomtest(k, 32, 0.5):
  binomtest(9,32)=0.02006 < 0.05, binomtest(10,32)=0.05010 > 0.05 — сторона правильная,
  ошибки k_pos/k_neg 5c-серии нет.
  H2 (n=8): (a) mean(D_s)<0 ∧ p<0.05 (k≤9 — избыточно при p<0.05, не вредно);
  (b) paired sign-flip — ОДИН знак на пару (один и тот же s-вектор на a и b) ✓,
  D<0 ∧ p<0.05; (c) n_cross ≥ 20/32 ✓; n=16 — report-only ✓.
  H3: 8 клеток (ΔloopP2/ΔS × 4 дозы, W_seam), SOLITON_NULL ⇔ все CI95 содержат 0 ✓.
  ФУЛЬ-поправки на 8 клеток нет — реализовано СТРОГО по ТЗ §7.3 (S1 вынес в риски;
  менять не стал — правильно, правило 10).
- Серьёзность: нет (само по себе); B1 блокирует достижение этих веток в живом прогоне.

### §8 Провенанс и артефакты — 2 замечания (B1 блокер, F2/F5/F6 правки)
- Где: store_from_p2 (~378), main (store/статфаза/trackio/лог), make_claim (~741).
- Что (OK): стор пишется ДО статфазы (dump → перечитка из ДИСКА) ✓; p2_connds_ce
  с ключами `name|P2|n` ✓; tensor sha256 по sorted keys + float64-байтам (рецепт 5c) ✓;
  provenance: at8_5c_store_sha256 с АССЕРТОМ при чтении (load_5c_store: sha + пересчёт
  tensor) ✓, at8_5c_tensor_sha256 из 5c-стора ✓, pool_report/docs — копия полей 5c ✓;
  holdout_ref_check "32/32 sha OK" — hardcode, но обоснован: derive_docs падает
  fail-loud на любом несовпадении T/sha16 с HOLDOUT_REF (независимо перепроверено:
  32/32 OK, имена = ключам 5c-стора, d_com = 108); trackio: run expAT8_5d_content_r1,
  config t=0 (started_at ISO, device=cpu, model, log, revision=r1, script_sha, seed) ✓,
  стадии pool_verify/forwards_p2/store/stats/verdict ✓, finish в finally (crash не молча) ✓;
  маркер AT8_5D_DONE в финальной строке ✓; artifact: все таблицы H1/H2/H3 (per-doc),
  θ_robust/θ_raw, per-domain, covariate (Spearman, report-only), калибровка, claim,
  оба store-sha, trackio-run ✓; claim самообъясняющий с фактическими правилами ✓.
- **B1 (блокер): gate_sha переиспользован неверно.** main: `C_sha=A5C.gate_sha(cfg["script_sha"],
  cfg["tz_sha256"])`. A5C.gate_sha (AT8_5c.py:649) внутри сравнивает `sha256_file(AT8_5c.__file__)`
  и `sha256_file(A5C.TZ_PATH)` (docs/TZ_AT8_5c.md) — то есть sha 5c-скрипта с sha 5d-скрипта
  и sha 5c-ТЗ с sha 5d-ТЗ. Оба сравнения ВСЕГДА False ⇒ C_sha.ok=False ⇒ all_hard=False
  ⇒ INSTRUMENT_DEFECT в КАЖДОМ полном прогоне и каждом reanalyze; реальный вердикт
  недостижим. Численно подтверждено: gate_sha(sha5d, sha5d-tz) → ok=False; sha 5c.py ≠ 5d.py.
  Самтест/смоук не проходят гейты — поэтому S1 дефект не увидел; «designed-сценарий»
  S1 через reanalyze был замешан: вердикт INSTRUMENT_DEFECT давал C_sha, не только C2.
  Чинить: локальный gate_sha в 5d (свой __file__ + свой TZ_PATH) или параметризация
  A5C.gate_sha. Серьёзность: **блокер**.
- F2 (правка): поле стора названо `tensor_sha256`, в ТЗ §8 — `p2_tensor_sha256`.
  Читателей по имени нет (reanalyze использует только p2_connds_ce); рецепт верный.
  Чинить: переименовать в одном коммите с B1.
- F5 (правка): лог — append ✓, но run-шапки (machine/subrev/started_at/mode) в полном
  и смоук-прогоне нет (первая строка — pool_verify / calib). ТЗ §8 требует «append +
  run-шапка». Чинить: одна строка в начале main.
- F6 (косметика): trackio status — ok|crash; «interrupted» (Ctrl-C) не выделен
  (идёт как crash). Референс 5c так же. Чинить: опционально, signal handler.

### §9 Калибровка — 1 блокер (B2), остальное OK; selftest 5/5 пройден аудиитором
- Где: run_calibration/_synth_rows (~648–720), selftest (~722).
- Что (OK): сценарии 1 (known_effect → assert CONFIRMED), 2 (pure_null → assert
  NOT CONFIRMED — ТЗ требует именно «assert не CONFIRMED»), 4 (soliton_present →
  SOLITON_PRESENT), 5 (localization_absent → assert только H2 absent) — параметры
  и ассерты строго по ТЗ. «Машина с любым нарушением → INSTRUMENT_DEFECT (claim,
  не crash)» ✓: C_cal — hard-гейт, decide() публикует, не падает.
  **Проверено прогоном: `.venv/bin/python experiments/at8/AT8_5d.py --selftest` →
  5/5, AT8_5D_SELFTEST_OK, rc=0 (запущено самим аудитором).**
- **B2 (блокер по правилу «расхождение = блокер»): сценарий 3 — амплитуда аутлайнера
  −6.0 вместо −3.0 из ТЗ.** SYNTH_OUTLIER=−6.0 + debt-note D6_synthetic_outlier в коде,
  artifact, S1-отчёте. Независимая проверка (exact fragment, compute_stats + _synth_rows,
  seed 42): при −3.0 (параметр ТЗ) θ_raw = 0.113–0.122 < |macro| = 0.140–0.162 на всех
  4 дозах ⇒ b_raw_check=True ⇒ ассерт ТЗ (pass_robust AND NOT pass_raw) НЕ выполним
  с параметрами ТЗ; при −6.0: θ_raw = 0.209–0.217 ⇒ ассерт проходит на 4/4. Корень —
  параметр ТЗ, а не код. По инструкции аудита: сомнение в ТЗ → пункт в ревью, не решение.
  Требует решения супервизора: (a) поправить ТЗ §9.3 (амплитуда/сигма/seed) с фиксацией,
  или (b) формально принять D6 — по правилу 10 это новая субревизия машины + публикация
  обоих вердиктов. Чинить: решение супервизора, затем синхронизация ТЗ/кода/машинной
  карточки. Серьёзность: **блокер** (до решения).

### §10 Preflight — OK
- Где: run_p2_forwards, check() (~300–345).
- Что: исполняется (не мёртвый код): 2 дока (docs[:2]) × n=2/16; гейты на каждом
  форварде: длина T+9n−1, блок == P2_IDS*n и суффикс == ids[cut:] (в build_p2_seq —
  на КАЖДОМ из 128 форвардов), коллизии P2==loop (A4.PHRASE_IDS*n) / P2==text /
  P2==textB (соседи (j+1)/(j+2) — та же конвенция, что nbA/nbB в 5c.build_seqs),
  CE finite, |ΔP2T(W_seam)|<5 (s_i из ctrl 5c-стора, text из 5c-стора, P2 — текущий;
  формула = (p2−tx)/s_i по окну [8,23]) ✓.
- Серьёзность: нет.

### §11 Механика прогона — 2 замечания (F1, F3), остальное OK
- Где: main (режимы), run_p2_forwards (cost-stop), AT8_5d.sh.
- Что (OK): режимы существуют: (нет арг) полный; --smoke = selftest 5/5 + preflight
  2 дока, store → /tmp/at8_5d_smoke_store.json, в results/ ничего ✓; --selftest —
  только калибровка, лог в /tmp, в results/ ничего ✓; --reanalyze — disk-only ✓.
  Ат8_5d.sh — тонкий launcher (exec .venv/bin/python … "$@"), запуск через
  run_one.sh (flock/гейт/Omp) — как ТЗ ✓.
- F1 (правка): --reanalyze по умолчанию пишет артефакт в results/AT8/
  AT8_5d_CE_CONTENT.json (`a.out or ART_OUT`) — перезапишет артефакт полного прогона.
  В 5c-мастер-шаблоне то же поведение (унаследовано), ТЗ говорит только «(disk-only)»,
  но критерий S2 — режимы не пишут в results/. Чинить: для reanalyze требовать --out
  (fail-loud) или отдельный дефолт.
- F3 (правка): cost-stop v2 присутствует и исполняется: медиана последних 10 фд,
  LA15≥8/avail<12G — замер недействителен, стоп при прогнозе > 2×1096 s. Нюансы:
  (i) прогноз = rate × (n_total + len(report)) = 132 «фд» — это ОБЩИЙ прогон с
  ДВОЙНЫМ счётом 4 preflight-форвардов (они уже входят в 128), а не «остатка» из ТЗ;
  порог срабатывания rate>16.6 с/фд вместо 17.1 — консервативное направление
  (стопит раньше); (ii) _box_state берёт split()[1] /proc/loadavg = 5-минутную нагрузку
  при имени la15 — дословно скопировано из референса AT8_4.py:1496 (ТЗ: «как AT8_4
  r1.5»), т.е. соответствует референс-реализации; направление консервативное
  (гейт отключается чаще). Чинить: выровнять формулу с ТЗ-формулировкой («остаток»)
  или зафиксировать как debt-note; split()[2] — опционально.

## Раздел Б — чек-лист AGENTS.md п.1–10

1. **Одинаковая статистика на сторонах** — OK: θ (flip-null на per-doc N̄(W_seam)) и
   сигнал (per-doc means ΔP2T(W_seam)) — одна и та же статистика, одно и то же окно;
   winsor — к нулю. ✓
2. **Ветки/guards** — OK с замечанием: preflight до основного цикла; `if not full: return`
   после preflight (смоук не входит в main-цикл) ✓; cost-stop только в main-цикле ✓;
   P2_IDS guard module-level fail-loud ✓; designed-сценарий «неполный стор» выполнен
   AUDITOM на точном фрагменте (build_obs с 2 доками из 32 → RuntimeError «C2: chat_0:
   неполные условия» → decide → INSTRUMENT_DEFECT) ✓. Замечание: live-тест S1 через
   reanalyze был замешан B1 (C_sha тоже падал) — изоляция C2 не доказана прогоном S1,
   доказана фрагментом выше.
3. **Каскад** — OK: derive_docs возвращает один список (main берёт одно значение) ✓;
   store_from_p2 — все параметры используются (мёртвые docs/p2_block/n_ok удалены) ✓.
4. **json.dump** — OK: _clean (numpy→python, NaN/inf→None) + allow_nan=False +
   dump_json_atomic (tmp + os.replace); CE из A4.fwd — python float (round 6), не ndarray ✓.
5. **Длинные прогоны** — OK: лог append ✓, cost-stop ✓ (F3/F4 — направление консервативно),
   trackio finish(status=crash) в finally ✓ (F6 — «interrupted» не выделен).
6. **Калибровки первыми** — OK с наблюдением: полный прогон считает cal ПОСЛЕ 128
   форвардов (C_cal — hard-гейт, re-верификация); до-прогоновая калибровка гарантирована
   петлёй ТЗ §12.3 (selftest → smoke → полный). Порядок §11 (pool_verify → preflight →
   forwards → store → stats → verdict) в коде соблюдён; cal в нём не указан — расхождения
   с ТЗ нет. Наблюдение: если прогонить полный прогон БЕЗ предварительного selftest,
   дефект машины обнаружится только после ~30 мин форвардов.
7. **Числа артефакта vs код** — OK: стор пишется до статфазы, статфаза читает стор
   с ДИСКА (двойной путь) ✓; провенанс — assert-факты (sha 5c-стора при чтении,
   пересчёт tensor) ✓.
8. **(ревью — аудитор)** — OK: sha всех объектов сверены с диском; TZ sha == пину;
   5c-стор sha == пину; объекты аудита untracked (git-версии нет); в git-дереве
   изменений от этого прогона нет.
9. **Мёртвые мелочи** — 2 косметики: (i) reanalyze: `n_fwd = s5d.get("n_fwd")` —
   мёртвое присваивание (манифест в reanalyze не пишется); (ii) F9 — отсутствует
   защитный ic.max() check из 5c (избыточен, см. §5). Константы дедуплицированы
   (P2_IDS из A4 + ассерт; окна — один dict WINDOWS) ✓.
10. **Версионирование** — OK: machine at8_5d-r1 + machine_subrevision r1 в сторе,
    артефакте, манифесте, trackio-config; claim_rules содержит источники чисел
    (оба store-sha) и фактические правила ✓.

## Раздел В — механика

- py_compile AT8_5d.py: rc=0 ✓ (.sh — bash, python-компиляции не подлежит).
- CJK/mixed-script скан (grep -P, диапазоны CJK/Hangul) по AT8_5d.py + AT8_5d.sh: 0
  совпадений ✓.
- Git-операции в коде: нет (subprocess/os.system отсутствуют) ✓; правок чужих файлов
  этим прогоном нет (git status: объекты аудита untracked, остальное дерево — чужие
  изменения других сессий, до аудита) ✓.
- P2_IDS дословно: [561, 6236, 668, 381, 5467, 303, 279, 13592, 13] — A4 строка 124 +
  module-ассерт в 5d (fail-loud при расхождении) ✓.
- Selftest запущен аудитором: 5/5, rc=0 ✓ (сценарий 3 — по D6-параметру, см. B2).

## Итог

Блокеры:
- **B1**: A5C.gate_sha сравнивает sha 5c-скрипта/5c-ТЗ с 5d-шамами ⇒ C_sha всегда
  False ⇒ каждый полный прогон/reanalyze = INSTRUMENT_DEFECT, реальный вердикт
  недостижим. Чинить: локальный gate_sha (свой __file__/TZ_PATH).
- **B2**: сценарий 3 калибровки — −6.0 вместо −3.0 из ТЗ §9.3 (D6 задокументирован);
  численно доказано, что с параметрами ТЗ ассерт сценария невыполним (корень — ТЗ).
  Требует решения супервизора (правка ТЗ или формальное принятие D6 + новая субревизия
  по правилу 10). Не решено аудитором.

Правки (не блокируют после B1/B2): F1 (reanalyze → results/ по умолчанию), F2
(имя поля p2_tensor_sha256), F3 (cost-stop «остаток» vs «132 фд»), F4 (split()[1]
= 5-мин load, унаследовано из AT8_4), F5 (run-шапка лога), F6 (status interrupted),
F7 (формулировка claim «в W_seam, [LOCALIZATION]» vs шаблон «с [LOCALIZATION] в
W_seam»), F8 (мёртвое n_fwd в reanalyze), F9 (ic.max() check).

VERDICT: REVISE

AT8_5D_AUDIT_DONE
