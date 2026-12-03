# Внешнее ревью R1-A1 — КОД vs ТЗ §2.1 (экстракция) + §3 (отбор): `e16s_sb3a_layers.py`

Ревьюер: часть A1 (скоуп: §2.1 + §3 + честность doc_sha/пин/атомарность; §2.2 — часть A2, §4–7 — часть B).
Только чтение, прогонов не было. Числа — из файлов, перечисленных ниже.

Файлы:
- `docs/TZ_E16S_SB3A.md` (r3; sha256 `6be0c3e0…d58c3b5d`, совпадает с `meta.tz_sha256` артефакта)
- `experiments/e16/e16s_sb3a_layers.py` (sha256 `b0b3a82530bf039e…`, == `meta.script_sha` и `script_sha_start`
  артефакта и последнего лога-прогона 00:20 — ревью текущий код, давший финальный артефакт)
- `experiments/e16/e16s_sb2_extract.py` (носитель r3: `CAP=64`, `quantize_model_`, формула doc_sha)
- `experiments/e16/e16s_sb2_sweep.py` (машина r3: `kfold/doc_slices/gram/lam_abs/solve_ridge/deff/fake_quant`)
- `results/E16s/sb3a_selfcheck_r1.json` (23 chk, все `ok: true`)
- `logs/E16s/e16s_sb3a_layers_r1.log` (5 прогонов: 4 исторических краша + финальный disk-only reanalyze ok;
  актуальный код — после 00:06 04.12)
- Проверки на диске (чтение): `/data/e16s_sb3a/sb3a_layers.pt` (mmap), `sb3a_layers_manifest.json`,
  `results/E16s/sb3a_layers.json`, пин n512.

## VERDICT: PASS

### [MAJOR] 0:

нет.

### [MINOR] 3:

1. **Время замера h24_q (вопрос о трактовке §4 G-h24).** Q-половина preflight G-h24
   (`fwd_hs(mQ, docs[0])` + `if h24_q > TH_H24`, строки ~286–301) выполняется **после полного F-прогона**,
   а не «до прогона» в смысле «до любых форвардов»: TЗ §4 — «порог проверяется на 1 доке до прогона
   (preflight): … > 1e-3 ⇒ STOP **до** полного прогона». Код гарантирует STOP **до полного Q-прогона**
   (и до Q-квантования форвардов), но при провале h24_q уже потрачен полный F-прогон
   (619–728 с по логу). Чтение «до прогона = до полного прогона данной модели» согласуется с тем, что
   Q-модель не существует до квантизации после F; но строго «до всех форвардов» код не делает.
   Влияние на числа: нулевое — `h24_f=0.0`, `h24_q=0.0` во всех трёх preflight (лог).
2. **Устаревший ревизионный ярлык в шапке.** Строка 4 docstring: «Спека: docs/TZ_E16S_SB3A.md
   (**r2**, PASS R1→R2→R3)», тогда как файл ТЗ на диске — r3 (шапка «Ревизия: r3»). Косметика
   (AGENTS п.9 — мелочи вычищать), на поведение не влияет.
3. **Дополнительный `missing`-assert в `select_candidates` вне псевдокода ТЗ §3 (вопрос).**
   Строка 437: `missing = [l for l in range(1, 25) if rescue_disk.get(l) is None]` + assert —
   псевдокод §3 содержит только `assert len(cand) >= 3`. В обычном пути недостижим
   (guard ⇒ G-degenerate ⇒ `stop` ⇒ `complete=False`, строка 640, ⇒ функция не вызывается;
   dict-comprehension `rd` строка 642 тоже не исполняется). Тестируется self-check
   (`candidates_assert_on_sparse`, ok). Кодовый комментарий «последняя линия защиты (ТЗ §3)» —
   намерение задокументировано, но TЗ-псевдокод его не содержит. Вопрос: закрепить в TЗ или убрать?
   На числа не влияет.

### [ОК 14]:

1. **§2.1 store-ключи — ровно 8, формы/типы точны.** Код строки 337–343; проверено на диске:
   ключи `{T_d, doc_sha, dtype, h_F, h_Q, layers, rel_gap_fp32, round_err}`;
   `h_F`/`h_Q` = (25, 30748, 1024) `float16`; `layers` = 0..24 (25); `dtype` = "float16";
   `round_err` (25,) fp64 (max 4.31e-4); `rel_gap_fp32` (25,) fp64; `T_d` 512, `doc_sha` 512.
2. **§2.1 fp32→fp16 только при записи.** `h16 = h.half()` (строка 268), Q — `qv.half()` (строка 318);
   store собирается из `HF16/QH16` (строки 330–331); активации считаются в fp32.
3. **§2.1 `round_err`/`rel_gap_fp32` — из fp32 «на ходу».** F-луп строки 270–271
   (`rnum = max|h−h16|`, `rden = max|h|`), Q-луп строки 316–318 (sse32/sst32, fp64-накопление,
   `HF32[l].pop(0)` — fp32 F того же дока, высвобождается по мере продвижения). В store — только fp64-
   скаляры; профиль — из fp16-стора с P-round-сверкой (артефакт: max |rel_gap_fp16 − rel_gap_fp32| =
   2.61e-7 ≤ 5e-4).
4. **§2.1 `hs[l][0, ROWMIN:]` как есть, без нормировок.** `layer_slice` строка 151:
   `hs[l][0, M.ROWMIN:].float()` — никаких норм/приведений масштаба в экстракции.
5. **§2.1 G-fla: блок до импорта transformers + строка в логе.** Строка 41
   `sys.modules["fla"] = None` — до `import torch` (строка 43); transformers импортируется лениво
   в `load_model` (строка 133); в `e16s_sb2_sweep.py`/`e16s_sb2c_relation.py` импорта transformers нет
   (проверено grep) — блок эффективен. Строка `fla blocked: torch path` (строка 215) — в логе во всех
   5 прогонах; ветка STOP при успешном `import fla` (строки 208–213, return 2).
6. **§6.2 preflight: формула и STOP.** Строка 180 `t_est = t_1doc * 1024 * 1.2`,
   `BUDGET_EXTRACT = 7200.0` (строка 72); лог: t_1doc=1.21–1.62 s ⇒ t_est=1484–1989 s < 7200;
   `ok=False` ⇒ `return 2` + манифест `status=invalid` **до полного прогона** (строки 248–253).
   `assert len(hs) == 25` на каждом форварде (строка 145); `‖norm(hook[23])−hs[24]‖=0.0` и
   `maxdiff(hs0, emb)=0.0` (лог всех preflight).
7. **§4 G-h24 (F) на 1 доке до полного прогона.** preflight строки 176–178: h24_f против
   `r3["h_F"][:62]` (док 0), `TH_H24 = 1e-3` — до `extract_F`; лог `h24_f=0.0`. Полный
   F/Q-пересчёт в analyze (лог: `rel_F=rel_Q=2.07e-04` ≤ 1e-3).
8. **§3 правило отбора — 1:1 с псевдокодом.** Строки 441–450: диапазоны `[(1,24),(1,12),(13,23)]`;
   сортировка `key=(-rescue_disk[l], l)` (убывание, tie → меньший l); `assert len(cand) >= 3`;
   `l* == 24` ⇒ `l* = cand[1]`, `collisions.append(24)` (коллизия внутри диапазона); S всегда 3;
   `rescue_disk_rank = sorted(range(1, 25), ...)` — 24 слоя, ранки 1..24 (строка 451).
9. **§6.1/§3 self-check exec'ит коллизию и tie (не «глазами»).** `sb3a_selfcheck_r1.json` (23 chk,
   все ok): `candidates_decreasing` s=[1,2,13]; `candidates_collision_24` s=[23,12,22]
   collisions=[24]; `candidates_tie_smaller_l` s=[3,5,13]; `candidates_ranges` [[1,24],[1,12],[13,23]];
   `candidates_rank_len` = 24; `candidates_assert_on_sparse` (assert на None-слои сработал).
10. **Честность: doc_sha — формула r3, не пересчёт по-своему.** `doc_sha_list` строка 127
    (`sha256(t.encode()).hexdigest()[:16]`) — дословно формула r3 (`e16s_sb2_extract.py:295`);
    проверено на диске: `doc_sha` стора == формула, применённая к 512 текстам пина n512 (полное
    совпадение, 512/512).
11. **Честность: пин-якорь `T_d[:8]`.** Строка 61 `T_D_ANCHOR = [64,64,42,64,64,64,50,64]` — идентичен
    r3 (`e16s_sb2_extract.py:54`); assert в extract (строки 238–240) + G-pin в analyze
    (T_d[:8], doc_sha[:8], n_pos=30748, n_docs=512 — лог ok=True); `T_d[:8]` стора на диске совпадает.
12. **Честность: store — атомарная запись.** Строки 344–345: `tmp = STORE.with_suffix(".tmp.pt")` +
    `os.replace(tmp, STORE)`; sha256 `e0bc8a39…bfca01f` одинаков в логе, манифесте экстракции и
    `meta.store` артефакта (3 148 611 885 B).
13. **Носитель r3 зовётся, а не переделывается.** `CAP` импортирован из `e16s_sb2_extract` (значение 64,
    проверено); `quantize_model_` — ленивый импорт (строка 284, «код r3, не копируется»); G-bits —
    `M.fake_quant` машины r3 (лог: max|d|=0.0, ok=True); `kfold/doc_slices/solve_ridge/deff/gram` — из
    `e16s_sb2_sweep` (машина r3/c1).
14. **Проверенный код = код финального прогона; кандидаты воспроизводятся из лог-чисел.**
    `sha256(e16s_sb3a_layers.py)` = `b0b3a825…` = `meta.script_sha` = `script_sha_start` = последний
    лог-прогон (00:20, disk-only, rc=0, `E16S_SB3A_DONE`); 4 краша в логе (M.CAP AttributeError,
    tuple-index, `std(ddof=)`, UnboundLocalError `layers_out`) — исторические, в текущем коде отсутствуют.
    `candidates s=[1,2,23], collisions=[]` (артефакт) воспроизводится по лог-значениям rescue_disk:
    [1,24]→l1 (1.12621), [1,12]→l2 (0.76404), [13,23]→l23 (0.71048); rank[:6]=[1,24,2,23,16,22]
    согласуется.

## Итог

§2.1 и §3 реализованы 1:1 по TЗ r3; store-ключи, формулы, preflight-гейты и отбор — на диске
подтверждены. MAJOR нет; 3 MINOR — вопрос о моменте h24_q, устаревший ярлык r2 в шапке,
доп.-assert вне псевдокода §3 (все без влияния на числа).

SB3A_CODE_REVIEW_R1_A1_DONE
