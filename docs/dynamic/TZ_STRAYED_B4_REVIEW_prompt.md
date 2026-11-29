# TZ-РЕВЬЮ STRAYED B4 — E-17: FD-гейт (central eps 1e-2 + WARN)

Роль: внешний ревьюер ТЗ (prism-reviewer).

Проверяемый файл: `docs/dynamic/TZ_STRAYED_B4.md` (v1.0).
Runbook: `docs/dynamic/STRAYED_RUNBOOK.md` — задача B4 (№22): «центральная
разность (eps 1e-2), `WARN` вместо `os._exit`, прогон на живом графе;
записать результат в артефакт (карточки в `ref-exp` нет — заводит заказчик)».

Читай весь промпт и TZ. Все числа — из файлов на диске; exec-проверки
read-only (без мутаций репо/стора).

## Фокус ревью
1. **Соответствие ранбуку/карточке**: TZ покрывает шаги B4 без пропусков;
   «что НЕ в scope» не противоречит ранбуку. Карточка:
   `docs/strayed_experiments.md` (заголовок «E-17 — Q5 (+Q1)», строка 1598).
2. **Цифры прошлого прогона** (TZ §0): fd_fwd=-7.640815e-02,
   fd_central=-8.018722e-02, analytic=-9.138116e-02, rel_fwd=1.639e-01,
   rel_central=1.225e-01, RUN_RC=3, 324.9 s — сверить grep'ом с карточкой.
3. **Фикс ядра** (TZ §1.1): блок fd_check в
   `experiments/e11_20/exp17_lora_distill.py` — найти (grep `if fd_check > 0:`
   → строка 373; `os._exit(3)` внутри блока — строка 406); проверить, что TZ
   не меняет то, что не нужно (analytic-ветка остаётся), и что «остальные
   os._exit(3) в файле» (строки 322, 337, 366, 604) — действительно другие
   гейты (OOM/probe), не FD.
4. **WARN-семантика** (TZ §1.2, §1.3): `gate_passed=False` ⇒ rc=0 (не FATAL)
   — нет противоречий внутри TZ; trackio `status` при WARN — «ok» (прогон
   завершён), не «crash».
5. **Сигнатуры** (TZ §5 STOP): `prism/jacobian.py`:
   `_extract_hidden_state(model, input_ids, attention_mask, layer_idx)`,
   `compute_hidden_jacobian(model, layer_idx, input_ids, attention_mask,
   create_graph=False, verbose=False, h=None)`, `h_norm_at_perturbed_h(model,
   layer_idx, input_ids, attention_mask, h)` — сверить с использованием в
   `experiments/e11_20/exp17_fd_local.py` (должны совпадать — иначе STOP-условие
   TZ сработало бы).
6. **Провенанс** (TZ §2): machine/subrevision, sha ядра до/после, git_commit,
   trackio-run name — полный ли набор? Нет ли противоречия с AGENTS p.10
   (машина версионируется; числа провенанса — факт из источника).
7. **Приёмка** (TZ §4): воспроизводима ли (каждый пункт проверяется
   grep/exec/файлом)? Канон не трогается — TZ это фиксирует?
8. **Оптимистичные/пессимистичные риски**: eps 1e-2 на живом графе 0.8B —
   есть ли в TZ защита от того, что rel_central при eps 1e-2 всё равно ≥ 1e-2
   (decoder-tail gain)? (Ожидание: WARN-семантика как раз и есть защита —
   прогон не умирает, число фиксируется.)
9. **Скрипт b4_exp17_fd_gate_v2.py** (TZ §1.2): спецификация достаточна для
   исполнителя (код-путь = exp17_fd_local.py, l_S=3, seq 64, seed 42, 0.8B
   CPU fp32 eager)? Self-test (1D-элемент) сформулирован проверяемо?
10. **Формат артефакта** (TZ §3): покрывает ли ранбук («записать результат в
    артефакт (+ лог)»)?

## Формат ответа
Файл `docs/dynamic/TZ_STRAYED_B4_REVIEW.md`:
- заголовок «TZ-РЕВЬЮ STRAYED B4 (v1.0)»;
- `VERDICT: PASS | REVISE | FAIL`;
- чек-лист по 10 пунктам (✓/✗ + exec-числа);
- «Замечания» (MAJOR/MINOR/NIT, каждый с конкретикой и строкой);
- финальный маркер `TZ_B4_REVIEW_DONE` в КОНЦЕ файла.

ПРАВИЛА:
1. Только чтение + exec-проверки (grep/sed/python read-only). НИКАКИХ мутаций.
2. Числа — только из файлов на диске.
3. Если TZ исполним как есть (без правок, влияющих на результат) — PASS.
4. Сомнение → в замечания, не в вердикт.

В конце вывода (после файла) — маркер `TZ_B4_REVIEW_DONE`.
