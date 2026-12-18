# PROMPT T4_1_REVIEW_R2 — ревью АРТЕФАКТА T4.1-1 (disk-only)

## ШАГ 0 (страховка от пустой доставки)
Первым действием выполни:
```
cat /home/survivor/work/prism/docs/dynamic/PROMPT_T4_1_REVIEW_R2.md
```
Если файл пустой или отсутствует — СТОП, ничего не пиши, выведи STOP_EMPTY_PROMPT.

## Объект ревью
Артефакт `results/e64/T4_1_CROSS.json` (клетка T4.1-1 «Кросс-член C_dot/C_cos на u»,
машина t4_1-cross-r1 subrevision 1.3, прогон r2, RC=0). ТЗ: `docs/TZ_add_4-8.md`
v1.6 (блок «T4.1-1 — определения, зафиксированные в v1.6» + ревизии v1.6-1.1/1.2/1.3
+ **erratum v1.6-1.4**). Скрипт: `experiments/t4/t4_1_cross.py` (закоммичен в 4ab94259).

## Проверки (выполнить, не додумывать)

### Ч1. Целостность meta
- `meta.machine = t4_1-cross-r1`, `meta.machine_subrevision = "1.3"`, `meta.status = "ok"`,
  `meta.done_marker = "T4_1_CROSS_DONE"`.
- `meta.script_sha` = sha256 файла из git: `git show 4ab94259:experiments/t4/t4_1_cross.py | sha256sum`
  (G7: отпечаток кода восстанавливаем). `meta.git_commit = 4ab94259…`.
- 4 пина в `meta.pins` = константы в закоммиченном скрипте = sha256 фактических файлов на диске
  (пересчитай сам: NPZ `/data/prism_kernels/exp62/gen_layers_qwen.npz`,
  `results/e63/t25_ekurve.json`, `experiments/e61_70/exp64_A5_thread.py`, `results/e64/A5_thread.json`).
- `meta.pool = {all: 64, ok: 36, loopy_count: 28}`.

### Ч2. Независимый пересчёт (свой код, БЕЗ импорта экспериментного модуля)
Возьми 2 дока из артефакта (например `math_5` и `wiki_7` — НЕ wiki_0/math_0/code_0, их уже
проверял автор), из `gen_layers_qwen.npz[f"{doc}_L23_u"]` (float64, row-renorm
`/max(‖·‖,1e-12)`), посчитай СВОЕЙ реализацией:
- `s = smooth_ma(u, W)` по A5-функции: `c = cumsum(pad(u, ((W//2,W//2),(0,0)), mode="edge"))`,
  `s = (c[W:] − c[−W:])/W` (внимание: эффективные тапы −(W//2−1)..+(W//2) — см. erratum TZ v1.6-1.4);
- `C_dot(k,W) = Σ_{t=0}^{T−k−1} [⟨s_t,r_{t+k}⟩ + ⟨s_{t+k},r_t⟩] / (T−k)`, `r = u − s`;
- сверь с `per_doc[doc][W{W}].C_dot[k−1]` для k∈{1,3,10,16,24}, W∈{4,16} — расхождение
  обязан быть FP-шумом (<1e-12), иначе MAJOR.
- Проверь 1 точку C_cos тем же способом.

### Ч3. Внутренняя согласованность артефакта
- `summary.ok36[W].C_dot_median[k−1]` = медиана по `per_doc[n][W].C_dot[k−1]` over ok-pool
  (ok = non-loopy по loopy-функции A5: max(t25 curves_k1_96.real[doc][1:]) > 0.95 ИЛИ doc ∈ {wiki_0, wiki_4};
  t25 = results/e63/t25_ekurve.json). Проверь 3 точки (W=4/W=16, разные k).
- `g8_prime.worst_relative_resid < 1e-12` и статус pass; `g8_rel` в per_doc все < 1e-12.

### Ч4. Дисциплина measurement-only + erratum
- Артефакт НЕ интерпретирует исходы (i)-(iv) ТЗ (нет словесных выводов «каналы/сопряжение» в JSON).
- Нигде в артефакте нет противоречия erratum TZ v1.6-1.4 (эффективные тапы −7..+8 для W=16).
- Mixed-script в артефакте: `grep -nP "[а-я][a-zA-Z]{2,}|[\x{4e00}-\x{9fff}]" results/e64/T4_1_CROSS.json`.

## Формат вывода (КРИТИЧЕСКИ ВАЖНО)
Файл `docs/dynamic/T4_1_REVIEW_R2.md`:
1. **Первый вызов записи** — создай файл: заголовок, sha256 артефакта (полный) + строка
   `VERDICT: PROVISIONAL`.
2. Каждое замечание — отдельный append. Формат: `F<N> [MAJOR|MINOR|NIT] <объект>:<поле/строка>
   — <что ожидалось / что в артефакте> → <фикс>`.
3. Итог: секция «Выводы по Ч1–Ч4» (короткая проза с числами), затем поправь строку VERDICT
   на финальную `VERDICT: PASS|REVISE|FAIL`.
4. **Последняя строка файла** = маркер `T4_1_REVIEW_R2_DONE`.
5. Файл ≤ 150 строк. В stdout — только 3–5 строк итога + маркер. Широкие таблицы ЗАПРЕЩЕНЫ.

## Разрешённые действия
- Чтение файлов репо; `sha256sum`; `git show <commit>:<path> | sha256sum`.
- Короткие read-only python-однострочники (json.load, np.load, пересчёты).
- Ничего в репо кроме `docs/dynamic/T4_1_REVIEW_R2.md` НЕ менять. Скрипт эксперимента НЕ гонять.
- Бюджет: ≤ 12 tool-вызовов суммарно. Перебор → пиши файл с тем, что есть + VERDICT + маркер.

## Критерии STOP
- Не можешь прочитать артефакт → STOP_READ.
- sha256 артефакта ≠ `33cb5dafca59b0dc2ee7f1ece1f4e3ed064b48b7e7e2a12d9f7a074daa96bd0d` → STOP_SHA_MISMATCH (артефакт менялся).
- сомнение в определении, не зафиксированном в TZ → F? [MINOR] «TZ молчит», не додумывать.
