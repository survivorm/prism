Ты — внешний ревьюер кода и артефакта prism (не ТЗ — ТЗ уже прошло ревью, VERDICT: PASS). Проверь ИСПОЛНЕНИЕ T11.0: код, артефакт, и патч TZ r2.2 (diff после ревью).

ФОРМАТ ОТВЕТА — КРИТИЧЕСКИЙ: отвечай КОМАНДАМИ bash (append в файл), НЕ длинным текстом. Каждый ответ = один короткий bash-вызов (append ≤10 строк). Никаких длинных рассуждений.

## Файлы (только эти)
1. `/home/survivor/work/prism/experiments/at11/AT11_t110.py` — код исполнения (sha 2913a1ef47ddf748…, patch r2.2: добавлены E_pool + estimand-блок + self-describing statement; гейт-семантика НЕ менялась).
2. `/home/survivor/work/prism/results/AT11/T11_SINGLE_LAYER_NULL.json` — артефакт (44376 B, status ok, вердикт (a) 4/4).
3. `/home/survivor/work/prism/results/AT11/T11_SINGLE_LAYER_NULL.json.subrev0` — артефакт ДО патча (для проверки детерминизма).
4. `/home/survivor/work/prism/docs/dynamic/TZ_AT11_r2.md` — канон (патч r2.2; sha в шапке). Читай §0, §1, §2, §7.
5. `/home/survivor/work/prism/results/AT11/at11_t110.log` — лог прогона (RUN_RC=0, маркер AT11_T110_DONE).
6. `/home/survivor/work/prism/experiments/at11/d4_synth_ref.py` — D4-скрипт (T11.1-референс, sha cb1ced6f…).

НЕ читать: .trackio, git, results/ (кроме п.2–3,5), docs/ (кроме п.4), experiments/ (кроме п.1,6).

## Что проверить
А) **Код vs TZ r2.2 (по пунктам, 1 строка каждый):**
   A1. Гейты: anchors_B/anchors_S ±1e-3, nulls ±0.01, RW ±0.05 — формулы и последовательность (guards → finish_early ДО вердикта)?
   A2. Estimand: гейтовый E = median_n d^{(n)} (строка с np.median(dvals)); E_pool = excess_pair − max(excess_single концов) — в артефакт, НЕ в гейт (pair_outcome использует только e/ci)?
   A3. d^{(n)} — та же форма, что и real (nrm-единичные, медиана cos соседних), нули-константы?
   A4. CI: bootstrap B=2000 seed 2024 по ок-докам, медиана в ресемпле, percentile [2.5,97.5]?
   A5. Пул/eligible: n_ok=36, eligible=35 (wiki_13 вне crossdoc), сиды 2024/2025?
   A6. trackio: t=0 config (started_at, script_sha, seed, revision, device, model, log+md5), этапы, finally/atexit crash-дописывание?
   A7. machine: script_sha, sys.executable, machine_subrevision?
   A8. Мёртвый код / дубли / несовместимости в самом скрипте (коротко).
Б) **Артефакт (внутренняя консистентность, пересчитай):**
   B1. E_pool из полей артефакта: excess_pair[p] − base_excess_single[p] == E_pool[p]? (все 4 пары)
   B2. E == median(d_by_doc)? (все 4 пары)
   B3. statement: числа в строке вердикта = поля артефакта?
   B4. Р2-4 ключи: seeds, eligible, npz_sha/t25_sha/A4-ша в pins?
   B5. Детерминизм: артефакт vs subrev0 — разница ТОЛЬКО trackio.md5 + новые поля (E_pool, estimand, statement/per_pair формат, script_sha)?
В) **Патч TZ r2.2 (3 строки):** неоднозначность E снята корректно? Гейт не менялся задним числом (исполненное канонизировано, не наоборот)? Формулы §2 согласованы с кодом?

## Вывод (append в файл по порядку)
Файл: `/home/survivor/work/prism/docs/dynamic/AT11_T110_REVIEW_r1.md`
1) заголовок (2 стр): «# AT11 T11.0 — ревью кода и артефакта (r1)» + дата, shas.
2) блок А (8 строк: A1..A8, по 1 строке: ОК/НЕ ОК + 1 факт).
3) блок Б (5 строк: B1..B5, по 1 строке: ОК/НЕ ОК + 1 факт).
4) блок В (1–3 строки).
5) «## NOTES» (1–2 строки, если есть).
6) финал:
VERDICT: PASS|REVISE|FAIL
AT11_T110_REVIEW_R1_DONE

Только факты из 6 файлов. Финальный stdout (1 строка): AT11_T110_REVIEW_R1_DONE
