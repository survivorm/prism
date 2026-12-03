# Внешнее ревью R2-B — верификация фиксов (MAJOR 1/2 + MINOR) в `e16s_sb3a_layers.py`

Роль: независимый ревьюер, часть B (гейты/артефакт/бюджет/провенанс/AGENTS-чеклист). R1 вынес
REVISE (2 MAJOR + 11 MINOR) на файл `55e2c91c…`. Теперь: фиксы внесены, сам sse_gramm поправлен
(трансп-баг в t2 — пойман exec-проверкой, не ревью). Проверь ФИНАЛЬНЫЙ файл.

## Читай
- `experiments/e16/e16s_sb3a_layers.py` — Финальный: sha256 `2f4f0c71bacf8699863d180f56abc570772f38c1714d04839a59760c3f987087`
- `docs/dynamic/SB3A_CODE_REVIEW_R1_B.md` — твой R1 (список замечаний)
- `docs/TZ_E16S_SB3A.md` (r4, sha256 `f574e0ac…cee9`)
- `results/E16s/sb3a_selfcheck_r1.json` (24 chk, все ok; в т.ч. sse_gramm_nonsym_A)
- `logs/E16s/e16s_sb3a_layers_r1.log` (финальный прогон 01:00–01:05, rc=0, E16S_SB3A_DONE)

## Обязательные проверки
1. **MAJOR 1 (NameError layers_out)**: блок checks — ПОСЛЕ статус-веток; exec точного фрагмента
   (3 ветки: ok / stop+interrupted / interrupted) — проверь сам.
2. **MAJOR 2 (мёртвая interrupted-ветка)**: degenerate-гейт без `and not interrupted`;
   budget-STOP ⇒ status=interrupted с частичным профилем (exec фрагмента).
3. **sse_gramm**: t2 = tr(AᵀG_kA) = ‖XA‖² (строковое применение h @ A); self-check
   `sse_gramm_nonsym_A` — явно несимметричный A, строгий порог. Сверь формулу с ТЗ §2.2
   и с прямым ‖Y − XA‖² (exec на малой синтетике, если надо).
4. **11 MINOR R1** — по списку из R1-B: проверь, что каждый закрыт (1: rescue_disk(I) по
   данным; 2: round_err-девиация убрана; 3: G-fla import success ⇒ return 2; 4: art_written
   по факту на диске; 5: локальный san удалён; 6: assert задокументирован (+ TZ r4 §3);
   7: store_sha256_at_start + started_override; 8: stage-точки задокументированы (+ TZ r4);
   9: TZ NOTE-2 — фактический пик; 10: chk-результаты в JSON; 11: статус прогона —
   финальный ok-прогон на финальном коде (script_sha == script_sha_start в артефакте)).
5. **Новое (не было в R1)**: правки r4 не изменили нормативных правил (§2.1/§2.2-формулы/§3/
   §4-гейты/§5-структура/§7-потолки) — сверь, что в r4 только документация.

## Формат (ФАЙЛ: `docs/dynamic/SB3A_CODE_REVIEW_R2_B.md`)
- Шапка: файлы + sha.
- `VERDICT: PASS | REVISE | FAIL`.
- `[ЗАКРЫТ n]` / `[НЕЗАКРЫТ n]` по MAJOR/MINOR; `[НОВОЕ n]` — если найдёшь что-то новое.
- Итог 1–2 строки.
- **Пиши файл ЧАСТЯМИ** (write + `cat >> ... <<'EOF'`), финальный ответ ≤ 5 строк + маркер.
- ПОСЛЕДНЯЯ СТРОКА файла И вывода: `SB3A_CODE_REVIEW_R2_B_DONE`.
## Ограничения
- Писать только в `docs/dynamic/SB3A_CODE_REVIEW_R2_B.md`. Числа — только из файлов.
- Прогон не запускать, git не трогать.
