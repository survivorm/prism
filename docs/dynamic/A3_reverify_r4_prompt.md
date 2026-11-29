# A3 r4 re-verify (лёгкая, ≤12 tool calls)

Ты — ревьюер. ЗАДАЧА: закрыть MAJOR-1 артефакт-ревью (A3_artifact_review.md,
REVISE) перепуском r4. НЕ гоняй selftest/форварды (175 с — не нужно). Только
чек-и ниже (grep/JSON/exec ≤30 с).

## Файлы
- Ревью r3: docs/dynamic/A3_artifact_review.md (VERDICT: REVISE, MAJOR-1)
- Скрипт: experiments/_audit_checks/a3_e6_nulls_power.py (r4, on-disk)
- Артефакт: results/e6_nulls_power.json (r4)
- Сводка: docs/dynamic/STRAYED_A3_RESULT.md (r4, A3_DONE)
- Лог r4: /tmp/a3_e6_nulls.log (RUN_PROVENANCE)

## Чек-и
1. **MAJOR-1 закрыт (провенанс чист)**: артефакт machine_subrevision = r4;
   provenance.script_sha256 = sha256 on-disk скрипта (exec: sha256sum);
   trackio r4 (RUN_PROVENANCE из /tmp/a3_e6_nulls.log): script_sha = тот же
   (продюсер = on-disk = артефакт — три sha сходятся).
2. **Р3-инцидент задокументирован**: в сводке И/ИЛИ docstring скрипта —
   расхождение r3 (trackio 69e69373… ≠ on-disk d5d8701d…, mtime 06:50:38,
   «машине r3 пинится к двум скриптам», «r4 = перепуск on-disk»);
   docstring MACHINE_SUBREV комментирует r4.
3. **Числа бит-в-бит vs r3-ревью** (из A3_artifact_review.md «Итог»):
   null_informative=true (power_count=21); (ii) ρ(KL_first, KL_actual)=0.662
   [0.247, 0.872]; ρ_excl=0.100 [−0.858, +0.903] (n=5); per-layer (i)-таблица
   сводки = артефакту (спот: 4 пары). pool_fp d2ef428e в логе r4.
4. **NIT-1 (sentinel-формулировка)**: TZ v1.1 просит «undefined (gap
   constant)»; что в артефакте сейчас (r4)? — если осталось
   {rho: null, note: "gap ≡ 1.0 (sentinel) — ρ не определён"} — это
   допустимо (суть: не NaN + явная метка) — зафиксировать как «суть
   соблюдена, дословно не по TZ — NIT не закрыт, косметика, решение
   заказчика».
5. **NIT-2 (регенерация сводки)**: сводка r4 — скриптом или с ручной
   правкой? (mtime сводки vs finished_at r4; единственная известная ручная
   правка r3 — «карточка E-6 говорит» — есть ли в r4-сводке).
6. **Вердикт не изменился**: null_informative / ρ-значения / статус E-6 —
   как в r3-ревью (перепуск не должен менять вывод).
7. **Канон не тронут**: git status --short по docs/paper.md,
   docs/ref-exp.md, docs/strayed_experiments.md — пусто.
8. **Скрипт r4-качество**: CJK-гейт; py_compile OK (exec).

## Формат (ФАЙЛ — ОБЯЗАТЕЛЬНО)
docs/dynamic/A3_reverify_r4.md:
  # A3 r4 — re-verify
  - Чек 1..8: PASS/FAIL (+ значение)
  - Статус MAJOR-1: закрыт/нет (аргумент)
  VERDICT: PASS|REVISE
  A3_REVERIFY_R4_DONE

Ограничение: ≤12 tool calls. После записи файла — немедленный маркер в stdout.
