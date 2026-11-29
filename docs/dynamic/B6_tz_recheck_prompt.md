# B6 TZ v1.1 re-check (только 5 пунктов, ≤10 tool calls)

Ты — ревьюер. ВНИМАНИЕ: не запускай ничего, что занимает >60 с (нет
self-test-подобных батерей; это диск-only grep/git-проверки). Не пиши
своих «58 чек-батарей» — только 5 пунктов ниже.

## Файлы
- TZ: docs/dynamic/TZ_STRAYED_B6.md (v1.1 — исправлен по первому ревью)
- Первое ревью (ты его писал, напоминание контекста): docs/dynamic/TZ_STRAYED_B6_REVIEW.md

## Проверить ТОЛЬКО (каждый — один grep/git/python):
1. **MAJOR (формулировка)**: TZ §2 п.5 больше не утверждает, что v6
   «не пишет НИ ОДНОГО ключа»; теперь: «пишет 6/14 (description, status,
   baseline_bridge, baseline_KL, scenarios, params — с другим содержимым
   description/params), не пишет 8 (включая 4 ручных); ни одна версия в
   git не пишет все 14». Проверь, что в TZ нет остаточного «ни одного
   ключа» как утверждения о v6 (в другом контексте — допустимо).
2. **MINOR-1**: в TZ есть ПОЛЕ manual_evidence в §3 (spec) с:
   (a) TPU-логом 72a50df (путь kaggle_kernel/kernel-exp19-tpu/…),
   (b) вербальной строкой ‖ΔJ‖=0.1521…, (c) дословным сообщением 72a50df
   «…+ reconstruct JSON from...» (без «(device crash)»), (d)
   params-пересечением ≠ {device}.
3. **MINOR-2**: в §2 п.3 есть ПОЛЕ manual_evidence с перечнем 4 полей +
   TPU-лог + сообщение 72a50df.
4. **MINOR-3**: §5.3 run_command = «python3 exp19_v2.py --device xla
   --dose 0.1 --base-bridge 0.599965» + pair/K/n_samples — в
   params_hardcoded (256/4) + note про knee-lookup.
5. **NIT-2**: в §2 п.3 команда — `git log --all --format='%H' -S"norm_dJ"`
   (НЕ rev-list) с пометкой про git 2.56.0.
6. **NIT-4**: пути docs/paper.md:597, docs/ref-exp.md:1360/1364 (полные).
7. **П.4.3 (из первого ревью)**: в §2 п.6 есть note про
   3da4486/72a50df и бит-в-бит совпадение текущей версии с 72a50df.
8. **Своя проверка (1-2 команды)**: `git show 72a50df --stat | grep exp19`
   (артефакт в коммите) и строка TPU-лога: `git show 72a50df:kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log | grep -n "0.1521" | head -2` — сверь с TZ.

## Формат вывода (ФАЙЛ — ОБЯЗАТЕЛЬНО):
docs/dynamic/TZ_STRAYED_B6_RECHECK.md:
  # B6 TZ v1.1 — re-check
  - П1..П8: PASS/FAIL (+ строка)
  - СВОЯ ПРОВЕРКА: …
  VERDICT: PASS|REVISE
  (максимум 2 правки)
  B6_RECHECK_DONE

Ограничение: ≤10 tool calls, каждый check ≤30 с. После записи файла —
немедленный финальный маркер в stdout.
