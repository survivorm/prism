# Ревью ТЗ STRAYED C2 (E-37: базис и покрытие, аудит указателей)

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
Время-бокс: ~20 мин. Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу).

## Объект
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C2.md (сначала `sha256sum` — в шапку)

## Контекст (все на диске)
- Runbook (спека C2): /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md (блок «C2 — E-37»)
- Старый TZ C2: /home/survivor/work/prism/docs/strayed_experiments_TZ.md (~строка 195, блок C2)
- Карточка E-37: /home/survivor/work/prism/docs/ref-exp.md (блок E-37, ~строки 997–1007)
- md-сводка E-37: /home/survivor/work/prism/results/exp37_p_sensitivity.md
- B-артефакты: /home/survivor/work/prism/results/exp37r_B_ug_attribution.json (freq),
  /home/survivor/work/prism/results/exp37_exp27c_B_ug_attribution.json (positional)
- A1-артефакт: /home/survivor/work/prism/results/exp37_A1_K_anatomy.json
- Маппинг базиса: /home/survivor/work/prism/experiments/e31_40/_e38_cache.py (_COLUMN_MODE)
- Аудит волны 8: /home/survivor/work/prism/docs/strayed_experiments.md (~строки 1525–1545)
- Скрипт E-37: /home/survivor/work/prism/experiments/e31_40/exp37_p_sensitivity.py
- Канон-конвенции (machine, stop, trackio, провенанс): TZ/артефакты S1–S3:
  /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S3.md,
  /home/survivor/work/prism/docs/dynamic/S2_artifact_review.md
- Домашние правила: /home/survivor/work/prism/AGENTS.md

## Что проверить (таблица 1..N, по строке: № | пункт | статус | что пересчитал/нашёл)
1. **Самодостаточность**: все пути существуют (ls); константы (12 143/8 117 байт — stat;
   слои freq 6/12/18/19/22/23 и positional 6/19/22/23 — проверить по JSON keys;
   0.025017503648996353 / 0.6262947767972946 — по A1 JSON L22); источники полными путями.
   Работник без памяти выполнит дословно?
2. **Базис**: маппинг exp27b→freq / exp27c→positional — сверить с `_e38_cache.py`
   (_COLUMN_MODE, точные строки); имя файла `exp37r_*` = прогон на exp27b — обосновано
   (скрипт exp37_p_sensitivity.py — как определяет кэш? PRISM_JCACHE/_ec.CACHE_ID;
   кто запускал exp37r с каким кэшем — проверить по доступным уликам: md-сводка,
   params, комментарии; если не доказуемо — зафиксировать как допущение с источником).
   Утверждение «freq-артефакт = exp37r» и «positional = exp37_exp27c» — непротиворечиво
   с карточкой (ref-exp: «Базис: basis=U128-freq (exp27b)» для B-чисел; «Тот же скрипт,
   прогнанный на positional-кэше (results/exp37_exp27c_B_ug_attribution.json)»)?
3. **Coverage**: alive_frac = 1 − excluded_frac — числа: freq L6/12/18/22/23 = 0.345,
   L19 = 0.806; positional все 4 = 0.810 — пересчитать по JSON; согласовано с карточкой
   («alive-позиций 34.5 % (excluded_frac = 0.655)», «positional … alive 81 %»)?
   Ловушка: L19 в freq-артефакте excluded_frac = 0.194 — карточка: «peaked_only = 0.151
   (L19: 0.194 — нет P128_RAW в кэше, sentinel не сработал)» — TZ покрывает эту
   особенность (L19 freq: alive 0.806, но это НЕ sentinel∪peaked, а только peaked —
   зафиксировать или достаточно числа)?
4. **Пересчёт 0.626/0.025**: источники (A1, не exp37r_A1) — сверить: в A1 (без r) L22
   rndp = 0.6262947767972946? (exp37r_A1: 0.6286316812038422 — ДРУГОЕ число! Почему
   TZ берёт A1 без r — md-сводка ссылается на `exp37_A1_K_anatomy.json` и таблица
   md: L22 rndp = 0.626 — т.е. md-числа от A1 без r; обосновано?); assert
   round(x, 3) — Python-round (banker's rounding) — 0.025017... → 0.025 ✓,
   0.62629... → 0.626 ✓ (нет граница-кейсов: 0.6255?); семантика «косинусы, не доля
   убитого» — сверить с карточкой (counter-example: «align_Kp: real 0.025–0.186 vs
   random p 0.626–0.780 (9–25×)»).
5. **Аудит указателей**: grep-команды TZ — достаточны (покроют md/py)? Классификация
   broken/historical/ok — определена? Известные случаи: (а) ref-exp.md:1007 —
   «указатель … файла не имеет (снято)» — статус? (строка уже помечена снятой — это
   «ok-снят» или «broken»? runbook: «починить указатель в карточке (сообщить точную
   строку)» — какая именно строка карточки «указатель»?); (б) md:3 — битый путь
   (файл experiments/exp37_p_sensitivity.py не существует — проверить ls);
   (в) exp37_p_sensitivity.py:667 — комментарий «results/exp37_B_ug_attribution.json»
   — historical? (это комментарий к коду, который ПИСАЛ в этот файл в прошлой редакции —
   статус historical обоснован?).
6. **git add -f**: TZ «НЕ выполнять, вопрос заказчику» — согласовано с runbook («только
   по указанию заказчика»)? Формулировка вопроса в сводке определена (пути + размеры)?
7. **Схема артефакта §4**: достижима из §2? allow_nan=False — где могут быть NaN
   (excluded_frac = NaN в JSON? — проверить); `n_bytes` — stat, не hardcode?
   `pointers[]` — text-поле (цитата строки) — определено (полный текст строки или
   фрагмент?)?
8. **Противоречия**: внутри ТЗ и с runbook C2 (входы/шаги/артефакт — дословно?
   runbook «дописать basis + coverage» — TZ пишет НОВЫЙ артефакт, а не правит старые
   — допустимо? (старые артефакты — store, не правятся; TZ фиксирует basis/coverage
   отдельно — согласовано с «дописать» в смысле «дополнить картину», а не «править
   файлы»); runbook «пересчитать 98.7/2.6 → 0.626/0.025 из артефакта (assert)» — TZ
   интерпретирует как «вытащить 0.626/0.025 из A1 с assert» (98.7/2.6 — снятые числа,
   пересчёту не подлежат) — обосновано?).
9. **Стоп/машина/запуск**: §3, §6 — по канону S1/S2 (STOP-файл + маркер, machine_note,
   run_one.sh, 10G, disk-only без trackio по прецеденту S2 — TZ S2 §10 дословно?);
   команда запуска — формат по run_one.sh (bash -c re-join $*; один quoted-аргумент)?
10. **Интерпретационный гейт** (AGENTS p.6): C2 — реанализ/аудит, не эксперимент с
   вердиктом — effect-size гейт: публикация полных чисел (0.0250175/0.6262948) и
   семантики обязательна (не «≈0.63/0.03»)?

## Критерии
- MAJOR = формула/провенанс/пре-рег/самодостаточность сломаны; MINOR = текст/краевые
  случаи; NIT = косметика. Сомнение → STOP-страница с вопросом.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C2_REVIEW.md
Шапка: sha256 TZ, дата, «внешнее ревью ТЗ C2».
Таблица 1..10. Секция «Замечания» (MAJOR/MINOR/NIT, поимённо).
Строка «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: TZ_C2_REVIEW_DONE
