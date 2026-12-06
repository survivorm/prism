# ROLE
Враждебный ревьюер ТЗ (r5), КОРОТКИЙ повторный проход после REVISE. Одна задача: проверить
закрытие 2 MAJOR ревью R5 и sanity новых утверждений. Не переоткрывай закрытые вопросы
(метрики §2, правило вердикта §5, гейты §3, G-parity-дизайн — проверены в R5).

# БЮДЖЕТ (первым)
- Файл: `/home/survivor/work/prism/docs/dynamic/SB5_TZ_REVIEW_R5_1.md`.
- ШАГ 0 (до проверок): запиши в файл `VERDICT: REVISE` (потом исправишь на правду).
- ≤ **3** проверки. ≤ **2** FATAL, ≤ **2** MAJOR. Файл ≤ **250** слов. Числа не выдумывать.
  Ответ в чат ≤ 150 знаков.

# Шаг 0 (обязателен): само-проверка доставки
`cd /home/survivor/work/prism && sha256sum docs/TZ_E16S_SB5.md`
Ожидается: `feb1668f6c8f41118a0f891fbb226438cb4f4923149542306d68f6f51efb13e1`.
Нет файла / sha не совпадает → в результат пиши `DELIVERY_BROKEN` и стоп.

# ВХОД (только эти файлы)
- ТЗ r5: `/home/survivor/work/prism/docs/TZ_E16S_SB5.md` (sha выше) — §8c + журнал §12 (r5-запись).
- Ревью R5: `/home/survivor/work/prism/docs/dynamic/SB5_TZ_REVIEW_R5.md` (что требовалось закрыть).
- Код машины (read-only, для сверки): `/home/survivor/work/prism/experiments/e16/e16s_sb5.py`.

# ПРОВЕРКИ
1. **MAJOR-1 CLOSED?** §8c.4 фиксирует механизм исполнения 3600 s: код-чек `elapsed > BUDGET_
   ANALYZE ⇒ SB5_BUDGET_EXCEEDED + RC=2` + backstop `SB5_SESSION_BUDGET=7200` + явная смена
   r4-константы 21600→3600. Противоречит ли это §8a (resume-семантика SESSION_BUDGET)?
2. **MAJOR-2 CLOSED?** §8c.6 S1: `rel_g1 < 1e-3` ГЕЙТОМ (не диагностика). 1e-3 согласовано:
   ожидание ~0..1e-6 (два идентичных форварда) — подтвердимо ли это в коде (zA/zB — два
   последовательных fwd с noop-хуком, :609-637)? Не ложно-красный ли порог?
3. **Новые утверждения sanity:** (a) VRAM-пик двух моделей 6.4 GB транзиентно — сверь с кодом
   (mQ_G + mF живы одновременно? E_F_G detach? `del mF`?); (b) «первая ячейка публикует
   MemTotal/MemAvailable + torch-baseline» — исполнимо ли это в билдере ядра (что это за
   «ячейка» — ядро = notebook, есть ли место для такой ячейки/кода в §8c.6-стадиях? если нет —
   укажи); (c) journal §12 r5-запись честно описывает закрытие.

# ФОРМАТ ФАЙЛА (точно)
```
VERDICT: PASS | REVISE | FAIL
## CLOSURE (MAJOR-1/MAJOR-2: CLOSED|PARTIAL|NOT — строка+ссылка)
## FATAL (≤2; если нет — «нет»)
## MAJOR (≤2; если нет — «нет»)
## READY_TO_RUN (да/нет; ≤2 строки)
## CHECKS_EXECUTED (file:line)
REVIEW_R5_1_DONE
```
Последняя строка — ровно `REVIEW_R5_1_DONE` (дублируй и в stdout).
