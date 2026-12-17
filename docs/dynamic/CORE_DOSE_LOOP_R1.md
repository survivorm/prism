# CORE-DOSE LOOP R1 — ревью ядра prism/dose.py (оценщики дозы линии E16s)

Файлы под проверкой: `prism/dose.py`, `tests/test_dose.py`. Канон:
`experiments/e16/e16s_sb9_trajrepair_gen.py` (блок L172-241).

## (а) Pytest (шаг 2)

Команда: `cd /home/survivor/work/prism && .venv/bin/python -m pytest tests/test_dose.py -q`
Tail вывода:

```
........                                                                 [100%]
8 passed in 2.87s
```

8 passed, 0 failed.

## (б) Побайтовая сверка тел (шаг 3)

Сверка построчно тел функций (без docstring/комментариев), `prism/dose.py` :
`e16s_sb9_trajrepair_gen.py`. Расхождения в выражениях/порядке/константах/default-аргументах: **нет**.

| функция | dose.py : script | совпадает? | расхождение |
|---|---|---|---|
| Bias.fit | L36-37 : L174-175 | да | нет |
| Bias.__call__ | L40 : L178 | да | нет |
| Diag.fit | L47-51 : L183-187 | да | нет (`clamp_min(1e-30)` на месте, порядок `(xc*(u-mu)).sum(0)/(xc*xc).sum(0)` сохранён) |
| Diag.__call__ | L54 : L190 | да | нет |
| RankK.__init__ | L64-65 : L194-195 | да | нет (default `kmax=256, ridge=1e-6` идентичны) |
| RankK.fit | L68-82 : L198-212 | да | нет (`K = max(16, min(self.kmax, x.shape[1], n // 8))`, `torch.eye(K, dtype=torch.float64)` на месте) |
| RankK.__call__ | L85 : L215 | да | нет |
| solve_spd | L90-91 : L220-221 | да | нет (docstring-формулировка переставлена — допустимо) |
| fit_dense | L96-108 : L227-238 | да | нет (`torch.zeros(..., dtype=torch.float64)`, `float(G.diagonal()[1:].mean())`, `w[1:].contiguous()` на месте) |
| dense_apply | L111 : L241 | да | нет |

Числовая перекрёстная проверка не требовалась: тест `test_parity_with_published_sb9_script`
(в зелёных 8) исполняет ОБА тела на одном seeded-входе (seed 20261216, float64) и требует
max-diff == 0.0 для Bias/Diag/RankK/fit_dense(B и b) + равенство K-выбора RankK — пройден.

Дополнительный объект `prism/dose.py` L114-128 — класс `DenseRidge` (обёртка над
`fit_dense`/`dense_apply`, default `lam=0.1`) — в SB9-скрипте отсутствует и в список
сверки не входит; поведение = поведение функций (проверено тестом
`test_dense_exact_recovery_lam0`: max-|Δ| wrapper-vs-function == 0.0). Это добавление ядра,
не расхождение портирования (см. P3-2).

## (в) Замечания P1/P2/P3

- P1: нет.
- P2: нет.
- P3-1 (косметика, `prism/dose.py` docstring L7): опечатка «побаевтовое портирование»
  (правильно «побайтовое»); L25 «Тorch-зависимый модуль» — заглавная Т в слове. То же
  «побаевтовое» в `tests/test_dose.py` docstring L6. На поведение не влияют; поправить при
  следующем касании файлов.
- P3-2 (информация, не дефект): `DenseRidge` в ядре без аналога в SB9-скрипте — тонкая
  обёртка (fit/__call__-интерфейс как у Bias/Diag/RankK). Из `__all__` ядра, добавлена для
  единого интерфейса оценщиков; поведение тождественно функциям (численно подтверждено
  тестом). Если TZ §7 её не предусматривает — это расширение ядра сверх блока L172-241,
  но не нарушение побайтовости (тело `fit_dense`/`dense_apply` не тронуто).
- Факт (шаг 4): `tests/test_dose.py` не читает файлы данных — единственный grep-хит
  `open(/torch.load/.json/.pt` (L9) — упоминание имени артефакта в docstring, не чтение.
  Ответы зафиксированы до данных как константы/пороги в тесте (5.0; 2x+3; 0.9/0.5;
  rel<1e-6; 1e-9; diff == 0.0). Набор тестов совпадает с требуемым списком промпта:
  bias const ✓, diag 2x+3 ✓, rankK capture (seed 123) ✓, rankK rank-2 exact ✓,
  dense exact recovery lam=0 ✓, mutation lam ✓, double-fit seed 20261216 ✓,
  parity с SB9-скриптом ✓.
- Факт (шаг 5, провенанс): docstring `prism/dose.py` (L5-13) ссылается на источник —
  `experiments/e16/e16s_sb9_trajrepair_gen.py` + `docs/TZ_E16S_SB9_TRAJREPAIR.md §7` («Ядро»)
  + артефакт SB9 r1. RULES_CORE.md п.2: known-answer-кейс реально в `tests/test_dose.py`
  (tests/, не в хвосте эксперимента). CJK-гейт: `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}\x{ac00}-\x{d7af}]"
  prism/dose.py tests/test_dose.py` → пусто (исторические CJK в других файлах не в скоуп).

## (г) Вердикт

Pytest зелёный (8 passed / 0 failed, 2.87s); расхождений P1/P2 нет; телa
оценщиков побайтово совпадают с канон-скриптом SB9 r1, численная parity == 0.0.

VERDICT: PASS

## Цитата AGENTS.md «Всегда» пункт 2 (дословно)

> 2. **Нет статуса = нет числа**: утверждение валидно при ≥3 ортогональных
>    каналах (`docs/RULES_REVIEW.md`, Р-ПРАВИЛО).

CORE_DOSE_LOOP_R1_DONE
