Принял r6. В контексте видны `AT0_4_EXEC_REVIEW_r6_answers.md` и substantial `AT0_4_MIX.json`; `AT0_4_rebuild_r6.py`, `AT0_4_mix.py`, `AT0_4_manifest.json` пришли пустыми, поэтому код-ассерты и sha-цепочку я не верифицирую напрямую. Но claim + answers достаточны, чтобы закрыть r5-пункты по числам.

Короткий вердикт:

- **r5 mandatory fix закрыт**: identity-string теперь `2(1−cos)/c0`, не `4`.
- **M1/M2/M5/M6 закрыты**; M4 — pending commit/rm.
- **Моя опечатка в таблице подтверждена**: обе строки были `R1_S13_real`, не `R2_S13_real`.
- **Новое/оставшееся — не арифметика, а статистическая маркировка sensitivity**: `no_w2` n=3 и `no_periodic` n=4 имеют bootstrap-CI, которые нельзя читать как 95% inferential; sign-test там не значим.
- **AT0_4 можно закрывать как own-doc r/DC pilot**, но не как T0.4 corpus/profile.

---

# 1. Что r6 закрыл

| r5-пункт | состояние |
|---|---|
| **mandatory identity factor-2** | `meta.scope`: `r = ‖u_N−u_0‖²/c0 = 2(1−cos)/c0; r/r_max = (1−cos)/2` ✓ |
| **M1 c0_stats denominator** | `c0_stats / low_motion / reachable_frac` теперь по testable-набору: non-degenerate ∧ gnd-ok. Медианы c0: S11 225.36→272.31, S12 260.09→274.41, S13 259.67→287.43. Verdict vacuous ×3 не изменился. Rebuild независимо пересчитывает c0_stats из store + G_nd. |
| **M2 clean naming / own_w2** | Добавлен `no_w2` sensitivity: own_w1, own_w3, own_w6; note явно: own_w2 rep16=0.6766 <0.90, sub-90 periodicity, `min_period_90pct` её не видит. |
| **M5 aggregation_script_sha** | `meta.aggregation_script_sha256 = 281ee287…` присутствует. |
| **M6 decode backend** | `token_provenance_meta.decode_backend = tokenizers…`; rebuild r6 ассертит bit-identity `token_provenance` — пройден. |
| **P1 theorem** | `band_meaning`: c0>4 ⇒ r≤4/c0<1, unit-norm path не может иметь белые приращения; готово для T0-аддентума по команде. |
| **P2/P4 wording** | P2: trunk_carries_absolute_scale, relative modulation 0.10–0.17. P4: absolute null, relative ~0.05–0.4 clean / ~0.77–0.90 degenerate. |

---

# 2. Моя опечатка: таблица была R1_S13, не R2_S13

Answers правы:

```text
c0 = 213.0466  → R1_S13_real.own_w1
c0 = 12.8351   → R1_S13_real.own_w4
R2_S13_real: 276.5155 / 13.2489
```

Я в r5-ревью подписал строки как `R2_S13_real`. Это моя ошибка подписи. Сама identity-проверка от этого не меняется:

```text
R1_S13 own_w1:
  r·c0 = 0.0075010106 × 213.046592 ≈ 1.598065
  2(1−cos) = 2(1−0.200967625) = 1.598065 ✓
  4(1−cos) = 3.19613 ✗

R1_S13 own_w4:
  r·c0 = 0.155089706 × 12.8351305 ≈ 1.990597
  2(1−cos) = 2(1−0.004701689) = 1.990597 ✓
  4(1−cos) = 3.98119 ✗
```

И внутреннее противоречие старой строки подтверждено: если бы `r = 4(1−cos)/c0`, то при `r_max=4/c0` получилось бы `r/r_max = 1−cos`, а не `(1−cos)/2`.

---

# 3. Оставшееся: sensitivity CI / significance

## C1. `no_w2` n=3: bootstrap CI — min–max, не 95% inferential

Артефакт:

```text
no_w2:
  docs = own_w1, own_w3, own_w6
  ratios ≈ 1.2866, 1.2332, 1.3256
  median_ratio = 1.2865766
  boot_ci95 = [1.2332178, 1.3256438]
  n_positive = 3/3
  pairwise = 18/18
```

Для n=3 bootstrap median почти всегда принимает одно из трёх исходных значений. 2.5/97.5 percentile попадает в min/max. То есть этот “CI95” фактически min–max.

Но exact sign test:

```text
3/3 positive ⇒ two-sided p = 2/2³ = 0.25
```

Не значим на α=0.05.

Следствие:

- `no_w2` — **descriptive robustness**, не confirmatory.
- CI, исключающий 1, не должен цитироваться как 95% evidence.
- pairwise 18/18 — descriptive, не 18 независимых наблюдений.

То же для `no_periodic` n=4:

```text
4/4 positive ⇒ two-sided sign p = 2/2⁴ = 0.125
```

Тоже не значим.

Полезная иерархия:

| срез | n docs | sign p two-sided | статус |
|---|---:|---:|---|
| all_8 | 8 | 0.0078125 | significant |
| gnd_filtered | 7 | 0.015625 | significant |
| no_period1 | 6 | 0.03125 | significant |
| no_periodic | 4 | 0.125 | descriptive |
| no_w2 | 3 | 0.25 | descriptive |

Это не ослабляет главный результат: направление сохраняется во всех срезах. Но **формальная значимость теряется на самых чистых малых срезах**. Надо явно писать:

> c0 ratio remains >1 through no_w2 (3/3), but the cleanest subsets are small-n descriptive robustness, not independent confirmatory tests.

Иначе `no_w2 CI excludes 1` будет прочитан как stronger evidence, чем есть.

---

## C2. P1-теорема: формулировка должна быть про net autocorrelation, не обязательно lag-1

Теорема:

\[
r = 1 + 2\sum_{k\ge1}\hat\rho_T(k)
\]

и

\[
c_0>4 \Rightarrow r<1 \Rightarrow \sum_{k\ge1}\hat\rho_T(k)<0.
\]

Это **отрицательная суммарная автокорреляция**, не автоматически отрицательный lag-1.

В аддентум лучше:

> При c0>4 unit-norm path не может иметь белые приращения; net autocorrelation отрицательна. Lag-1 dip — отдельное измеренное свойство, не прямое следствие одного только r<1.

Сейчас `band_meaning` говорит “анти-персистентность кинематична”. Это допустимо как shorthand, но для T0-аддентума лучше точная формулировка.

---

## C3. Sub-90 periodicity: no_w2 убирает own_w2, но надо проверить остальных

`own_w2` исключён из-за rep16=0.6766. Хорошо.

Но `no_w2` оставляет own_w1, own_w3, own_w6. Надо отчитать их rep8/rep16/max_period_agreement, чтобы убедиться, что там нет другой sub-90 periodicity.

Особенно own_w6 decode выглядит как повторяемое product description. Если rep16 тоже высок, “cleanest” может быть ещё уже.

Минимум:

```text
table: doc, min_period_90pct, rep8, rep16, max_period_agreement_1_16
optional sensitivity: rep16 < 0.2
```

Это не обязательно меняет c0-направление, но закрывает слово “clean”.

---

## C4. Retired stores: pending explicit rm

Answers:

```text
old store ab8ec0ed… сохранён, untracked — удаление в коммите вместе с e852a4bd… и 4c0a1db2…
```

Если файл untracked, `git commit` сам его не удалит. Нужен explicit `rm` / `git clean`-safe step.

Пока не удалён — на диске лежит старый store с другими числами. Это provenance-риск до коммита.

---

## C5. Manifest / rebuild не видны

Answers говорят “цепочка 4/4”, но `AT0_4_manifest.json` и `AT0_4_rebuild_r6.py` в контексте пустые.

Я вижу:

```text
meta.script_sha256 = f59035c0…
meta.aggregation_script_sha256 = 281ee287…
store = 205a5965cf963eff…
```

Но не могу проверить:

```text
manifest.claim_sha256
manifest.store_sha256
rebuild r6 asserts
```

Если это просто extraction-empty — ок. Если нет, надо приложить manifest/rebuild или вывод self-check.

---

# 4. Что теперь можно публиковать

## c0 headline

Можно:

> Post-hoc paired own-doc comparison: trained total step energy c0 exceeds random median by 1.442× [CI95 1.287, 1.656], 8/8 docs; per-instance sign tests 8/8. Direction persists under G_nd filtering (7/7), removing period-1 loops (6/6), removing all ≥90% token-periodic docs (4/4), and removing sub-90 periodic own_w2 (3/3). The cleanest subsets are small-n descriptive robustness, not confirmatory. Endpoint cosine does not show a comparable systematic shift; r variation is largely c0-driven.

Нельзя:

> no_w2 proves the clean effect at 95% confidence.

## P1

Можно:

> P1 is structurally vacuous: c0≈260–287 ⇒ r_max≈0.014–0.031 ≪ 0.75. Synthetic nulls show the r-band is not a coherent-drift detector. Theorem: c0>4 forces r<1 for unit-norm paths, i.e. net negative autocorrelation is kinematic.

Нельзя:

> random weights fail a meaningful drift/orthogonality test.

## P2

Можно:

> R1 vs R2 absolute r difference is below 0.1; trunk dominates absolute r scale. Tied input embedding gives nonzero relative modulation: median |Δr|/r ≈ 0.10–0.17. Hidden-state r does not identify lm_head contribution.

## P4

Можно:

> Random models show null median absolute order sensitivity under threshold 0.1, but relative sensitivity is ~5–40% on clean docs and ~77–90% on degenerate low-motion docs. Systematic absolute flags occur only on period-1 low-motion docs: own_w4 6/6, own_w0 2/6.

## P3/P5

Можно:

> Positive median real-vs-mix difference, descriptive only: sign p=0.289, CI includes 0; n=8 has power only for unanimity. P5 is algebraic mirror.

---

# 5. Минимальный патч перед закрытием AT0_4

Без новых форвардов:

1. **Sensitivity significance labels**
   ```text
   no_periodic n=4: sign p=0.125, descriptive
   no_w2 n=3: sign p=0.25, descriptive
   boot_ci95 for n≤4: label small-n bootstrap / min–max, not confirmatory 95%
   ```

2. **P1 theorem wording**
   ```text
   r<1 ⇒ net negative autocorrelation; lag-1 dip separately measured.
   ```

3. **Sub-90 periodicity table**
   ```text
   rep8/rep16/max_period_agreement for no_w2 docs
   optional rep16<0.2 sensitivity
   ```

4. **Explicit rm retired stores**
   ```text
   ab8ec0ed…, e852a4bd…, 4c0a1db2…
   ```

5. **Manifest/rebuild self-check output**
   если пусто не из-за extraction.

---

# 6. Итоговый вердикт

**AT0_4 r6: ACCEPT as own-doc r/DC pilot.**

- mandatory identity fix закрыт;
- M1/M2/M5/M6 закрыты;
- c0 — сильный post-hoc результат, но sensitivity-иерархия должна быть честно маркирована: all_8/gnd/no_period1 значимы по sign, no_periodic/no_w2 — descriptive;
- P1 — теорема/вакус, не тест;
- P2/P4 — с относительными оговорками;
- T0.4 corpus/profile остаётся open.

Главное новое замечание: **не цитировать no_w2 CI как 95% подтверждение**. При n=3 это min–max bootstrap, exact sign p=0.25. Направление c0-сигнала устойчиво, но формальная сила на самых чистых срезах ограничена размером.