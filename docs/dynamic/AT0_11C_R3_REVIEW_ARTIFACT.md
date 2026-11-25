# Внешнее ревью артефакта: AT0_11c r3 (disk-only re-derive)

Промпт: docs/dynamic/PROMPT_AT0_11c_R3_REVIEW_ARTIFACT.md (sha b5c931d94a6298cb)
Артефакт: results/_audit_checks/at0_11c_attention_r3.json (sha 4c8cc1aeb8f383fc)

```


1. **OK** Провенанс: rean_sha256=dc68d56854b0521d и prev_sha256=2c51427418995ffa — оба сверены с фактическими `sha256sum` файлов (совпадение), rean status/nd/B/layers = ok/32/200/[3,7,11,15,19,23], rean_sha_ok/prev_sha_ok=true.
2. **OK** Правила ТЗ §2 на числах: A 1.865>1 ∧ 0.16827>0 ∧ |12.01|≥3 → ANCHOR_GROWTH; B |−0.406044|>0.037557 ∧ 0.0<0.05 → LOCALITY_TREND; C −0.39959<0∧|−25.72|≥3 ∧ 0.858844>0∧|56.7|≥3 → CONCENTRATING — совпадает с `verdicts` артефакта и с ожиданием.
3. **OK** Числа = реанализу: A R_end_mean 1.865/trend 0.16827, B rho −0.406044/p99 0.037557, C Hnorm −0.39959/recency 0.858844 — точное совпадение с блоками F23_* в `at0_11c_audit_reanalysis.json`; per_layer A и C (6 слоёв) также 1:1 с реанализом.
4. **OK** published_prev {r2, 2c51427418995ffa, {NO_ANCHOR_END, LOCALITY_TREND, STATIONARY_ENTROPY}} — sha сверен с файлом, verdicts совпадают с r2-артефактом; `verdicts_delta` prev-элементы совпадают с published_prev, все 3 старых вердикта сохранены (правило 10).
5. **OK** Честность: `note` = disk-only из reanalysis + per-doc стор как follow-up с forward (вне прогона), совпадает с §0/§5 ТЗ; rule-строки используют правильные наблюдаемые (A: R(p)=A_start·(p+1), C: H_full/ln(p+1) + recency A_last·(p+1)/min(p+1,8)) по §1 ТЗ; trackio.ok=false с ImportError httpx.
6. **OK** Целостность: status=ok, маркер AT0_11C_R3_DONE (строка 254), nd=32, B=200, fa_layers 6 слоёв, grep NaN=0 вхождений, prereg.sha256=9185c4e5a3ab2540 (фактический), script_sha256=5d196ef5ec082de8 (фактический скрипт, 267 строк), per_layer A и C — по 6 слоёв.

ИТОГ_ART: PASS
FIX: нет
AT0_11C_R3_ART_REVIEW_DONE
SUBAGENT_RC=0
```
