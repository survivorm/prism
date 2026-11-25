# Внешнее ревью артефакта: AT0_11b r3 (out-of-doc gap₁₂)

Промпт: docs/dynamic/PROMPT_AT0_11b_R3_REVIEW_ARTIFACT.md (sha b3f0ee0df4a7a21e)
Артефакт: results/_audit_checks/at0_11b_tuned_lens_r3.json (sha bd5be9391c8059eb)

```


Все 6 проверок выполнены численно. Итог:

1. OK Провенанс: 5 пересчитанных diff (CEp_in_18=1.42e-07, CEr_in_6=3.58e-07, gap_in_12=3.43e-07, CEp_o2d_12=0.0, R2_o2d_19=0.0) в точности совпадают с сохранёнными; max 8.64e-07 ≤ tol 1e-4, c3_provenance_max согласуется; rank_in/rank_o2d = 1024 × 6; c1_pool=True, c2=2.50e-06 ≤ 1e-5.
2. OK Вердикты из r3-чисел: 5 diffs_o2d (0.367/1.465/0.242/0.670/0.364) все > 0 ⇒ PROBE_MONOTONE; gap_12_o2d=7.2727 > 0.2 ⇒ PROBE_BETTER; пересчёт по CEp_o2d_curve воспроизводит diffs_o2d в точности.
3. OK published_prev: r2 sha 7694ab2433c74c40 = фактический sha r2-артефакта; вердикты r2 (PROBE_DEPTH/PROBE_BETTER) совпадают; verdicts_delta.prev = published_prev.verdicts; старые вердикты сохранены (verdict_prev в обоих блоках + published_prev).
4. OK gap_o2d честный: gap[6]=6.896882772445679, gap[12]=7.272658944129944, gap[18]=8.426217317581177 = raw_o2d − CEp_o2d в точности (скрипт: одно test_keys для raw и tuned, тот же holdout {chat:0, code:0, math:0, wiki:0}); gap_12_o2d=7.2727 ≠ in-sample 9.0568.
5. OK Гейты/кавты: controls.gates 4/4 True; caveats указывает out-of-doc (fit 28 / тест 4, тот же holdout что r2); trackio.ok=false подтверждён фактом (import trackio реально падает с тем же ImportError httpx); store 3150 B, sha 133f8cda6e3fcf6d = store_sha256, содержит raw/insample/o2d-массивы.
6. OK Целостность: status=ok, маркер AT0_11B_R3_DONE, n_docs=32, S=128, seed=3, 6 слоёв, NaN в JSON = 0, prereg.sha256=2e1a82fe600297de = факт, script_sha256=e9a9c68ac0c13cc6 = факт.
ИТОГ_ART: PASS
FIX: нет
AT0_11B_R3_ART_REVIEW_DONE
SUBAGENT_RC=0
```
