# Внешнее ревью артефакта: AT0_11c store (per-doc ряды внимания)

Промпт: docs/dynamic/PROMPT_AT0_11c_STORE_REVIEW_ARTIFACT.md (sha 63255dfad08d485e)
Манифест: results/_audit_checks/at0_11c_store_manifest.json (sha eef825132ad7f71f)
Стор: results/_audit_checks/store/at0_11c_store/attentions.npz (sha e5886058a2df5edf)

```


All 6 checks verified. Manifest sha256[:16] = eef825132ad7f71f; npz sha/size, TZ, r2, reanalysis, script hashes all match actual files.

1. OK Провенанс: store_sha256 e5886058a2df5edf и store_bytes 100665362 = фактические; prev_r2 2c51427418995ffa, reanalysis dc68d56854b0521d сверены с файлами.
2. OK Гейты: c0/c1/c2/c3 все True; C0 4.44e-16, C2 rowsum 4.77e-07 + causality 0.0, C3 max|diff| 5.50e-07 ≤ 1e-4 при n=416.
3. OK Стор исполняемый: np.load без allow_pickle — shape [6,32,8,128,128] float32, finite=True, docs n=32 unicode «domain:slot» (chat:0, <U6).
4. OK Fidelity: (doc0, F3) C_start из npz = -0.160981, r2 per_doc[0] = -0.160981, |diff| = 3.30e-07 ≤ 1e-4 (ещё doc31/F23 3.63e-07, doc17/F11 5.05e-07).
5. OK Честность: kind=store, B=null, note содержит per-doc per-head + disk-only + закрытие §11.3 + npz gitignored с провенансом в манифесте; trackio.ok=false (ImportError httpx).
6. OK Целостность: status=ok, маркер AT0_11C_STORE_DONE, nd=32, heads=8, S=128, fa_layers 6 (3/7/11/15/19/23), JSON без NaN (grep=0), prereg 478241391b2eadd6 и script dcbb59cd9e3b8443 совпадают, npz gitignored (*.npz, .gitignore:75) и не в git.
ИТОГ_ART: PASS
FIX: нет
AT0_11C_STORE_ART_REVIEW_DONE
SUBAGENT_RC=0
```
