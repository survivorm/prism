# Внешнее ревью ТЗ: AT0_11c store (per-doc ряды внимания)

Промпт: docs/dynamic/PROMPT_AT0_11c_STORE_REVIEW_TZ.md (sha 27b4b9ade584666d)
ТЗ: docs/dynamic/TZ_AT0_11c_STORE.md (sha 478241391b2eadd6)

## Раунд 1 (ИТОГ_TZ: PASS, FIX: нет)
```


Ревью: `docs/dynamic/TZ_AT0_11C_STORE_REVIEW.md` (VERDICT + маркер на диске, CJK-гейт чист)

- sha: TZ 478241391b2eadd6, скрипт 961af5d973b06c57, r2 2c51427418995ffa (совпало), аудит 0f47d644352976c4
1. OK Мотивация: аудит §11.3 (строки 266–270) — per-doc ряды не сохранены (r2=9162 B: только per_doc-скаляры; реанализ=16014 B: per-doc массивов нет — проверено walk'ом), повтор = forward 433–454 с.
2. OK per-head: `entropy_curves` считает энтропию per-head, затем `.mean(axis=0)` (строки 106–124); докстринг строка 113 «энтропия head-mean НЕ равна среднему энтропий» — head-mean ряд для C недостаточен.
3. OK C3 исполним: r2 содержит per_doc (32×6 слоёв) в `block_A_anchoring`/`block_C_entropy` + `block_B_locality.rho_pooled_F23`=−0.406044; пере-вывод = код реанализа, воспроизведшего r2 с 5.50e-07 ≤ 1e-4.
4. OK C2: [6,32,8,128,128] — full_attention ровно на 3,7,11,15,19,23 (text_config.layer_types); nd=32 (4 домена×2, замерено); n_heads=8 (num_attention_heads); S=128 (docs[:128]); гейты согласованы с r2 (rowsum_max 4.77e-07, causal_max 0.0).
5. OK Исполняемо: пути/модель/eager/f32/FA_IDX/npz/манифест/смоук/run_one.sh/лог/trackio — все в ТЗ; унаследовано из цитируемого реанализа без явного повтора: локальный путь /data/Qwen/Qwen3.5-0.8B и порядок docs (sorted×slot) — копируются дословно из указанного источника.
6. OK Границы: шапка «не новая ревизия вердиктов», kind:store, B:null (нулей нет), §5 «npz — в .gitignore, как другие стторы r3» — проверено: .gitignore:75 `*.npz`, сторы at0_11_r3/at0_11b_r3 на диске.

ИТОГ_TZ: PASS
FIX: нет
AT0_11C_STORE_TZ_REVIEW_DONE
SUBAGENT_RC=0
```
