# QP_SEP_CODE_REVIEW_R2 (микро-скоуп: фиксы QP_SEP_CODE_REVIEW.md?)

- объект: experiments/e16/e16s_qp_sep.py, sha ДО чтения: 423c94c56ed3633832c24f0a102aa177183da31b4351238ce0f1ae1cc84d0c0c
- (промпт «sha 26e003e0» предшественника не совпал ни с sha1/sha256 файла, ни с git-объектом — не верифицировано, не влияет на вердикт; косметика)

1. **B1 — ЛЕЧЕНО.** L43 `MODEL='/data/Qwen/Qwen3.5-0.8B'`; каталог на диске (config.json, safetensors 1666M, tokenizer). L144-145 оба `from_pretrained(MODEL)`. `str(dev` — только в комментарии L44 (не счёт). Чинить нечего.
2. **rel24 — ЛЕЧЕНО.** L192 `D24.double().norm()/X24.double().norm()` (.double() на обеих); `assert rel_dev < 1e-9` L196, `tol:1e-9` в meta. Блок ПОСЛЕ SEL/REF (L183/L175) и ДО `for b in BLKS: for i in ALL` (L199+). `gate_N1_identity()` вызвана ровно 1× (L179; L193 — упоминание в комментарии), ref не ре-езвится. Чинить нечего.
3. **sv10_raw — ЛЕЧЕНО.** L347 ключ `sv10_raw` + комментарий «сырой S_[9], не отношение»; spectral `S=None` при rs==0 и `min(... if p['S'] is not None, default=None)` — артефакт не уронит. Чинить нечего.
4. **Регрессия — ЦЕЛО.** L278 `sep_loose and beats >= 2.0 and loo_ok`; `all(p['S'] >= 3 and p['rn'] >= 0.3 and p['rs'] <= 0.15)` на L260/306/337; LOO-правило S≥3 на удержанном документе (L275); `meta._seed_note` (L398) и `meta.revision_note` (L392) добавлены. Чинить нечего.
5. **Готов к первому прогону: ДА** (только по перечисленному): MODEL-путь существует с весами, реф `results/E16s/qp_inj3_transfer_r2.json` (107.6K) на месте, гейты known-answer исполняются до данных. Замечания R1 не вижу живых.

VERDICT: PASS (фиксы подтверждены, правок не требуется)
QP_SEP_CODE_R2_DONE
