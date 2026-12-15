VERDICT: REVISE
sha: -

## A. Классы норм — СОГЛАСЕН (две оговорки)
- Qwen3_5RMSNorm (modeling_qwen3_5.py:720-734): weight=zeros (L724), forward = norm(x)*(1.0+weight) (L730-733). ✓
- Используется для input_layernorm/post_attention_layernorm (L750-751) и финального norm (L1138) ✓, НО также для q_norm/k_norm по head_dim (L653-654) — утверждение неполное.
- Qwen3_5RMSNormGated (L168-184): weight=ones (L171), norm(x)*weight*SiLU(gate) ✓.
- Единственное применение — L421: self.norm в Qwen3_5GatedDeltaNet (head_v_dim). Оговорка: это миксер ЛИНЕЙНОГО внимания, не Qwen3_5Attention (full attention). config.text_config.layer_types: full_attention на слоях 3,7,11,15,19,23 (0-индекс), остальные — linear_attention.
- «К сохраняемым векторам не относится» — согласен: нормирует внутренний v-поток GatedDeltaNet, не hs.

## B. Индексация — арифметика верна, последняя фраза — НЕ СОГЛАСЕН
- Проход (L1129-1210): hs=embeds → 24 блока подряд → hs=self.norm(hs). DeepStack в файле отсутствует (grep deepstack — пусто), промежуточных в цепочке нет. ✓
- Механизм захвата: transformers/utils/output_capturing.py — хук дописывает input первого слоя (embeds), затем output каждого слоя; capture_outputs (tie_last_hidden_states=True по умолчанию) ЗАМЕНЯЕТ последний элемент: collected[:-1] + last_hidden_state. Итог: hs[0]=embeds, hs[L]=выход блока L−1 (L=1..23) ✓, НО hs[24] = ВЫХОД final_norm (post-norm), не вход. Вход final_norm (выход блока 23) в кортеж не попадает.
- Подтверждение в самом репо: experiments/e16/e16s_qp_inj3.py:148 «hidden_states[k] = выход блока k−1; слот[24] = post-norm (tie…)»; e16s_replay.py:401 «после финальной нормы».
- Отсюда «для hs[L] брать in_ln_{L}» ✓ (потребитель hs[L] = input_layernorm блока L); «вход final_norm — hs[24]» ✗. Применение γ final_norm к slot[24] — двойная норма (e16s_replay.py:431 фиксирует «норма дважды»).

## C. γ_eff = 1+w безусловно — СОГЛАСЕН (часть чисел не пересчитана)
- Ключи: в единственном шарде model.safetensors-00001-of-00001.safetensors присутствуют model.language_model.layers.{4,8,12,18,23}.input_layernorm.weight и model.language_model.norm.weight (скан header, тензоры не грузили). ✓
- /tmp/tlj_optics2.py: gamma = 1.0 + weight безусловно (load_gammas); assert gamma.min() > 0 (строка 58) — assert ПРАВЕЛЕН: ловит чтение сырого w как γ (для final_norm сырой min(w)=-0.7773 < 0).
- mean(w_raw)=+3.3092, min(w_raw)=-0.7773 (final_norm) — цитата из docstring optics2; min(1+w)=1−0.7773=+0.2227>0.
- НЕ пересчитано мной (вызов упал на safetensors API): min(1+w) для input_layernorm L∈{4,8,12,18,23}. Остаточный риск мал: assert в optics2 срабатывает на всех загружаемых γ при старте.
- Косметика: load_gammas берёт sorted(glob)[0] — только первый шард; здесь n_shards=1 (проверено), при мультишардовом чекпоинте сообщение «в чекпоинте нет ключа» было бы ложным (проверяется шард 0).

## D. Дешёвые гейты на «другое соглашение hs» (без модели)
1. Побитовое совпадение t=0 между сидами одного промпта: max|h(сид_i,t=0)−h(сид_1,t=0)|=0 (префилл детерминирован). Ловит перестановку строк/сидов; НЕ ловит сдвиг индексации (t=0 остаётся детерминированным). Реализован: гейт row_order_and_prefill_determinism в optics2 (t=0 <1e-5, t=1 >1e-3).
2. Плавность ‖hs[L]‖ по L: в правильной цепочке ratios соседних слотов ограничены (гейт, напр., [0.5,2]); внедрение промежуточных выходов даёт скачок в норме в конкретном слоте (масштаб нормы ~sqrt(d)*mean(γ) против остаточного потока). Читаемо напрямую из per-slot means в tlj_disc_*.npz.
3. Постнормный отпечаток slot[24]: если слот post-norm, то rms(h24/(1+w_final)) ≈ 1 (тождество norm(x)*(1+w)/(1+w)); если это вход final_norm, величина data-dependent и, как правило, ≠1. Однострочная проверка с γ из чекпоинта.

## ИТОГ
VERDICT: REVISE
- Требует правки: утверждение B «вход final_norm — hs[24]» — при конвенции HF (tie_last_hidden_states=True), которой пользуется репо, slot[24] = post-final-norm; вход final_norm из кортежа исключён. Если генератор помечал вектор как «вход final_norm» по hs[24] — это систематическая ошибка маркировки (см. D.3 для проверки).
- Оговорки к A: Gated-класс живёт в Qwen3_5GatedDeltaNet (не в Qwen3_5Attention); Qwen3_5RMSNorm покрывает также q_norm/k_norm.
- Остальное (A-ядро, in_ln_L-парирование, C) подтверждено статически.
NORMDOCK_R1_DONE
