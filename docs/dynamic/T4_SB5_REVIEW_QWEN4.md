# Qwen4 local review: T4_SB5_cost_probes.md

Драйвер: один запрос к llama-server (Qwen4-35B-A3B, port 8088), temperature=0, max_tokens=8000.
Старт: 2026-12-06 01:45:46, длительность: 6260s.
Маркер модели (REVIEW_QWEN4_DONE в тексте): НЕТ — WARNING: ответ может быть обрублен

---

THINKING:
Let me carefully review each claim C1-C14 against the evidence provided.

C1: "На док 13 форвардов: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12."

Evidence: The per-doc loop shows:
- `_, z_full = _run_fwd(core, ids_use, n_pos=n_use)` — 1 base forward
- For each l in A_TRIO (3 layers): for each arm in arms (chord, null_rand, null_wrong = 3 arms): `_run_fwd` — 3×3 = 9 forwards
- For each l in A_TRIO: oracle `_run_fwd` — 3 forwards
- Total: 1 + 9 + 3 = 13. ✓

The claim says "1 base + 3 слоя × (3 arms + 1 oracle) = 1+12" = 13. CONFIRMED.

C2: "На док 16 full-матмультов [n,1024]@[1024,248320], n≈60: 13 z (hs24@E_Q_Gᵀ в каждом _run_fwd) + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1)."

Let me count matmuls in the per-doc loop:
- z_F: `st["h_F"][24][sl].float() @ E_F_G.T` — 1 matmul
- ref0: `st["h_Q"][24][...].float() @ E_Q_G.T` — 1 matmul
- ref_m1: `st["h_Q"][24][o_m1:...].float() @ E_Q_G.T` — 1 matmul
- base forward: `_run_fwd` returns z = hs24 @ E_Q_G.T — 1 matmul
- 9 arm forwards: each _run_fwd has 1 z matmul — 9 matmuls
- 3 oracle forwards: each _run_fwd has 1 z matmul — 3 matmuls

Total: 1 (z_F) + 2 (pairing refs) + 1 (base) + 9 (arms) + 3 (oracle) = 16. ✓

Wait, but the claim says "13 z (hs24@E_Q_Gᵀ в каждом _run_fwd)". There are 13 _run_fwd calls (1 base + 9 arms + 3 oracle), each with 1 z matmul = 13. Plus 1 z_F + 2 pairing refs = 16. ✓

But wait — the pairing refs use `min(npos, 64)` rows, so they're [≤64, 1024]@[1024, 248320], not [n,1024]@[1024,248320] with n≈60. The claim says "2 pairing-ref (ref0, ref_m1: h_Q[24]@E_Q_Gᵀ, ≤64 строк)" — actually the claim C2 says "16 full-матмультов [n,1024]@[1024,248320], n≈60" but then lists "2 pairing-ref" which are ≤64 rows. The report itself says "≤64 строк" for pairing refs. So the claim C2 as stated says all 16 are [n,1024]@[1024,248320] with n≈60, but 2 of them are ≤64 rows. Hmm, n≈60 and ≤64 are close. Actually n_av = npos - 1 where npos is the number of eval positions. The report says n≈60/doc. The pairing refs use min(npos, 64) rows. If npos ≈ 60, then min(60, 64) = 60. So they're also ~60 rows. OK so this is consistent.

Actually wait, let me re-read C2: "13 z (hs24@E_Q_Gᵀ в каждом _run_fwd) + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1)". 13+1+2 = 16. ✓

But hold on — is the z matmul in _run_fwd really [n,1024]@[1024,248320]? In _run_fwd: `hs24 = hs[24][0, M.ROWMIN:].float()` then `z = hs24 @ E_Q_G.T`. hs24 has shape [T - ROWMIN, 1024] where T is the full sequence length of ids_use. ids_use = docs_all[di][:, :n_use + M.ROWMIN], so T = n_use + ROWMIN. Then hs24 = hs[24][0, ROWMIN:] has shape [n_use, 1024]. So z is [n_use, V]. n_use = n_av ≈ 60. So yes, [n,1024]@[1024,248320] with n≈60. ✓

But wait — the forward pass itself processes the full sequence (n_use + ROWMIN tokens), and the hidden states hs[24] would be [1, T, 1024] where T = n_use + ROWMIN. Then hs24 = hs[24][0, ROWMIN:] = [n_use, 1024]. So the z matmul is [n_use, 1024] @ [1024, V]. ✓

Hmm, but actually there's a subtlety: the claim says "13 z (hs24@E_Q_Gᵀ в каждом _run_fwd)". Each _run_fwd call does exactly one such matmul. There are 13 _run_fwd calls. ✓

So C2: 16 matmuls total. CONFIRMED.

Wait, but I should double check: are there any other matmuls in the per-doc loop? Let me scan... The per-doc loop code shows:
- z_F matmul
- ref0 matmul
- ref_m1 matmul
- base _run_fwd (contains z matmul)
- arms loop: 3 layers × 3 arms = 9 _run_fwd (each contains z matmul)
- oracle loop: 3 layers × 1 oracle = 3 _run_fwd (each contains z matmul)

Total _run_fwd calls: 1 + 9 + 3 = 13. Each has 1 z matmul. Plus 3 explicit matmuls (z_F, ref0, ref_m1). Total 16. ✓

C3: "На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist)."

Let me count _metric calls in the per-doc loop:
- `for l in A_TRIO: _metric(acc["base"][l], ...)` — 3 calls
- For each l in A_TRIO, for each arm (3 arms): `_metric(acc[arm][l], ...)` — 3×3 = 9 calls
- For each l in A_TRIO: `_metric(acc["oracle"][l], ...)` — 3 calls

Total: 3 + 9 + 3 = 15 calls to _metric.

Hmm, the claim says 12. Let me recount.

Actually wait. Let me re-read the code:

```python
for l in A_TRIO:
    _metric(acc["base"][l], z_full[:n_use], z_F, tg)
# послойно независимые forward: интервенция НА ОДНОМ слое ℓ (иначе атрибуция невозможна)
for l in A_TRIO:
    k = doc2fold[di]
    Wc = Wf[l][k]
    arms = {"chord": Wc,
            "null_rand": PM.distance_matched_null(Wc, Qrand[k]),
            "null_wrong": Wf[A_TRIO[(A_TRIO.index(l) + 1) % 3]][k]}
    for arm, Wmap in arms.items():
        got, _ = _run_fwd(core, ids_use, map_per_l={l: Wmap}, n_pos=n_use)
        _metric(acc[arm][l], got[l][:n_use], z_F, tg)
    got_o, _ = _run_fwd(core, ids_use, n_pos=n_use, oracle_per_l={
        l: st["h_F"][l][sl]})       # ТОТ ЖЕ срез sl (n_use строк) и та же n_pos
    _metric(acc["oracle"][l], got_o[l][:n_use], z_F, tg)
```

So:
- base: 3 _metric calls (one per layer)
- arms: 3 layers × 3 arms = 9 _metric calls
- oracle: 3 _metric calls

Total: 3 + 9 + 3 = 15 _metric calls per doc.

The claim C3 says 12. That's CONTRADICTED — it should be 15.

Wait, let me re-read the report: "**12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

Hmm, but maybe the report is counting differently. Let me think... 12 = 3 layers × 4 arms? No, there are 5 arms (base, chord, oracle, null_rand, null_wrong). 3 × 5 = 15. Or maybe 12 = 3 layers × (3 arms + 1 oracle) = 12, forgetting the base? The base metric is also computed (3 calls). So 12 + 3 = 15.

Actually, wait. Let me re-read the claim more carefully. C3 says "На док 12 fp64-метрик". The report says "12 fp64-метрик (_metric)". But the code shows 15 _metric calls. So this is CONTRADICTED.

Hmm, but wait. Let me look at the assembly calculation in C7: "Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док". If there are 15 metrics, then it should be 15×0.26 = 3.9, not 12×0.26 = 3.12. Let me check: 13×1.5 = 19.5, 16×0.27 = 4.32, 12×0.26 = 3.12. Total = 26.94 ≈ 27. If 15 metrics: 19.5 + 4.32 + 3.9 = 27.72. Still ≈27-28. So the assembly number is roughly the same, but the count of 12 is wrong.

Actually, hold on. Let me reconsider. Maybe the report counts "12 fp64-метрик" as the number of _metric calls excluding base? No, that doesn't make sense either. Or maybe the report is counting per-arm-per-layer metrics: 3 layers × 4 non-base arms = 12? But base is also a metric.

Actually, I think the report might have made an error. Let me count again very carefully:

Per doc:
1. base forward → _metric for each of 3 layers = 3 metrics
2. For each of 3 layers:
   - chord arm → _metric = 1
   - null_rand arm → _metric = 1
   - null_wrong arm → _1
   - oracle → _metric = 1
   So per layer: 4 metrics. 3 layers × 4 = 12.
3. Plus base: 3 metrics.

Total: 12 + 3 = 15.

So the report says 12 but the code shows 15. This is a contradiction. The report's "12 fp64-метрик" is wrong; it should be 15.

Wait, but maybe I'm miscounting. Let me look at the code structure again:

```python
for l in A_TRIO:
    _metric(acc["base"][l], z_full[:n_use], z_F, tg)
```
This is 3 calls (one per layer in A_TRIO).

```python
for l in A_TRIO:
    ...
    for arm, Wmap in arms.items():
        ...
        _metric(acc[arm][l], got[l][:n_use], z_F, tg)
    ...
    _metric(acc["oracle"][l], got_o[l][:n_use], z_F, tg)
```
This is 3 layers × (3 arms + 1 oracle) = 12 calls.

Total: 3 + 12 = 15.

So C3 is CONTRADICTED. The correct count is 15, not 12.

Hmm, but wait. Let me re-read the report section 1:

"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

And the assembly: "13×1.5 + 16×0.27 + 12×0.26 ≈ 19.5 + 4.3 + 3.1 ≈ 27 s/док"

If the correct count is 15, then the assembly should be 13×1.5 + 16×0.27 + 15×0.26 = 19.5 + 4.32 + 3.9 = 27.72 ≈ 28 s/док. The difference is small (27 vs 28), but the count is wrong.

Actually, wait. I need to be more careful. Let me re-read the claim C3: "На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist)."

Hmm, is it possible that the report is counting the number of distinct metric computations rather than the number of _metric calls? No, _metric is called 15 times.

Or maybe the report considers that base metrics are not "fp64-метрики" in the same sense? No, _metric uses .double() for all.

I think C3 is CONTRADICTED. The code shows 15 _metric calls per doc, not 12.

Wait, actually, let me reconsider one more time. Is it possible that the base _metric calls are outside the per-doc loop? Let me look at the code structure:

```python
        _, z_full = _run_fwd(core, ids_use, n_pos=n_use)             # base
        ...
        for l in A_TRIO:
            _metric(acc["base"][l], z_full[:n_use], z_F, tg)
```

This is inside the per-doc loop (the `for di in ...` loop). So yes, 3 base _metric calls per doc.

OK so C3 is CONTRADICTED: 15, not 12.

Hmm, but actually, wait. Let me reconsider the possibility that the report is correct and I'm wrong. Let me count the _metric calls one more time by looking at the exact code:

```python
for l in A_TRIO:
    _metric(acc["base"][l], z_full[:n_use], z_F, tg)
```
A_TRIO = [3, 11, 23], so 3 iterations. 3 _metric calls.

```python
for l in A_TRIO:
    k = doc2fold[di]
    Wc = Wf[l][k]
    arms = {"chord": Wc,
            "null_rand": PM.distance_matched_null(Wc, Qrand[k]),
            "null_wrong": Wf[A_TRIO[(A_TRIO.index(l) + 1) % 3]][k]}
    for arm, Wmap in arms.items():
        got, _ = _run_fwd(core, ids_use, map_per_l={l: Wmap}, n_pos=n_use)
        _metric(acc[arm][l], got[l][:n_use], z_F, tg)
    got_o, _ = _run_fwd(core, ids_use, n_pos=n_use, oracle_per_l={
        l: st["h_F"][l][sl]})
    _metric(acc["oracle"][l], got_o[l][:n_use], z_F, tg)
```

For each l in A_TRIO (3 iterations):
- arms dict has 3 entries: chord, null_rand, null_wrong
- for arm in arms: 3 _metric calls
- oracle: 1 _metric call
- Total per l: 4 _metric calls

3 layers × 4 = 12 _metric calls.

Plus the 3 base _metric calls = 15 total.

So yes, 15 _metric calls per doc. C3 says 12. CONTRADICTED.

Hmm, but wait. Actually, I want to be really careful here. Let me re-read the report's claim one more time:

"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

And then the assembly: "13×1.5 + 16×0.27 + 12×0.26 ≈ 19.5 + 4.3 + 3.1 ≈ 27 s/док"

Hmm, 12×0.26 = 3.12. And 13×1.5 = 19.5. 16×0.27 = 4.32. Total = 26.94 ≈ 27.

If it were 15 metrics: 15×0.26 = 3.9. Total = 19.5 + 4.32 + 3.9 = 27.72 ≈ 28.

So the assembly is slightly off but not dramatically. The key issue is the count of 12 vs 15.

Actually, hold on. I just realized something. Let me re-read the report more carefully. The report says:

"- **13 форвардов**: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12."
"- **16 full-матмультов** [n,1024]@[1024,248320], n≈60: 13 z (по одному в каждом _run_fwd: hs24@E_Q_Gᵀ) + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1: h_Q[24]@E_Q_Gᵀ, ≤64 строк)."
"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

So the report claims 12 fp64 metrics. But the code shows 15. This is a clear contradiction.

Wait, unless... the report is counting only the non-base metrics? 3 layers × 4 (3 arms + 1 oracle) = 12. And the base metrics (3) are not counted? But the report says "12 fp64-метрик (_metric)" which implies all _metric calls. And the assembly uses 12×0.26.

Hmm, but actually, maybe the report is correct in a different way. Let me think about what "12 fp64-метрик" could mean. If we count per (layer, arm) pairs:
- base: 3 layers × 1 = 3
- chord: 3 layers × 1 = 3
- null_rand: 3 layers × 1 = 3
- null_wrong: 3 layers × 1 = 3
- oracle: 3 layers × 1 = 3
Total: 15.

Or maybe the report is counting per layer: 3 layers × 5 arms = 15. No.

Or maybe the report is counting 12 = 3 layers × 4 arms (excluding base)? That would be 12, but then the base metrics are missing.

I think the most likely explanation is that the report forgot to count the 3 base _metric calls. The correct count is 15.

So C3: CONTRADICTED. The code shows 15 _metric calls per doc (3 base + 12 arm/oracle), not 12.

Actually, wait. I need to reconsider. Let me re-read the claim C3 one more time: "На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist)."

Hmm, is it possible that the report is counting the number of _metric calls that involve fp64 computation? All _metric calls use .double(), so all 15 are fp64. No.

OK, I'm confident: C3 is CONTRADICTED. The correct count is 15.

But wait, this affects C7 as well. Let me check C7.

C7: "Замеры (локально 12-core, load≈13): metric fp64 [60,248320]: 1t=0.469s, 2t=0.290s, 6t=0.255s; matmul fp32 [60,1024]@[1024,248320]: 1t=0.401s, 2t=0.270s, 6t=0.268s; t_1doc=1.50s (preflight, 12t). Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док."

The measurements match the evidence:
- metric: 1t=0.469, 2t=0.290, 6t=0.255 ✓
- matmul: 1t=0.401, 2t=0.270, 6t=0.268 ✓
- t_1doc=1.50s ✓

The assembly: 13×1.5 + 16×0.27 + 12×0.26 = 19.5 + 4.32 + 3.12 = 26.94 ≈ 27.

But if the correct metric count is 15 (not 12), then the assembly should be 13×1.5 + 16×0.27 + 15×0.26 = 19.5 + 4.32 + 3.9 = 27.72 ≈ 28.

So the assembly number is slightly off due to the wrong metric count. But the measurements themselves are correct.

Hmm, but wait. The claim C7 says "Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док". The arithmetic: 13×1.5 = 19.5, 16×0.27 = 4.32, 12×0.26 = 3.12. Sum = 26.94 ≈ 27. The arithmetic is correct given the inputs. But the input "12" is wrong (should be 15).

So C7 is PARTIAL: the measurements are correct, but the assembly uses the wrong metric count (12 instead of 15), giving 27 instead of ~28.

Actually, wait. Let me reconsider. The report says "13×1.5 + 16×0.27 + 12×0.26 ≈ 19.5 + 4.3 + 3.1 ≈ 27 s/док". Let me check: 19.5 + 4.3 + 3.1 = 26.9 ≈ 27. The arithmetic is correct. But the "12" should be "15", giving 19.5 + 4.3 + 3.9 = 27.7 ≈ 28.

So the assembly is slightly off. But the direction is correct.

Hmm, but actually, I realize I should double-check my count of 15. Let me look at the code one more time.

Actually, I just realized something. The report says "12 fp64-метрик" and the assembly uses "12×0.26". But maybe the report is counting the number of _metric calls that are NOT base? Let me re-read:

"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

No, it says "12 fp64-метрик (_metric)" which implies all _metric calls. And the code shows 15.

OK, I'm going to go with C3: CONTRADICTED (15, not 12).

And C7: PARTIAL (measurements correct, but assembly uses wrong metric count).

Actually, wait. Let me reconsider C7 more carefully. The claim C7 says "Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док". The arithmetic 13×1.5 + 16×0.27 + 12×0.26 = 19.5 + 4.32 + 3.12 = 26.94 ≈ 27 is correct. But the "12" is wrong. So the claim as stated has correct arithmetic but wrong input. I'll mark it PARTIAL.

Hmm, but actually, the claim C7 is about the measurements and the assembly. The measurements are correct. The assembly arithmetic is correct given the inputs. But the inputs are wrong (12 instead of 15). So the final number (27) is wrong (should be ~28). I'll mark it PARTIAL.

Wait, but actually, I need to reconsider. Is the difference between 27 and 28 significant? The report says "≈ 27 s/док". If the correct number is 28, then "≈ 27" is still roughly correct. But the count of 12 is definitely wrong.

OK, let me move on.

C4: "GDN-fallback векторизован: Python-цикл идёт ПО ЧАНКАМ (T=64, chunk=64 ⇒ 1 итерация), не по позициям; causal_conv1d_fn = один F.conv1d; внутри чанка цикл по 64 индексам с small-матмультами ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард."

Evidence: The GDN fallback code shows:
- `causal_conv1d_fn` uses `F.conv1d` — one call. ✓
- `torch_chunk_gated_delta_rule` has a loop `for i in range(0, total_sequence_length // chunk_size)` — this is the chunk loop. With T=64 and chunk_size=64, total_sequence_length = 64 + pad_size. pad_size = (64 - 64 % 64) % 64 = 0. So total_sequence_length = 64. Loop: range(0, 64 // 64) = range(0, 1) = 1 iteration. ✓
- Inside the chunk loop, there's no loop over 64 indices. Wait, let me re-read.

Actually, looking at the code:
```python
for i in range(0, total_sequence_length // chunk_size):
    q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
    attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
    v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
    v_new = v_i - v_prime
    attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
    core_attn_out[:, :, i] = attn_inter + attn @ v_new
    last_recurrent_state = (...)
```

This is the chunk loop. With T=64, chunk=64, there's 1 iteration. Inside this loop, there are several matmuls:
- `q_i @ k_i.transpose(-1, -2)` — [B,H,64,D] @ [B,H,D,64] = [B,H,64,64]
- `(k_cumdecay[:, :, i]) @ last_recurrent_state` — [B,H,64,D] @ [B,H,D,V] = [B,H,64,V]
- `(q_i * ...) @ last_recurrent_state` — [B,H,64,D] @ [B,H,D,V] = [B,H,64,V]
- `attn @ v_new` — [B,H,64,64] @ [B,H,64,V] = [B,H,64,V]
- `(k_i * ...).transpose(-1, -2) @ v_new` — [B,H,D,64] @ [B,H,64,V] = [B,H,D,V]

So about 5 matmuls per chunk iteration. With 1 iteration, that's 5 matmuls per GDN layer.

But the claim says "внутри чанка цикл по 64 индексам с small-матмультами ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард".

Wait, where is the "цикл по 64 индексам"? Let me re-read the code.

Oh, I see. There's another loop:
```python
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
```

This is a loop over `range(1, chunk_size)` = range(1, 64) = 63 iterations. Inside this loop, there are operations like `row.unsqueeze(-1) * sub` and `.sum(-2)`, which are element-wise operations, not matmuls. Wait, `row.unsqueeze(-1) * sub` is [B,H,i,1] * [B,H,i,i] = [B,H,i,i], and `.sum(-2)` is [B,H,i]. These are element-wise, not matmuls.

Hmm, but the claim says "цикл по 64 индексам с small-матмультами". Let me re-read the claim:

"внутри чанка цикл по 64 индексам с small-матмультами ([B,H,i,i]×[B,H,i,D]) ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард"

Wait, the claim says the loop is over 64 indices with small matmuls [B,H,i,i]×[B,H,i,D]. But looking at the code, the loop `for i in range(1, chunk_size)` does element-wise operations, not matmuls. The shapes mentioned [B,H,i,i]×[B,H,i,D] don't match the code.

Actually, let me re-read the code more carefully:

```python
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
```

`row` is [B,H,i], `sub` is [B,H,i,i]. `row.unsqueeze(-1)` is [B,H,i,1]. `row.unsqueeze(-1) * sub` is [B,H,i,i]. `.sum(-2)` is [B,H,i]. So this is element-wise multiplication and sum, not a matmul.

So the claim about "small-матмультами" inside the chunk loop is not supported by the code. The loop does element-wise operations, not matmuls.

But wait, the claim says "≈18×64 ≈ 1152 small-матмультов на форвард". 18 layers × 64 = 1152. But the code shows 63 iterations of element-wise operations per chunk, not 64 matmuls.

Hmm, but actually, maybe the claim is referring to a different part of the code. Let me re-read the claim:

"внутри чанка цикл по 64 индексам с small-матмультами ([B,H,i,i]×[B,H,i,D]) ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард"

The shapes [B,H,i,i]×[B,H,i,D] suggest a matmul between [B,H,i,i] and [B,H,i,D]. But I don't see this in the code. The code has element-wise operations.

Wait, maybe the claim is referring to the `attn @ v_new` operation? `attn` is [B,H,64,64] and `v_new` is [B,H,64,V]. That's a matmul, but it's not inside the `for i in range(1, chunk_size)` loop.

Or maybe the claim is referring to the `q_i @ k_i.transpose(-1, -2)` operation? That's [B,H,64,D] @ [B,H,D,64] = [B,H,64,64]. But that's inside the chunk loop, not inside the `for i in range(1, chunk_size)` loop.

I think the claim about "1152 small-матмультов" is not supported by the code. The code shows:
- 1 chunk loop iteration (with T=64, chunk=64)
- Inside the chunk loop: ~5 matmuls
- A `for i in range(1, chunk_size)` loop with 63 iterations of element-wise operations

So the claim about "1152 small-матмультов" seems wrong. The actual number of matmuls per GDN layer forward is much smaller.

But wait, the claim says "≈18×64 ≈ 1152 small-матмультов на форвард". Maybe the claim is counting the element-wise operations

---
DRIVER_DONE
