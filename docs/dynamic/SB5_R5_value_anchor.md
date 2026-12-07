# SB5 r5 (T4 full-GPU) — value-anchor device-расхождение

## Finding
S1_PREFLIGHT падает на T4 (GPU) на value-anchor + head-sanity, хотя модель fp32 на обеих платформах.

**Числа (артефакт v8, machine_sha=bb49d9f6, T4):**
| Метрика | CPU (локальный preflight) | GPU (T4, v8) | Ratio |
|---------|---------------------------|--------------|-------|
| value-anchor l=3 rms(hook−store) | 1.09e-5 | 1.948e-3 | ~178× |
| value-anchor l=11 | 1.41e-5 | 2.771e-3 | ~196× |
| value-anchor l=23 | 6.64e-5 | 1.337e-2 | ~201× |
| zrel (head-сборка ‖z_base−h_Q[24]·E_Qᵀ‖/‖·‖) | 1.72e-4 | 2.349e-2 | ~136× |
| g1 (forward-vs-forward) | 0.0 | 0.0 | 1× (детерминизм OK) |

Порог value-anchor: `v < neigh/3`, где `neigh = rms(h_Q[3]−h_Q[4]) = 3.465e-2` ⇒ порог 1.155e-2.
На GPU не проходит только l=23 (1.337e-2 > 1.155e-2); l=3/11/4/12/20 проходят.
zrel на GPU 2.349e-2 > 1e-2 (порог head-sanity) — не проходит.

## Триаж причины (что исключено)
1. **НЕ dtype модели.** M-5 assert (`{p.dtype}=={float32}`) на T4 зелёный:
   `_load_causal: исходный dtype={'torch.float32'} → после .float()={'torch.float32'} (DEV=cuda)`.
   Модель загружается в fp32 (kwarg `dtype=torch.float32` уважается на T4, transformers 5.20.2).
2. **НЕ BF16-исходник.** Чекпоинт Qwen3.5-0.8B — 452 BF16 + 36 F32 тензора (замер 07.12), но
   `from_pretrained(dtype=float32)` кастит BF16→fp32 на обеих платформах ⇒ модель fp32-cast-BF16
   одинаково на CPU и GPU.
3. **НЕ reduced-precision matmul (TF32/BF16).** `torch.set_float32_matmul_precision('high')`
   (дефолт) + `allow_tf32=False`. На CPU диагностика: `fp32_matmul_precision=high`. T4 (Turing)
   не поддерживает TF32 вообще.
4. **НЕ недетерминизм.** g1 (два идентичных форварда) = 0.0 на T4 (детерминизм OK).

## Оставшаяся гипотеза
Расхождение в **precision fp32-matmul (BLAS-алгоритм)**: cuBLAS (T4) vs MKL/oneDNN (CPU) используют
разные алгоритмы fp32-GEMM (3-pass FMA vs 1-pass FMA, order reductions), что даёт ~1e-3 относительной
разницы, амплифицированной по 24 слоям до ~2.3e-2 (zrel) / ~1.3e-2 (value-anchor l=23).
Модель fp32-cast-BF16 (precision весов ~BF16) делает эту разницу видимой: на true-fp32 весах
BLAS-разница была бы внутри шума.

**Статус: причина НЕ установлена окончательно** (rule 11: не утверждаем без замера). Диагностика
v9 (machine_sha=9343bbea) публикует `matmul_precision` на T4 для подтверждения п.3.

## Последствие для r5
S1_PREFLIGHT — гейт (RC=2, STOP). T4 full-GPU **не проходит preflight** ⇒ r5-прогон (512 доков на GPU)
**не возможен** в текущей конфигурации. Это не баг обвязки, а реальное device-расхождение, которое
preflight-гейт спроектирован ловить (TZ §8c.6 S1).

## Варианты (решение — за оператором)
- **A. Признать device-расхождение результатом.** Вердикт r5: «T4 не эквивалентен CPU (value-anchor
  ~100–200×, zrel 2.3e-2 vs 1.7e-4); T4 full-GPU для SB5 не годится». Честный negative-result.
- **B. Сменить устройство** (A100/TPU с предсказуемым fp32-GEMM) — но это новая ревизия машины.
- **C. Пусть preflight не будет гейтом на GPU** (только диагностика) — но это ослабление пре-рега,
  против TZ §8c.6.
- **D. Принудительный fp32-GEMM на T4** (cuBLAS workspace / `torch.backends.cuda.preferred_blas`)
  — эксперимент, не гарантирует совпадения с CPU.

## Провенанс
- v6 (machine_sha=01efd91f): S1_PREFLIGHT_RC=2 (value_anchor=False, zrel=False) — первый сигнал.
- v8 (machine_sha=bb49d9f6): + M-5 dtype-assert (зелёный) + `.float()` (no-op) — исключён dtype.
- v9 (machine_sha=9343bbea): + диагностика matmul_precision на T4.
- Локальный preflight (CPU): value_anchor=True, zrel=1.72e-4 (базовая линия).
