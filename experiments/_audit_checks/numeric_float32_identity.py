#!/usr/bin/env python3
"""Числовая модель float32 vs float64: тождество KL(p‖uniform) = logV − H.

Восстановленный замер (DM_R4_TZ14 MAJOR 1: числа 1.64e-03/1.27e-04/−7.8e-16 в TZ §14
не имели источника; лог упавшего float32-прогона даёт 2.07e-03 на uniform-гейте).
Синтетические логи́ты, фиксированный seed, без стора. Три пути:
  A — production-путь (log_softmax → exp, как в kl_fq/field_metrics);
  B — raw-softmax (exp(z−zmax)/Σexp) + log(p) — независимая формула;
  C — ручной numpy float64 счётчик (эталон).
Выход: лог + print.
"""
import math
import time

import numpy as np
import torch

LOG = 'logs/E16s/numeric_float32_identity_r1.log'
V = 248320          # словарь модели (из стора sb2_store_b4: E_F.shape[0])
N = 8              # позиций
SEED = 20261207


def main():
    lines = []

    def out(msg):
        print(msg, flush=True)
        lines.append(msg)

    out(f"numeric_float32_identity r1 | V={V} N={N} seed={SEED} | {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    g = torch.Generator().manual_seed(SEED)
    z32 = torch.randn(N, V, generator=g)            # float32-логи́ты
    z64 = z32.double()                              # те же значения в float64
    logV = math.log(V)

    for name, z in (('float32', z32), ('float64', z64)):
        # A — production-путь
        lf = torch.log_softmax(z, -1)
        pe = lf.exp()
        dev_gate = ((pe * (lf + logV)).sum(1) - (logV + (pe * lf).sum(1))).abs().max()
        sum_p = (pe.sum(1) - 1.0).abs().max()
        # B — raw-softmax, независимая формула
        zm = z.max(-1, keepdim=True).values
        er = torch.exp(z - zm)
        pr = er / er.sum(-1, keepdim=True)
        klB = (pr * (pr.log() + logV)).sum(1)
        hB = -(pr * pr.log()).sum(1)
        devB = (klB - (logV - hB)).abs().max()
        out(f"[{name}] A: max|Σp − 1| = {sum_p.item():.3e} | max|гейт (pe·(lf+logV) − (logV + pe·lf))| = {dev_gate.item():.3e}")
        out(f"[{name}] B: max|KL(p‖uniform) − (logV − H)| (raw-softmax) = {devB.item():.3e}")

    # C — ручной numpy float64 счётчик (эталон) на тех же z
    zc = z64.numpy()
    pc = np.exp(zc - zc.max(axis=1, keepdims=True))
    pc /= pc.sum(axis=1, keepdims=True)
    klC = np.sum(pc * (np.log(pc) + math.log(V)), axis=1)
    hC = -np.sum(pc * np.log(pc), axis=1)
    devC = np.abs(klC - (math.log(V) - hC))
    out(f"[float64] C: max|KL(p‖uniform) − (logV − H)| (ручной numpy) = {devC.max():.3e}")

    # свёрка A(float64) vs C: два независимых пути должны совпасть в пределах float64-редукции
    lf64 = torch.log_softmax(z64, -1)
    pe64 = lf64.exp()
    klA64 = (pe64 * (lf64 + logV)).sum(1).numpy()
    out(f"[float64] A vs C: max|ΔKL| = {np.abs(klA64 - klC).max():.3e}")

    out("NUMERIC_FLOAT32_IDENTITY_DONE")
    with open(LOG, 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
