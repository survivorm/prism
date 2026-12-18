"""Null-surrogate generators for time series u [T, D] (TZ T4.1-2 §2.1 D2, §2.3).

Source: docs/TZ_T4_1_2_arch.md r2. Primary null = Fourier phase
randomization preserving the periodogram S_x of the ORIGINAL document
(content-matched filter-generic null: whatever the linear filter MA produces
mechanically from an input with THIS spectrum). Secondary nulls = block
bootstrap and AR(p), sufficient as nulls (TZ §2.3: choice of parameters lives
in the experiment script).

All functions are pure numpy (no torch — light bundle), deterministic by
their own stream, no global seed: tape = np.random.default_rng(seed), the
caller composes seed per the schedule (surrogate b of doc d draws from
default_rng(BASE + d * N_SURR + b), precedent: prism/permutation.py::generate_null,
commit a6ee079).
"""
from __future__ import annotations

import numpy as np

__all__ = ["fourier_surrogate", "block_bootstrap", "ar_surrogate"]


def fourier_surrogate(u: np.ndarray, seed: int) -> np.ndarray:
    """Phase-randomized surrogate preserving |U(omega)|^2 EXACTLY.

    u: [T, D] float (any dtype, cast to float64). rfft along the time axis
    (axis 0). Amplitudes |U| are copied unchanged; phases of bins
    1..T//2-1 are replaced by Uniform[0, 2*pi) draws from the tape
    default_rng(seed). Bin 0 (DC) and bin T//2 (Nyquist) are REAL by
    Hermitian symmetry: their "phase" is a sign and is KEPT (DC preserved
    as-is per TZ r2 — mutation pair checks that randomizing DC changes the
    output, prism/invariants.py::INVARIANTS fourier_surrogate_mut).
    Output: irfft back to [T, D] float64, real.

    Known-answer (fixed BEFORE data, TZ r2 §2.1 D2): max RELATIVE deviation
    of |U(omega)|^2 between input and surrogate < 1e-12 (amplitudes are
    copied, so the deviation is 0 up to fp); surrogate != input
    (phases shuffled); DC row-preservation.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError(f"u must be [T, D], got shape {u.shape}")
    T, D = u.shape
    U = np.fft.rfft(u, axis=0)                 # [T//2 + 1, D] complex
    rng = np.random.default_rng(seed)
    S = U.copy()
    n_inner = T // 2 - 1                        # bins 1..T//2-1 (excl. DC, Nyquist)
    if n_inner > 0:
        # one tape draw per (bin, column): [n_inner, D] uniform phases
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_inner, D))
        amps = np.abs(U[1:1 + n_inner])         # preserved amplitudes
        S[1:1 + n_inner] = amps * np.exp(1j * phases)
    # DC (bin 0) and Nyquist (bin T//2, present when T even) untouched = real, sign kept
    out = np.fft.irfft(S, n=T, axis=0)          # [T, D] real
    return out


def block_bootstrap(u: np.ndarray, block_len: int, seed: int) -> np.ndarray:
    """Block bootstrap of [T, D]: n_blocks pieces of length block_len drawn
    (with replacement) from the series itself, starts uniform in
    [0, T - block_len] from the tape default_rng(seed); concatenation is
    TRUNCATED to T rows (choice documented per TZ r2 §2.3 — truncation, not
    wrap, so no artificial seam correlation at the boundary).

    Known-answer: deterministic per seed (two calls with the same seed are
    bit-identical; different seeds differ).
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError(f"u must be [T, D], got shape {u.shape}")
    T, D = u.shape
    if not (1 <= block_len <= T):
        raise ValueError(f"block_len must be in [1, {T}], got {block_len}")
    rng = np.random.default_rng(seed)
    n_blocks = -(-T // block_len)               # ceil(T / block_len)
    starts = rng.integers(0, T - block_len + 1, size=n_blocks)
    out = np.empty((T, D), dtype=np.float64)
    pos = 0
    for st in starts:
        take = min(block_len, T - pos)
        out[pos:pos + take] = u[st:st + take]
        pos += take
        if pos >= T:
            break
    return out


def ar_surrogate(u: np.ndarray, p_order: int, seed: int) -> np.ndarray:
    """AR(p) process fitted per column (Yule-Walker on the column
    autocorrelations along the time axis), T fresh samples generated from
    innovations ~ Normal(0, sigma_innov) drawn from the tape
    default_rng(seed). Univariate-per-dimension fit (columns independent) —
    sufficient as a secondary null (TZ r2 §2.3: «качество — достаточно для
    null», not for publishing formulas).

    sigma_innov^2 = r_0 - phi·r(1..p), floored at 0 (fit can be slightly
    super-stable numerically). Initialization: first p samples = 0.

    Known-answer (TZ r2 §2.3): on synthetic AR(1) input x[t] = phi*x[t-1] +
    eps with known phi, the fitted coefficient recovers phi within MC error.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError(f"u must be [T, D], got shape {u.shape}")
    T, D = u.shape
    if not (1 <= p_order < T):
        raise ValueError(f"p_order must be in [1, {T - 1}], got {p_order}")
    rng = np.random.default_rng(seed)
    out = np.zeros((T, D), dtype=np.float64)
    for j in range(D):
        x = u[:, j]
        r0 = float(x @ x) / T
        r = np.array([float(x[:-k] @ x[k:]) / T for k in range(1, p_order + 1)])
        if r0 <= 0.0:                            # constant/zero column: stay zero
            continue
        # Yule-Walker Toeplitz system R1 phi = r (standard form).
        R1 = np.empty((p_order, p_order))
        for i in range(p_order):
            for k in range(p_order):
                lag = abs(i - k)
                R1[i, k] = r0 if lag == 0 else r[lag - 1]
        phi = np.linalg.solve(R1, r)
        sigma2 = max(0.0, r0 - float(phi @ r))
        innov = rng.normal(0.0, np.sqrt(sigma2), size=T) if sigma2 > 0 else np.zeros(T)
        for t in range(p_order, T):
            out[t, j] = float(np.dot(phi, out[t - p_order:t, j][::-1])) + innov[t]
    return out
