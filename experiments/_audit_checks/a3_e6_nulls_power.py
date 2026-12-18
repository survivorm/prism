#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED A3 — E-6: три нуля + численный критерий мощности.

TZ: docs/dynamic/TZ_STRAYED_A3.md. Runbook: docs/dynamic/STRAYED_RUNBOOK.md (A3).

Что делает (CPU, ТОЛЬКО форварды — без Якобианов):
  (i)  Procrustes/cos h_L↔h_S по 11 парам слоёв (voc-пространство — своя
       проекционная геометрия моста; векторная пара → cos; ортогональная
       Procrustes для пары векторов тривиальна):
       c(s,l) = cos(E_L h_L, E_S h_S),  h — hidden финальной позиции.
       Bootstrap (юнит=сэмпл, B=2000, seed 0): CI c̄_l + 55 попарных
       разностей; power_count = пар с CI вне 0; null_informative ⟺ ≥2.
  (ii) Первопорядковый KL(δ) vs фактический (новый прогон, per-сэмпл,
       финальные логиты обеих моделей, тот же вход):
       δ = z_L − z_S; KL_actual = Σ p_L(log p_L − log p_S);
       KL_first = ½ δᵀ (diag(p_L) − p_L p_Lᵀ) δ (Hessian KL по логитам).
       + Реанализ E-6-артефакта: ρ_l = Spearman(gap_l, kl_final) по 11 парам
       (per-сэмпл, ОДИН прогон — спарены) + Fisher CI.
  (iii) ρ на sentinel-excluded (N=16): из E-6-артефакта; sentinel = пары с
       ВСЕМИ gap = 1.0; rho_excl = Spearman(kl_lens_means_excl,
       gap_means_excl) + Fisher CI (n=5).

Store не перепускается: results/exp6_kl_baseline.json — только чтение
(repro-источник для (ii)/(iii)); новый прогон — только форварды.

Сэмплы: load_calibration_data(4B, max_length=64, min_length=32, n_samples=16)
— пина для этих параметров НЕТ (data/calib_pins) → сэмплы ≠ сэмплам E-6-прогона;
per-сэмпл контрасты не пересекают прогоны (TZ §0/§5).

Запуск: .venv/bin/python experiments/_audit_checks/a3_e6_nulls_power.py [--smoke]
  (только через ./run_one.sh + trackio, TZ §3: ~15–25 мин)
Артефакт: results/e6_nulls_power.json (machine e6_nulls_power r4).
Сводка:   docs/dynamic/STRAYED_A3_RESULT.md (маркер A3_DONE).

Ревизия r2 (2026-11-29): фикс crash r1 — np.diag(p_L) при V=248320 → 459 GiB
(ArrayMemoryError); закрытая форма p_L·d² − (p_L·d)² + self-test (c2) на V=4000.
Числовые ветки r1 не были взяты (crash до артефакта) — правка допустима.
Ревизия r3 (2026-11-29): started_at = t0 (старт main); r2 снимал его в момент
построения dict (конец main) → совпадал с finished_at, противоречие с
trackio-источником (старт 06:33:03). Числа бит-идентичны r2 (disk-реанализ +
те же форварды-входы; пин wiki fp d2ef428e).
Ревизия r4 (2026-11-29): перепуск после MAJOR-1 артефакт-ревью — в r3 скрипт
был правлен СРЕДИ прогона (NIT-3-нота в шаблоне сводки, mtime 06:50:38 при
старте 06:49:20) → trackio script_sha (69e69373) != on-disk (d5d8701d),
продюсер-версия не пинится (AGENTS п.7/п.10). r4 — финальная версия скрипта,
запущенная до любой правки; числа бит-идентичны r2/r3 (детерминированный
стрим).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'tools') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
if os.path.join(ROOT) not in sys.path:
    sys.path.insert(0, ROOT)

from artifact_io import dump_json_atomic  # noqa: E402

E6_STORE = os.path.join(ROOT, 'results', 'exp6_kl_baseline.json')
OUT = os.path.join(ROOT, 'results', 'e6_nulls_power.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_A3_RESULT.md')

MACHINE = "e6_nulls_power"
MACHINE_SUBREV = "r4"  # r4: перепуск для чистого провенанса (r3: скрипт правили среди прогона → trackio script_sha != on-disk, MAJOR-1 ревью; r1 — crash 459 GiB; r2 — closed-form; r3 — started_at=t0). Числа бит-идентичны r2/r3 (детерминированный стрим wiki pool_fp d2ef428e)
N_SAMPLES = 16
B_BOOT = 2000
BOOT_SEED = 0
MAX_LEN = 64
MIN_LEN = 32
LARGE_MODEL = "/data/Qwen/Qwen3.5-4B"
SMALL_MODEL = "Qwen/Qwen3.5-0.8B"


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def _git_commit():
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return None


def layer_pairs(n_large=32, n_small=24):
    """uniform_layer_mapping + step=len//10 — ровно как в E-6 (11 пар)."""
    mapping = {}
    for i in range(n_large):
        mapping[i] = round(i * (n_small - 1) / (n_large - 1))
    step = max(1, len(mapping) // 10)
    return [f"{lL}->{lS}" for lL, lS in list(mapping.items())[::step]]


def fisher_ci(rho, n):
    """95 % CI по Фишеру для Spearman/Pearson ρ."""
    if rho is None or n < 4:
        return None
    import math
    z = math.atanh(max(-0.999999, min(0.999999, rho)))
    se = 1.0 / math.sqrt(n - 3)
    lo = math.tanh(z - 1.96 * se)
    hi = math.tanh(z + 1.96 * se)
    return [lo, hi]


# ---------------- self-test ----------------

def selftest():
    """Формулы на синтетике (без моделей)."""
    st = {}
    rng = np.random.default_rng(7)
    V, DL, DS = 300, 40, 20
    n = 12
    E_L = rng.standard_normal((V, DL))
    E_S = rng.standard_normal((V, DS))
    hL = rng.standard_normal((n, DL))
    hS = rng.standard_normal((n, DS))
    # (a) cos через M/G == прямой cos(E_L h_L, E_S h_S)
    M = E_L.T @ E_S
    G_LL = E_L.T @ E_L
    G_SS = E_S.T @ E_S
    # hL @ M @ hS.T = n×n матрица ВСЕХ попарных cos-числителей;
    # нужны только диагональные (сэмпл против себя)
    num = np.diag(hL @ M @ hS.T)
    den = np.sqrt((hL @ G_LL * hL).sum(1) * (hS @ G_SS * hS).sum(1))
    c_indirect = num / den
    rL = hL @ E_L.T
    rS = hS @ E_S.T
    c_direct = (rL * rS).sum(1) / (
        np.linalg.norm(rL, axis=1) * np.linalg.norm(rS, axis=1))
    st['cos_indirect_eq_direct'] = bool(np.max(np.abs(c_indirect - c_direct)) < 1e-9)
    # (b) KL_first: Hessian KL по логитам = diag(p) − ppᵀ; численный Hessian
    Vq = 14
    zL = rng.standard_normal(Vq) * 0.3
    pL = np.exp(zL - zL.max())
    pL /= pL.sum()
    F = np.diag(pL) - np.outer(pL, pL)
    hstep = 1e-4
    numH = np.zeros((Vq, Vq))
    for i in range(Vq):
        for j in range(Vq):
            zpp = zL.copy()
            zpp[i] += hstep
            zpp[j] += hstep
            zpm = zL.copy()
            zpm[i] += hstep
            zpm[j] -= hstep
            zmp = zL.copy()
            zmp[i] -= hstep
            zmp[j] += hstep
            zmm = zL.copy()
            zmm[i] -= hstep
            zmm[j] -= hstep
            numH[i, j] = (kl(pL, softmax(zpp)) - kl(pL, softmax(zpm))
                          - kl(pL, softmax(zmp)) + kl(pL, softmax(zmm))) / (4 * hstep ** 2)
    st['kl_first_hessian'] = bool(np.max(np.abs(numH - F)) < 1e-5)
    # (c) малый δ: KL_actual/KL_first → 1
    ok_ratio = True
    for scale in (1e-3, 1e-2, 0.05):
        d = rng.standard_normal(Vq) * scale
        zS = zL + d
        pS = softmax(zS)
        kla = kl(pL, pS)
        klfi = 0.5 * d @ (np.diag(pL) - np.outer(pL, pL)) @ d
        if not (0.8 < kla / max(klfi, 1e-30) < 1.25):
            ok_ratio = False
    st['kl_first_small_delta'] = bool(ok_ratio)
    # (c2) closed-form dᵀ(diag(p)−ppᵀ)d = p·d² − (p·d)² — сверка с явной
    # матрицей на большом V (ловит регрессии вида np.diag(p) при реальном V)
    Vb = 4000
    pb = softmax(rng.standard_normal(Vb) * 0.1)
    db = rng.standard_normal(Vb) * 0.01
    explicit = 0.5 * db @ ((np.diag(pb) - np.outer(pb, pb)) @ db)
    closed = 0.5 * (float(np.dot(pb, db * db)) - float(np.dot(pb, db)) ** 2)
    st['kl_first_closed_form'] = bool(abs(explicit - closed) < 1e-12 + 1e-10 * abs(explicit))
    # (d) bootstrap-детерминизм при seed 0
    X = rng.standard_normal((16, 5))
    b1 = boot_diff_ci(X, 0, 4, B_BOOT=50, seed=BOOT_SEED)
    b2 = boot_diff_ci(X, 0, 4, B_BOOT=50, seed=BOOT_SEED)
    st['bootstrap_deterministic'] = bool(b1 == b2)
    st['ok'] = bool(all(st.values()))
    return st


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def kl(p, q):
    return float(np.sum(p * (np.log(p + 1e-300) - np.log(q + 1e-300))))


def boot_diff_ci(C, a, b, B_BOOT, seed):
    """CI попарной разности c̄_a − c̄_b (парный bootstrap по строкам)."""
    rng = np.random.default_rng(seed)
    n = C.shape[0]
    diffs = np.empty(B_BOOT)
    for bb in range(B_BOOT):
        idx = rng.integers(0, n, n)
        diffs[bb] = C[idx, a].mean() - C[idx, b].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [float(lo), float(hi)]


# ---------------- forward phase ----------------

def forward_phase():
    """16 сэмплов × (0.8B → 4B): h финальной позиции по нужным слоям + финальные
    логиты. Порядок: сначала 0.8B (малая модель), del, потом 4B — пик памяти
    ~19G (модели + numpy-копии E)."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM
    from prism.model.calibration import (
        extract_embeddings, load_calibration_data)

    print(f'[A3] loading calibration samples (N={N_SAMPLES})...', flush=True)
    samples = load_calibration_data(
        LARGE_MODEL, max_length=MAX_LEN, min_length=MIN_LEN,
        n_samples=N_SAMPLES)
    pairs = layer_pairs()
    lL = [int(p.split('->')[0]) for p in pairs]
    lS = [int(p.split('->')[1]) for p in pairs]
    assert pairs == [
        '0->0', '3->2', '6->4', '9->7', '12->9', '15->11', '18->13',
        '21->16', '24->18', '27->20', '30->22'], f'пары != E-6: {pairs}'

    def run_model(path, need_layers, label):
        t0 = time.time()
        m = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32, attn_implementation='eager')
        m.eval()
        # E = view на веса embed_tokens (f32, без копии); после del m живёт
        # только этот кусок (~1.5G/0.6G), не вся модель
        E = extract_embeddings(m).numpy().astype(np.float32, copy=False)
        hs = {li: [] for li in need_layers}
        zs = []
        for s, sample in enumerate(samples):
            ids = sample['input_ids'].to('cpu')
            attn = sample['attention_mask'].to('cpu')
            with torch.no_grad():
                out = m(input_ids=ids, attention_mask=attn,
                        output_hidden_states=True)
            z = out.logits[0, -1, :].numpy().astype(np.float64)
            zs.append(z)
            for li in need_layers:
                h = out.hidden_states[li + 1][0, -1, :].numpy().astype(
                    np.float64)
                hs[li].append(h)
        print(f'[A3] {label}: {time.time() - t0:.0f}s '
              f'(D={m.config.hidden_size}, layers={m.config.num_hidden_layers})',
              flush=True)
        del m
        gc.collect()
        return {li: np.stack(v) for li, v in hs.items()}, np.stack(zs), E

    print('[A3] forward 0.8B (S=64)...', flush=True)
    hsS, zS, ES = run_model(SMALL_MODEL, set(lS), '0.8B')
    print('[A3] forward 4B (S=64)...', flush=True)
    hsL, zL, EL = run_model(LARGE_MODEL, set(lL), '4B')
    return pairs, lL, lS, hsL, hsS, zL, zS, EL, ES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    # r3: started_at = реальный старт main (t0), а не момент построения dict
    # (r2: started_at снимался в конце main → совпадал с finished_at)
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0))

    st = selftest()
    print(f'[A3] self-test: {st["ok"]} {json.dumps(st, ensure_ascii=False)}',
          flush=True)
    if not st['ok']:
        print('[A3] SELF-TEST FAIL — STOP (формulas не валидированы)')
        return 3
    if a.smoke:
        return 0

    pairs, lL, lS, hsL, hsS, zL, zS, EL, ES = forward_phase()

    # ---------- (i) Procrustes/cos ----------
    M = (EL.T @ ES).astype(np.float64)      # (DL x DS)
    G_LL = (EL.T @ EL).astype(np.float64)   # (DL x DL)
    G_SS = (ES.T @ ES).astype(np.float64)   # (DS x DS)
    C = np.empty((N_SAMPLES, len(pairs)))
    for k, (ll, ls) in enumerate(zip(lL, lS)):
        hLk = hsL[ll]  # (16, DL)
        hSk = hsS[ls]  # (16, DS)
        num = np.diag(hLk @ M @ hSk.T)  # диагональ — сэмпл против себя
        den = np.sqrt((hLk @ G_LL * hLk).sum(1) * (hSk @ G_SS * hSk).sum(1))
        C[:, k] = num / den

    c_mean = C.mean(axis=0)
    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_means = np.empty((B_BOOT, len(pairs)))
    for bb in range(B_BOOT):
        idx = rng_boot.integers(0, N_SAMPLES, N_SAMPLES)
        boot_means[bb] = C[idx].mean(axis=0)
    ci_lo = np.percentile(boot_means, 2.5, axis=0)
    ci_hi = np.percentile(boot_means, 97.5, axis=0)

    pair_diffs = {}
    power_count = 0
    for ia in range(len(pairs)):
        for ib in range(ia + 1, len(pairs)):
            key = f'{pairs[ia]} vs {pairs[ib]}'
            lo, hi = boot_diff_ci(C, ia, ib, B_BOOT, BOOT_SEED)
            pair_diffs[key] = {
                'point': float(c_mean[ia] - c_mean[ib]),
                'ci95': [lo, hi],
                'excludes_0': bool(lo > 0 or hi < 0),
            }
            power_count += int(pair_diffs[key]['excludes_0'])
    null_informative = bool(power_count >= 2)

    # ---------- (ii) KL_first vs KL_actual (новый прогон) ----------
    pL = softmax(zL)
    pS = softmax(zS)
    d = zL - zS
    kl_actual = np.array([kl(pL[s], pS[s]) for s in range(N_SAMPLES)])
    # closed-form: dᵀ (diag(p_L) − p_L p_Lᵀ) d = p_L·d² − (p_L·d)² — БЕЗ
    # построения (V×V) матрицы (V = 248320 → np.diag = 459 GiB, crash r1)
    kl_first = np.array([
        0.5 * (float(np.dot(pL[s], d[s] * d[s]))
               - float(np.dot(pL[s], d[s])) ** 2)
        for s in range(N_SAMPLES)])
    d_norm = np.linalg.norm(d, axis=1)
    from scipy.stats import spearmanr
    rho_kl = float(spearmanr(kl_first, kl_actual).correlation)
    rho_kl_ci = fisher_ci(rho_kl, N_SAMPLES)

    # ---------- (ii-реанализ) + (iii) из E-6-артефакта ----------
    e6 = json.load(open(E6_STORE, encoding='utf-8'))
    e6_pairs = e6['layer_pairs']
    assert e6_pairs == pairs, f'layer_pairs E-6 != ожидаемые: {e6_pairs}'
    kl_final = np.array(e6['kl_final_per_sample'], float)
    gap_per = {p: np.array(e6['gap_per_layer'][p], float) for p in pairs}
    kl_len_mean = {p: float(np.mean(e6['kl_lens_per_layer'][p])) for p in pairs}
    gap_mean = {p: float(np.mean(gap_per[p])) for p in pairs}

    rho_l = {}
    for p in pairs:
        g = gap_per[p]
        if np.all(g == 1.0):
            rho_l[p] = {'rho': None, 'ci95': None, 'sentinel': True,
                        'note': 'undefined (gap constant)'}
            continue
        r = float(spearmanr(g, kl_final).correlation)
        rho_l[p] = {'rho': r, 'ci95': fisher_ci(r, len(g)), 'sentinel': False}

    sentinel_pairs = [p for p in pairs if np.all(gap_per[p] == 1.0)]
    excl = [p for p in pairs if p not in sentinel_pairs]
    kl_excl = [kl_len_mean[p] for p in excl]
    gap_excl = [gap_mean[p] for p in excl]
    r_excl = float(spearmanr(kl_excl, gap_excl).correlation)
    r_excl_ci = fisher_ci(r_excl, len(excl))

    # ---------- verdict ----------
    n_strong = sum(1 for p in rho_l.values()
                   if p['rho'] is not None and p['ci95'] is not None
                   and (p['ci95'][0] > 0 or p['ci95'][1] < 0))
    if null_informative:
        verdict = ('null_informative: Procrustes/cos h_L↔h_S разрешает '
                   f'профиль по слоям при N={N_SAMPLES} (power_count='
                   f'{power_count} пар с CI вне 0 из 55) — нуль (i) '
                   'информативен; послойная структура моста может опираться '
                   'на него')
    else:
        verdict = (f'no_power: CI всех {len(pair_diffs)} попарных разностей '
                   f'Procrustes/cos накрывают 0 (N={N_SAMPLES}, слои '
                   f'{[p.split(chr(61))[0] for p in pairs]}) — вывод 4 E-6 '
                   'снимается формулировкой «нет мощности при N=16 и слоях …»')

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-6 — три нуля с мощностью: (i) Procrustes/cos '
                       'h_L↔h_S по слоям + bootstrap-критерий мощности; '
                       '(ii) первопорядковый KL(δ) vs фактический + '
                       'ρ(мост, KL-final) из E-6-артефакта; (iii) ρ '
                       'sentinel-excluded N=16 с CI'),
        'params': {
            'large_model': LARGE_MODEL, 'small_model': SMALL_MODEL,
            'n_samples': N_SAMPLES, 'max_length': MAX_LEN,
            'min_length': MIN_LEN, 'K_bridge_store': 64,
            'layer_pairs': pairs,
            'bootstrap': {'unit': 'sample', 'B': B_BOOT, 'seed': BOOT_SEED,
                          'percentiles': [2.5, 97.5]},
            'note_samples': ('пина (wiki, 4B, n16, min32, max64) в '
                             'data/calib_pins НЕТ → сэмплы нового прогона '
                             '≠ сэмплам E-6-прогона; per-сэмпл контрасты '
                             'не пересекают прогоны'),
        },
        'self_test': st,
        'nulls': {
            'i_procrustes_cos': {
                'space': 'voc (E_L h_L vs E_S h_S; M=E_LᵀE_S, G_LL, G_SS)',
                'position': 'last (как в E-6)',
                'per_layer': {
                    p: {
                        'c_mean': float(c_mean[k]),
                        'ci95': [float(ci_lo[k]), float(ci_hi[k])],
                        'n': N_SAMPLES,
                    } for k, p in enumerate(pairs)
                },
                'pairwise_diffs': pair_diffs,
                'power_count': power_count,
                'n_pairs_total': len(pair_diffs),
                'null_informative': null_informative,
                'threshold': 'power_count >= 2 (runbook A3)',
            },
            'ii_kl_first_vs_actual': {
                'new_run': {
                    'per_sample': {
                        'd_norm': [float(v) for v in d_norm],
                        'kl_actual': [float(v) for v in kl_actual],
                        'kl_first': [float(v) for v in kl_first],
                    },
                    'rho_kl_first_vs_actual': rho_kl,
                    'rho_ci95_fisher': rho_kl_ci,
                    'n': N_SAMPLES,
                    'formulas': {
                        'delta': 'z_L(final) - z_S(final)',
                        'kl_actual': 'sum p_L (log p_L - log p_S)',
                        'kl_first': '0.5 * d @ (diag(p_L) - p_L p_Lᵀ) @ d',
                    },
                },
                'e6_reanalysis': {
                    'note': ('per-сэмпл gap_l и kl_final из ОДНОГО E-6-'
                             'прогона (спарены); rho_l = Spearman(gap_l, '
                             'kl_final), n=16'),
                    'per_layer': rho_l,
                    'n_layers_with_rho': sum(
                        1 for v in rho_l.values() if v['rho'] is not None),
                    'n_layers_significant_ci': n_strong,
                },
            },
            'iii_rho_sentinel_excluded': {
                'sentinel_pairs': sentinel_pairs,
                'excluded_pairs': excl,
                'n_excluded_points': len(excl),
                'kl_lens_means_excl': kl_excl,
                'gap_means_excl': gap_excl,
                'rho_excl': r_excl,
                'rho_excl_ci95_fisher': r_excl_ci,
            },
        },
        'verdict': {'summary': verdict, 'null_informative': null_informative},
        'provenance': {
            'e6_store': os.path.relpath(E6_STORE, ROOT),
            'e6_store_sha256': _sha256(E6_STORE),
            'script_path': os.path.relpath(os.path.abspath(__file__), ROOT),
            'script_sha256': _sha256(os.path.abspath(__file__)),
            'git_commit': _git_commit(),
            'device': 'cpu',
            'started_at': started_iso,
            'finished_at': None,
            'duration_s': None,
        },
    }
    res['provenance']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    res['provenance']['duration_s'] = round(time.time() - t0, 1)
    dump_json_atomic(res, OUT)
    write_summary(res, st, c_mean, ci_lo, ci_hi, pair_diffs, power_count,
                  null_informative, rho_kl, rho_kl_ci, rho_l, sentinel_pairs,
                  excl, r_excl, r_excl_ci, kl_actual, kl_first, d_norm,
                  t0)
    print(f'[A3] SAVED {OUT}')
    print(json.dumps({'null_informative': null_informative,
                      'power_count': power_count,
                      'rho_excl': r_excl, 'rho_excl_ci': r_excl_ci,
                      'rho_kl_first_vs_actual': rho_kl},
                     ensure_ascii=False, indent=1))
    print('A3_DONE', flush=True)
    return 0


def write_summary(res, st, c_mean, ci_lo, ci_hi, pair_diffs, power_count,
                  null_informative, rho_kl, rho_kl_ci, rho_l, sentinel_pairs,
                  excl, r_excl, r_excl_ci, kl_actual, kl_first, d_norm, t0):
    L = []
    L.append('# STRAYED A3 — результат (E-6: три нуля + мощность)')
    L.append('')
    L.append(f"Machine: **{MACHINE} {MACHINE_SUBREV}** — CPU, только форварды. "
             f"Артефакт: `results/e6_nulls_power.json`.")
    L.append('')
    L.append('## (i) Procrustes/cos h_L↔h_S по слоям (voc-пространство)')
    L.append('| пара | c̄ | CI95 |')
    L.append('|---|---|---|')
    for k, p in enumerate(res['params']['layer_pairs']):
        L.append(f'| {p} | {c_mean[k]:.4f} | [{ci_lo[k]:.4f}, '
                 f'{ci_hi[k]:.4f}] |')
    L.append('')
    L.append(f'**power_count = {power_count}** пар из {len(pair_diffs)} с CI '
             f'вне 0 (порог ≥2) → **null_informative = {null_informative}**')
    L.append('')
    L.append('## (ii) KL(δ): первопорядок vs фактический')
    L.append('')
    L.append('> Пометка (NIT-3 TZ): карточка говорит «первопорядковый KL(δ), '
             'предсказанный мостом» — в (ii)-новом моста НЕТ: это чистая '
             'логит-самопроверка KL_first vs KL_actual; вопрос «мост '
             'предсказывает KL?» отвечает только реанализ-половина (ρ_l).')
    L.append('')
    L.append(f'- Новый прогон (N=16): ρ(KL_first, KL_actual) = {rho_kl:.3f}, '
             f'CI95 = [{rho_kl_ci[0]:.3f}, {rho_kl_ci[1]:.3f}]')
    L.append(f'- mean KL_actual = {float(np.mean(kl_actual)):.3f}, '
             f'mean KL_first = {float(np.mean(kl_first)):.3f}, '
             f'mean ‖δ‖ = {float(np.mean(d_norm)):.3f}')
    L.append('- Reанализ E-6 (per-сэмпл, спарено):')
    L.append('| пара | ρ(gap, kl_final) | CI95 |')
    L.append('|---|---|---|')
    for p, v in rho_l.items():
        if v['rho'] is None:
            L.append(f'| {p} | — (sentinel) | — |')
        else:
            L.append(f'| {p} | {v["rho"]:.3f} | [{v["ci95"][0]:.3f}, '
                     f'{v["ci95"][1]:.3f}] |')
    L.append('')
    L.append('## (iii) ρ sentinel-excluded (N=16)')
    L.append(f'- sentinel-пары (gap ≡ 1.0): {sentinel_pairs}')
    L.append(f'- excluded (n={len(excl)}): {excl}')
    L.append(f'- **ρ_excl = {r_excl:.3f}, CI95 = [{r_excl_ci[0]:.3f}, '
             f'{r_excl_ci[1]:.3f}]** (широкий CI — n=5, честный ответ про '
             'мощность)')
    L.append('')
    L.append('## Вердикт')
    L.append(f'- **{res["verdict"]["summary"]}**')
    L.append('')
    L.append('## Provenance')
    pr = res['provenance']
    L.append(f'- E-6 store sha256: {pr["e6_store_sha256"]}')
    L.append(f'- script_sha256: {pr["script_sha256"]}')
    L.append(f'- git_commit: {pr["git_commit"]}')
    L.append(f'- started/finished: {pr["started_at"]} / {pr["finished_at"]}, '
             f'{pr["duration_s"]}s')
    L.append(f'- self-test: {st["ok"]}')
    L.append('- Сэмплы: пин (wiki,4B,n16,min32,max64) НЕТ → сэмплы нового '
             'прогона ≠ сэмплам E-6 (per-сэмпл контрасты не пересекают '
             'прогоны; per-слой агрегаты сопоставимы)')
    L.append('')
    L.append('A3_DONE')
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
