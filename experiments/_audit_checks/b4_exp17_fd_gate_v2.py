#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED B4 — E-17: FD-гейт v2 (central, eps 1e-2, WARN вместо FATAL).

TZ: docs/dynamic/TZ_STRAYED_B4.md (v1.0). Runbook:
docs/dynamic/STRAYED_RUNBOOK.md, задача B4 (№23). Карточка:
docs/strayed_experiments.md «E-17 — Q5 (+Q1)» (строка 1598).

Прогон на живом графе (локально, CPU, 0.8B — как exp17_fd_local.py,
без 4B-таргета). Код-путь идентичен exp17_fd_local.py, НО новые настройки
гейта:
  - центральная разность (h_norm(h+eps) − h_norm(h−eps)) / (2·eps);
  - eps = 1e-2 (было одностороннее 1e-4);
  - порог rel < 1e-2;
  - сбой = WARN (print, rc=0), НЕ os._exit(3).
gate_passed=False — НЕ ошибка прогона (WARN-семантика, TZ §1.3).

Вторично (не гейт):
  - односторонняя при eps 1e-2 (провенанс/сравнение);
  - сравнение на уровне h_norm: FD (h_norm(h+eps)−h_norm(h−eps))[0,0,0]/(2eps)
    против J_norm[0,0] (без W0) — карточка упоминает как альтернативный путь.

Self-test (без модели): на чистом 1D-элементе f(x)=a·x+b центральная FD
совпадает с аналитикой с точностью ~1e-7..1e-9 (sanity процедуры).

Запуск (только через ./run_one.sh + trackio, TZ §2):
  ./run_one.sh b4_exp17_fd "python3 experiments/trackio_run.py \
    exp17_fd_gate_v2_r4 --rev r4 --seed 42 --device cpu --model 0.8B \
    -- .venv/bin/python experiments/_audit_checks/b4_exp17_fd_gate_v2.py"
Артефакт: results/exp17_fd_gate_v2.json (machine exp17_fd_gate_v2 r4).
Сводка:   docs/dynamic/STRAYED_B4_RESULT.md (маркер B4_DONE).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, ROOT)

from artifact_io import dump_json_atomic  # noqa: E402
from prism.model.calibration import load_calibration_data  # noqa: E402
from prism.model.jacobian import (  # noqa: E402
    _extract_hidden_state,
    compute_hidden_jacobian,
    h_norm_at_perturbed_h,
)

MODEL = 'Qwen/Qwen3.5-0.8B'
L_S = 3
MAX_LEN = 64
MIN_LEN = 32
SEED = 42
EPS = 1e-2          # B4: central, eps 1e-2 (было 1e-4 one-sided)
THRESH = 1e-2
OUT = os.path.join(ROOT, 'results', 'exp17_fd_gate_v2.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_B4_RESULT.md')
KERNEL = os.path.join(ROOT, 'experiments', 'e11_20', 'exp17_lora_distill.py')
CARD = os.path.join(ROOT, 'docs', 'strayed_experiments.md')
MACHINE = 'exp17_fd_gate_v2'
MACHINE_SUBREV = 'r4'  # r1 — crash (h_norm (1,D) 2D, [0,0,0]); r2 — crash (PREV-
                          # тупл); r3 — gate_passed=True (rel_central 2.23e-4); r4 —
                          # фиксы по артефакт-ревью (self-test порог 1e-12,
                          # docstring, цитата, block_lines); числа бит-в-бит c r3

# прошлый прогон (карточка E-17, /tmp/e17_fd_check.log) — для провенанса.
# (значение, точная строка как в карточке — для assert-сверки)
PREV = {
    'fd_fwd': (-7.640815e-02, '-7.640815e-02'),
    'fd_central': (-8.018722e-02, '-8.018722e-02'),
    'analytic': (-9.138116e-02, '-9.138116e-02'),
    'rel_fwd': (1.639e-01, '1.639e-01'),
    'rel_central': (1.225e-01, '1.225e-01'),
}


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.strip()


def sha256_git_head(path_rel: str) -> str:
    """sha256 файла в HEAD (git show) — факт из источника, не хардкод."""
    r = subprocess.run(['git', 'show', f'HEAD:{path_rel}'], cwd=ROOT,
                       capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest()


def selftest_fd() -> dict:
    """Sanity процедуры: на f(x) = a·x + b центральная FD = a с точностью
    ≤ 1e-12 (f64/numpy, TZ N4; O(eps^2) — при eps 1e-2 укладывается)."""
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for trial in range(50):
        a = float(rng.standard_normal())
        b = float(rng.standard_normal())
        x = float(rng.standard_normal())
        f = lambda z: a * z + b  # noqa: E731
        eps = EPS
        fd = (f(x + eps) - f(x - eps)) / (2.0 * eps)
        rel = abs(fd - a) / max(1e-12, abs(a))
        worst = max(worst, rel)
    return {'worst_rel': worst, 'n_trials': 50,
            'ok': bool(worst < 1e-12),  # TZ N4: f64/numpy — порог 1e-12
            'note': '1D-элемент f(x)=a·x+b, 50 trials, seed 42'}


def card_numbers() -> dict:
    """Assert-сверка чисел прошлого прогона с карточкой (TZ §2)."""
    txt = open(CARD, encoding='utf-8').read()
    out = {}
    for name, (val, s) in PREV.items():
        assert s in txt, f'карточка: {name}="{s}" не найдена'
        out[name] = val
    assert 'RUN_RC=3' in txt, 'карточка: RUN_RC=3 не найдена'
    assert '324.9 s' in txt, 'карточка: 324.9 s не найдена'
    out['run_rc'] = 3
    out['duration_s'] = 324.9
    return out


def main() -> int:
    t0 = time.time()
    started_at_str = time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0))
    sha_kernel = sha256(KERNEL)
    sha_kernel_head = sha256_git_head('experiments/e11_20/exp17_lora_distill.py')
    assert sha_kernel != sha_kernel_head, \
        'kernel не изменён относительно HEAD — фикс не применён?'
    ktxt = open(KERNEL, encoding='utf-8').read()
    # само-аудит фикса: в блоке fd_check — central + eps 1e-2 + WARN,
    # БЕЗ os._exit(3)
    fd_block = ktxt.split('if fd_check > 0:', 1)[1].split(
        'J refresh: 2nd-order', 1)[0]
    assert 'eps = 1e-2' in fd_block, 'фикс: eps 1e-2 не найден в блоке'
    assert 'pert_plus - pert_minus' in fd_block, \
        'фикс: центральная разность не найдена в блоке'
    assert 'WARN, no FATAL (B4/E-17)' in fd_block, \
        'фикс: WARN не найден в блоке'
    assert 'os._exit(3)' not in fd_block, \
        'фикс: os._exit(3) остался в блоке fd_check'
    st = selftest_fd()
    assert st['ok'], f"self-test FD провален: worst_rel = {st['worst_rel']}"
    print(f"[B4] self-test (1D): worst_rel = {st['worst_rel']:.2e} OK",
          flush=True)
    card = card_numbers()
    print('[B4] card numbers verified', flush=True)

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    print(f'[B4] load {MODEL} (CPU fp32 eager)...', flush=True)
    mS = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, attn_implementation='eager',
        low_cpu_mem_usage=True).to('cpu')
    mS.eval()
    # N5 (TZ v1.1): capture [calib] строки для pool_fp — сравнимость
    # run-vs-run с прошлым прогоном (seed 42 + тот же pool = тот же сэмпл)
    _calib_buf = io.StringIO()
    with contextlib.redirect_stdout(_calib_buf):
        samples = load_calibration_data(MODEL, max_length=MAX_LEN,
                                        min_length=MIN_LEN, n_samples=1)
    calib_lines = [ln for ln in _calib_buf.getvalue().splitlines()
                   if ln.startswith('[calib]')]
    pool_fp = None
    m = re.search(r'pool_fp=([0-9a-f]+)', _calib_buf.getvalue())
    if m:
        pool_fp = m.group(1)
    print(f"[B4] calib lines: {calib_lines}", flush=True)
    assert pool_fp, 'pool_fp не найден в [calib]-строке (N5: сравнимость)'
    s = samples[0]
    ids = s['input_ids'].to('cpu')
    attn = s['attention_mask'].to('cpu')
    dty = mS.lm_head.weight.dtype
    V = mS.lm_head.weight.shape[0]
    token_set = list(range(min(16, V)))  # как exp17_fd_local
    W0 = mS.lm_head.weight[token_set[0]].to(dty)
    print(f'[B4] sample seq={ids.shape[1]}, l_S={L_S}', flush=True)

    h_0 = _extract_hidden_state(mS, ids, attn, L_S).to(dty)
    eps = EPS
    h_p = h_0.clone()
    h_p[0, 0, 0] += eps
    pert_plus = h_norm_at_perturbed_h(mS, L_S, ids, attn, h_p)
    h_m = h_0.clone()
    h_m[0, 0, 0] -= eps
    pert_minus = h_norm_at_perturbed_h(mS, L_S, ids, attn, h_m)
    h_b = h_norm_at_perturbed_h(mS, L_S, ids, attn, h_0)
    fd_central = ((pert_plus - pert_minus) @ W0).mean().item() / (2.0 * eps)
    fd_fwd = ((pert_plus - h_b) @ W0).mean().item() / eps  # secondary
    print(f'[B4] fd_central={fd_central:.6e} fd_fwd(1e-2)={fd_fwd:.6e}',
          flush=True)

    J_norm_d = compute_hidden_jacobian(mS, L_S, ids, attn)
    analytic = (W0 @ J_norm_d[:, 0]).item()
    rel_cent = abs(fd_central - analytic) / max(1e-12, abs(analytic))
    rel_fwd = abs(fd_fwd - analytic) / max(1e-12, abs(analytic))
    gate_passed = bool(rel_cent < THRESH)
    print(f'[B4] analytic={analytic:.6e} rel_central={rel_cent:.3e} '
          f'-> {"OK" if gate_passed else "MISMATCH (WARN, no FATAL)"}',
          flush=True)

    # secondary: уровень h_norm (без W0) — элемент (0,0) последней позиции:
    # h_norm_at_perturbed_h возвращает (1, D) — decode только позиции S-1;
    # J_norm (D, D) — d(h_norm_last)/d(h_lS), т.е. J_norm[0, 0] — тот же элемент
    fd_hnorm = ((pert_plus - pert_minus)[0, 0]).item() / (2.0 * eps)
    an_hnorm = float(J_norm_d[0, 0].item())
    rel_hnorm = abs(fd_hnorm - an_hnorm) / max(1e-12, abs(an_hnorm))
    print(f'[B4] secondary h_norm level: fd={fd_hnorm:.6e} '
          f'analytic={an_hnorm:.6e} rel={rel_hnorm:.3e}', flush=True)

    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-17: FD-гейт v2 — центральная разность eps 1e-2, '
                       'WARN вместо os._exit(3); прогон на живом графе '
                       '(0.8B, CPU, l_S=3, seq 64)'),
        'gate': {
            'method': 'central',
            'eps': EPS,
            'threshold': THRESH,
            'on_fail': 'warn (rc=0, no os._exit)',
            'fd_fwd_eps1e2': fd_fwd,
            'fd_central': fd_central,
            'analytic': analytic,
            'rel_fwd': rel_fwd,
            'rel_central': rel_cent,
            'gate_passed': gate_passed,
        },
        'secondary_h_norm_level': {
            'fd_central_hnorm': fd_hnorm,
            'analytic_hnorm_Jnorm_00': an_hnorm,
            'rel': rel_hnorm,
            'note': 'не гейт; альтернативный путь из карточки E-17',
        },
        'pool_fp': pool_fp,
        'calib_line': '; '.join(calib_lines) if calib_lines else None,
        'pool_fp_previous_run': '58d0612d6a2f3b27',
        'kernel_fix': {
            'file': 'experiments/e11_20/exp17_lora_distill.py',
            'block': 'if fd_check > 0: (старый диапазон 373–402 — v1; '
                     'новый — см. sha_after; карточка E-17: 373–402)',
            'eps_old': 1e-4,
            'eps_new': EPS,
            'method_old': 'one-sided',
            'method_new': 'central',
            'exit_old': 'os._exit(3) (FATAL)',
            'exit_new': 'WARN print, продолжение',
            'sha_before': sha_kernel_head,  # = git show HEAD: (до фикса)
            'sha_after': sha_kernel,  # на момент прогона (после фикса)
        },
        'self_test': st,
        'previous_run': {
            **card,
            'source': 'docs/strayed_experiments.md (карточка E-17, '
                      'прогон /tmp/e17_fd_check.log)',
            'verified_by': 'assert-сверка строк карточки',
        },
        'params': {
            'model': MODEL, 'l_S': L_S, 'max_length': MAX_LEN,
            'min_length': MIN_LEN, 'seed': SEED, 'device': 'cpu',
            'dtype': 'float32', 'attn': 'eager',
            'token_set': f'0..{len(token_set) - 1} (default, как '
                         'exp17_fd_local)',
        },
        'provenance': {
            'kernel_sha256_after': sha_kernel,
            'script_sha256': sha256(os.path.abspath(__file__)),
            'git_commit': git_commit(),
            'started_at': started_at_str,
            'finished_at': None,
            'duration_s': None,
        },
    }
    res['provenance']['finished_at'] = time.strftime(
        '%Y-%m-%dT%H:%M:%S%z', time.localtime())
    res['provenance']['duration_s'] = round(time.time() - t0, 2)
    dump_json_atomic(res, OUT)
    print(f'[B4] SAVED {OUT}', flush=True)

    # ---- сводка ----
    L = [
        '# STRAYED B4 — E-17: FD-гейт (central eps 1e-2 + WARN) — сводка',
        '',
        f"Machine: **{MACHINE} {MACHINE_SUBREV}** — CPU, живой граф 0.8B "
        f"(l_S={L_S}, seq {MAX_LEN}, seed {SEED}).",
        '',
        '## Ключевой результат',
        '',
        f"- **Гейт v2** (центральная, eps 1e-2, порог 1e-2): "
        f"fd_central = {fd_central:.6e}, analytic = {analytic:.6e}, "
        f"rel_central = {rel_cent:.3e} → "
        f"{'PASS' if gate_passed else 'MISMATCH → WARN (не FATAL)'}",
        f"- **Сравнение с прошлым прогоном** (односторонняя 1e-4): "
        f"rel_fwd(1e-2) = {rel_fwd:.3e} (было 1.639e-01); "
        f"rel_central(1e-4) было 1.225e-01 → "
        f"{'улучшение' if rel_cent < PREV['rel_central'][0] else 'без улучшения'}",
        f"- **Вторично (уровень h_norm, не гейт)**: "
        f"rel = {rel_hnorm:.3e}",
        f"- **Self-test (1D-элемент)**: worst_rel = {st['worst_rel']:.2e} "
        f"OK",
        f"- **pool_fp**: {pool_fp} (прошлый прогон: "
        f"{res['pool_fp_previous_run']}) — "
        f"{'тот же пул — сравнимо' if pool_fp == res['pool_fp_previous_run'] else 'ДРУГОЙ пул — run-vs-run сравнимо с оговоркой'}",
        '',
        '## Что исправлено в ядре (exp17_lora_distill.py, блок fd_check)',
        '',
        '- односторонняя → центральная разность; eps 1e-4 → 1e-2;',
        '- `os._exit(3)` → WARN (print + продолжение) — «включить проверку '
        'и получить результат» теперь возможно;',
        '- остальные `os._exit(3)` (OOM/probe-гейты) не тронуты.',
        '',
        '## Строки для заказчика (канон не тронут)',
        '',
        '- `docs/strayed_experiments.md` (карточка E-17, «Что делать» п.1): '
        'закрыт — центральная + eps 1e-2 + WARN; артефакт '
        'results/exp17_fd_gate_v2.json.',
        '- `docs/ref-exp.md`: карточки E-17 нет — заводит заказчик '
        '(ранбук B4).',
        '- `docs/paper.md`: не трогать (Q1-часть карточки — отдельная '
        'задача, не в scope B4).',
        '',
        '## Провенанс',
        '',
        f"- kernel sha256 (after): {sha_kernel[:16]}…",
        f"- script_sha256: {res['provenance']['script_sha256'][:16]}…",
        f"- git_commit: {res['provenance']['git_commit']}",
        f"- started/finished: {res['provenance']['started_at']} / "
        f"{res['provenance']['finished_at']}, "
        f"{res['provenance']['duration_s']}s",
        '',
        '## Отчёт о диффе (runbook п.10)',
        '',
        'Канон не тронут. Свои файлы: exp17_lora_distill.py (fix), '
        'b4_exp17_fd_gate_v2.py, results/exp17_fd_gate_v2.json, эта сводка. '
        'git status --short / numstat — дописать при коммите (untracked-файлы: '
        'numstat против HEAD пуст до коммита)',
        '',
        'B4_DONE',
    ]
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(json.dumps({
        'gate_passed': gate_passed,
        'rel_central': round(rel_cent, 6),
        'fd_central': fd_central,
    }, ensure_ascii=False))
    print('B4_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
