#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Пре-смоук TB6-машины (само-аудит ДО назначенного прогона exp120).

Зачем отдельный файл, а не heredoc в чате: числа, которые попадают в ТЗ/доки, обязаны иметь
источник — лог или артефакт (AGENTS 11b). Этот скрипт ничего не пишет в results/ и не трогает
trackio (это НЕ эксперимент, а проверка машины после внешнего ревью R6GEO), но его stdout
перехватывается в logs/E16s/sb6_tb6_presmoke_r1.log, и именно оттуда берутся числа.

Что проверяется (ответ известен заранее — AGENTS 11d):
  1. `analyse_arm` обязан исполняться на РЕАЛЬНЫХ формах (после FATAL F1: ValueError в
     `resid_stack`; 11 зелёных тестов его не ловили, потому что не вызывали);
  2. доли chord обязаны сойтись с опубликованным TB5 (0.291/0.225/0.4842) — иначе машина
     измеряет не тот объект;
  3. `norm_spread` у chord обязан быть ≈5.06 pp ⇒ `norm_stable=False` (ожидание записано в
     TZ §10 до прогона, независимо посчитано ревьюером);
  4. перестановочный тест ДО и ПОСЛЕ снятия шкалы среза: до — значим на всех плечах (артефакт
     шкалы), после — не значим ни на одном (MA-2).

Запуск: ./run_one.sh sb6_presmoke "bash -lc 'cd /home/survivor/work/prism && \\
  .venv/bin/python experiments/e16/sb6_tb6_presmoke.py 2>&1 | tee logs/E16s/sb6_tb6_presmoke_r1.log'"
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import sb6_tb6_channel_geometry as G  # noqa: E402

CKPT = os.path.join(REPO, "results/E16s/sb5_ckpt_r6_1c90466e6b821aab.json")
TB5_SHARES = (0.291, 0.2248, 0.4842)          # results/E16s/exp118_sb6_tb5_layer_attribution_r1.json


def main() -> int:
    S, P, cvec, npos, meta = G.load_aligned(CKPT, G.ARMS, G.LS)
    print(f"[ck] sha16={meta['ckpt_sha']} k={meta['k']} pos={meta['n_pos']} "
          f"lens={meta['lens_min']}/{meta['lens_med']}/{meta['lens_max']}", flush=True)
    worst = 0.0
    for arm in G.ARMS:
        r = G.analyse_arm(arm, S, P, cvec, npos, nboot=1200, seed=20261208)
        verdicts = {kk: vv["verdict"] for kk, vv in r["r_matrix"].items()}
        z = r["leader_perm_zstd"]
        print(f"[{arm}] verdicts={verdicts}", flush=True)
        print(f"[{arm}] shares_A={r['shares']['A']} argmax={r['argmax']} "
              f"norm_spread={G.fmt(r['norm_spread_pp'], 4)} norm_stable={r['norm_stable']} "
              f"PROXY={[l for l, d in r['difficulty'].items() if d['verdict'] == 'PROXY']}", flush=True)
        print(f"[{arm}] perm_scale_p={G.fmt(r['leader_perm']['p'], 6)} "
              f"perm_freescale_p={G.fmt(z['p'], 6)} obs={G.fmt(z['obs_leader_share'], 4)} "
              f"null_mean={G.fmt(z['null_mean'], 4)} mu_scaled={z['mu_scaled']}", flush=True)
        if arm == "chord":
            mine = r["shares"]["A"]
            worst = max(abs(a - b) for a, b in zip(TB5_SHARES, mine) if a is not None and b is not None)
            print(f"[parity exp118] published={list(TB5_SHARES)} mine={mine} max|Δ|={worst:.6f}",
                  flush=True)
            assert worst <= 5e-4, f"PARITY FAIL: {worst}"
            ns = r["norm_spread_pp"]
            print(f"[m4-ожидание] norm_spread={G.fmt(ns, 4)} (ревьюер независимо: 0.0506) "
                  f"⇒ norm_stable={r['norm_stable']}", flush=True)
            assert abs(float(ns) - 0.0506) <= 0.002, f"машина расходится с независимым кодом: {ns}"
    print("[smoke] OK: analyse_arm исполняется на реальных данных, паритет и ожидание выдержаны",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
