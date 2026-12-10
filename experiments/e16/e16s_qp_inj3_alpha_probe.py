#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s QP disk-only зонд (без форвардов) к qp_inj3_transfer_r2.json:
 (1) α по блокам: −наклон ln rel против ln qmax, ЕДИНАЯ база ln (постмортем 11.12:
     два зонда дали 0.66–0.70 из-за смешения ln/log2; коэффициент ровно ln2),
     на обоих ридаутах rel24 и rel_raw24;
 (2) средние agree_fp по блокам при 4 битах (U-форма «смысла»);
 (3) знак dNLL по документам (D1);
 (4) воспроизведение pooled α скрипта (12 точек/док) — контроль channel-B:
     значения обязаны совпасть с verdicts.alpha_doc до 1e-9.
Выход: results/E16s/qp_inj3_alpha_probe.json. Ничего не перезапускает.
"""
import hashlib
import json
import math
import statistics as st
from datetime import datetime, timezone
from pathlib import Path
import subprocess


def _git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from tools.artifact_io import dump_json_atomic  # noqa: E402

ROOT = Path('/home/survivor/work/prism')
SRC = 'E16s/qp_inj3_transfer_r2.json'
BITS = (3, 4, 5, 6)
BLKS = (0, 12, 23)


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)


def main():
    _me = Path(__file__).resolve()
    _sha_me = hashlib.sha256(_me.read_bytes()).hexdigest()  # пин ДО записи (правило G7)
    art = json.load(open(ROOT / 'results' / SRC))
    R = art['runs']
    x = [math.log(2 ** (bb - 1) - 1) for bb in BITS]  # ln qmax, ОДНА база с y
    out = {'meta': {'kind': 'qp_inj3_alpha_probe',
                    'source': {'path': 'results/' + SRC,
                               'sha256': __import__('hashlib').sha256(
                                   open(ROOT / 'results' / SRC, 'rb').read()).hexdigest(),
                               'script': 'experiments/e16/e16s_qp_inj3.py',
                               'script_sha': art['meta']['script_sha']},
                    'created_utc': datetime.now(timezone.utc).isoformat(),
                    'note': 'disk-only; единая база ln по обе стороны регистраций',
                    'script': 'experiments/e16/e16s_qp_inj3_alpha_probe.py', 'script_sha': _sha_me,
                    'git_commit': _git_commit(),
                    'peak_est_gb': 0.05, 'peak_rss_gb': None}}
    # N-гейт known-answer: на синтетике y=2·ln qmax регрессия даёт +2; α := −наклон = −2
    a_synth = ols(x, [2.0 * v for v in x])
    assert abs(a_synth - 2.0) < 1e-12, f'N3-реплика: наклон дал {a_synth}, ожидали +2'
    out['gates'] = {'ols_known_answer': a_synth}
    for key in ('rel24', 'rel_raw24'):
        per = {}
        for b in BLKS:
            al = [-ols(x, [math.log(R[f'bits{bb}_b{b}_d{j}'][key]) for bb in BITS])
                  for j in range(6)]
            per[f'b{b}'] = {'alpha_docs': al, 'median': st.median(al),
                            'min': min(al), 'max': max(al)}
            print(f'α[{key}] b{b}: мед={st.median(al):.4f} [{min(al):.4f},{max(al):.4f}]')
        out[f'alpha_block_{key}'] = per
    # воспроизведение pooled α (как в скрипте inj3) — контроль
    pooled = {}
    for j in range(6):
        pts = [(2 ** (bb - 1) - 1, R[f'bits{bb}_b{b}_d{j}']['rel24'])
               for bb in BITS for b in BLKS]
        a = -ols([math.log(p[0]) for p in pts], [math.log(p[1]) for p in pts])
        ref = art['verdicts']['alpha_doc'][str(j)]
        assert abs(a - ref) < 1e-9, f'pooled d{j}: {a} != {ref}'
        pooled[str(j)] = a
    out['alpha_pooled_replica'] = pooled
    out['agree_fp_4bit_mean'] = {f'b{b}': st.mean(R[f'bits4_b{b}_d{j}']['agree_fp'] for j in range(6))
                                 for b in BLKS}
    out['dNLL_4bit'] = {f'b{b}': {'docs': [R[f'bits4_b{b}_d{j}']['dNLL'] for j in range(6)],
                                  'n_negative': sum(R[f'bits4_b{b}_d{j}']['dNLL'] < 0 for j in range(6))}
                        for b in BLKS}
    print('agree_fp(4bit) средние:', {k: round(v, 4) for k, v in out['agree_fp_4bit_mean'].items()})
    print('dNLL<0 по докам:', {k: v['n_negative'] for k, v in out['dNLL_4bit'].items()})
    import resource
    out['meta']['peak_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 3)
    dump_json_atomic(out, str(ROOT / 'results/E16s/qp_inj3_alpha_probe.json'))
    print('OK artifact written: results/E16s/qp_inj3_alpha_probe.json')


if __name__ == '__main__':
    main()
