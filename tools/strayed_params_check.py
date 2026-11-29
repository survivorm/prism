#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED M1 — гейт CL3: params (n_samples/layers/token_set/K) vs фактическое
содержимое артефакта + AST-использование в продюсерском скрипте.
TZ: docs/dynamic/TZ_STRAYED_M1.md (v1.0). Ранбук: STRAYED_RUNBOOK.md, M1 (№27).
RC: 0 — без mismatches; 1 — mismatches > 0; 2 — parse-ошибок > 10%.
Только чтение; без numpy/torch. Запуск: --out PATH [--root PATH].
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time

FIELDS = ('n_samples', 'layers', 'token_set', 'K')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _layer_ids(s, strict_key=True):
    """Номера слоёв из ключа/значения: 'L6', 'L6->L12', '6->12' (строгий ключ:
    голый одиночный номер НЕ слой — неоднозначно с K/step, напр. exp6_l18_snr:
    ключи 4/8/16/32/64 — K-значения). Для declared (strict_key=False) голый
    int/«6» — слой."""
    m = re.fullmatch(r'L(\d+)(?:->L?(\d+))?', s)
    if m:
        return {int(m.group(1))} | ({int(m.group(2))} if m.group(2) else set())
    m = re.fullmatch(r'(\d+)->(\d+)', s)
    if m:
        return {int(m.group(1)), int(m.group(2))}
    if not strict_key:
        m = re.fullmatch(r'L?(\d+)', s)
        if m:
            return {int(m.group(1))}
    return None


def layer_numbers(obj, depth=0, acc=None):
    if acc is None:
        acc = set()
    if depth > 4 or not isinstance(obj, dict):
        return acc
    for k, v in obj.items():
        if isinstance(k, str):
            ids = _layer_ids(k, strict_key=True)
            if ids:
                acc |= ids
        layer_numbers(v, depth + 1, acc)
    return acc


def find_script(root, prov):
    rel = (prov or {}).get('script_path')
    if rel and os.path.isfile(os.path.join(root, rel)):
        return os.path.join(root, rel)
    want = (prov or {}).get('script_sha256')
    if want:
        for dirp in (os.path.join(root, 'experiments'), os.path.join(root, 'tools')):
            for dp, _, fns in os.walk(dirp):
                for fn in fns:
                    if fn.endswith('.py'):
                        fp = os.path.join(dp, fn)
                        try:
                            if sha256(fp) == want:
                                return fp
                        except OSError:
                            pass
    return None


def ast_used(script_path):
    """TZ §3: Name id / Attribute attr / keyword.arg / Constant str (ключи)."""
    try:
        tree = ast.parse(open(script_path, encoding='utf-8').read())
    except Exception:
        return None
    found = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in FIELDS:
            found.add(n.id)
        elif isinstance(n, ast.Attribute) and n.attr in FIELDS:
            found.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg in FIELDS:
            found.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) \
                and n.value in FIELDS:
            found.add(n.value)
    return found


def _status(decl, actual):
    if actual is None:
        return 'inconclusive'
    return 'pass' if (decl == actual if not isinstance(decl, list)
                      else set(map(str, decl)) == set(map(str, actual))) else 'mismatch'


def check_layers(params, art):
    decl = params.get('layers')
    if not isinstance(decl, (list, tuple)) or not decl:
        return None
    decl_set = set()
    for x in decl:
        ids = _layer_ids(str(x), strict_key=False)
        if ids:
            decl_set |= ids
    if not decl_set:
        return None
    obs = layer_numbers(art) or None
    return ('pass' if obs == decl_set else
            ('mismatch' if obs else 'inconclusive'), sorted(obs) if obs else None)


def check_k(params, art):
    decl = params.get('K')
    if not _is_int(decl):
        return None
    cands = [art.get('K'), art.get('k'), art.get('n_positions'), art.get('n_draws')]
    for k in ('token_set', 'tokens', 'top_k'):
        if isinstance(art.get(k), list):
            cands.append(len(art[k]))
    for c in cands:
        if _is_int(c):
            return (_status(decl, c), c)
    return ('inconclusive', None)


def check_n_samples(params, art):
    decl = params.get('n_samples')
    if not _is_int(decl):
        return None
    # (a) точные имена (приоритет, TZ v1.1 NIT-11)
    for k in ('n_docs', 'n_positions', 'n_draws'):
        if _is_int(art.get(k)):
            return (_status(decl, art[k]), art[k])
    for k in ('samples', 'docs', 'positions'):
        if isinstance(art.get(k), list):
            return (_status(decl, len(art[k])), len(art[k]))
    # (b) fallback: substring sample/doc/position (первое в порядке dict)
    for k, v in art.items():
        if isinstance(v, list) and any(
                w in k.lower() for w in ('sample', 'doc', 'position')):
            return (_status(decl, len(v)), len(v))
    return ('inconclusive', None)


def check_token_set(params, art):
    decl = params.get('token_set')
    if not isinstance(decl, list):
        return None
    for k in ('token_set', 'tokens'):
        if isinstance(art.get(k), list):
            return (_status(len(decl), len(art[k])), len(art[k]))
    return ('inconclusive', None)


CHECKS = {'layers': check_layers, 'K': check_k,
          'n_samples': check_n_samples, 'token_set': check_token_set}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--root', default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = args.root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(root, 'results', '_audit_checks',
                                   'params_check.json')
    files, errors, scanned = [], 0, 0
    for d in (os.path.join(root, 'results'),
              os.path.join(root, 'results', '_audit_checks')):
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.json') and not fn.startswith('.DS'):
                files.append(os.path.join(d, fn))
    files = sorted(set(files))
    with_rel = 0
    checks = []
    for p in files:
        try:
            art = json.load(open(p, encoding='utf-8'))
        except Exception:
            errors += 1
            continue
        if not isinstance(art, dict) or not isinstance(art.get('params'), dict) \
                or not art['params']:
            continue
        scanned += 1
        rel = [f for f in FIELDS if f in art['params']]
        if not rel:
            continue
        with_rel += 1
        prov = art.get('provenance')
        used = None
        script = find_script(root, prov if isinstance(prov, dict) else {})
        if script:
            used = ast_used(script)
        for f in rel:
            r = CHECKS[f](art['params'], art)
            if r is None:
                continue
            status, actual = r
            checks.append({'artifact': os.path.relpath(p, root), 'field': f,
                           'declared': art['params'][f], 'actual': actual,
                           'status': status,
                           'ast_used': (f in used) if used is not None
                           else 'inconclusive',
                           'dead_param_candidate': bool(used is not None
                                                        and f not in used)})
    if errors > 0.1 * max(len(files), 1):
        print(f'[M1] PARSE-ERRORS {errors}/{len(files)} > 10% — RC=2')
        return 2
    mism = [c for c in checks if c['status'] == 'mismatch']
    dead = [f"{c['artifact']}:{c['field']}" for c in checks
            if c['dead_param_candidate']]
    prov_out = {'script_path': os.path.relpath(os.path.abspath(__file__), root),
                'script_sha256': sha256(os.path.abspath(__file__)),
                'git_commit': subprocess.run(
                    ['git', 'rev-parse', '--short', 'HEAD'], cwd=root,
                    capture_output=True, text=True,
                    timeout=10).stdout.strip() or None,
                'device': 'cpu (disk-only)',
                'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z',
                                            time.localtime(t0))}
    prov_out['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    prov_out['duration_s'] = round(time.time() - t0, 2)
    sys.path.insert(0, os.path.join(root, 'tools'))
    from artifact_io import dump_json_atomic  # noqa: E402
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dump_json_atomic({'machine': 'strayed_params_check',
                      'machine_subrevision': 'r1', 'scanned': scanned,
                      'with_relevant_fields': with_rel, 'checks': checks,
                      'mismatches': mism, 'dead_param_candidates': dead,
                      'provenance': prov_out}, out)
    print(f'[M1] scanned={scanned} with_relevant={with_rel} '
          f'checks={len(checks)} mismatches={len(mism)} dead={len(dead)} '
          f'errors={errors}')
    for c in mism:
        print(f'  MISMATCH {c["artifact"]} {c["field"]}: '
              f'declared={c["declared"]} actual={c["actual"]}')
    return 1 if mism else 0


if __name__ == '__main__':
    raise SystemExit(main())
