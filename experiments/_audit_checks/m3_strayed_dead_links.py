#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED M3 — гейт CL6: мёртвые ссылки артефактов в strayed-карточках.
TZ: docs/dynamic/TZ_STRAYED_M3.md (v1.0). Ранбук: STRAYED_RUNBOOK.md, M3 (№28).
Только чтение; отчёт (RC=0 всегда); без numpy/torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

REF_PAT = re.compile(r'results/[A-Za-z0-9_./-]+')
SELF_META = ('meta', 'sources', 'machine', 'provenance')  # params — НЕ self-meta (TZ §2)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def norm_ref(s):
    s = s.rstrip('.,;:…)')
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--root', default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = args.root or os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))  # …/experiments/_audit_checks
    src = args.source or os.path.join(root, 'docs',
                                      'strayed_experiments.md')
    out = args.out or os.path.join(root, 'results', '_audit_checks',
                                   'm3_dead_links.json')
    text = open(src, encoding='utf-8').read()
    refs = {}
    for m in REF_PAT.finditer(text):
        p = norm_ref(m.group(0))
        refs.setdefault(p, m.start())
    links, dead, no_meta, unpars, dirs, prefixes, params_only = [], [], [], [], [], [], []
    for p in sorted(refs):
        if p.endswith('/') or os.path.isdir(os.path.join(root, p)):  # NIT-2: isdir-чек
            dirs.append(p)
            continue
        fp = os.path.join(root, p)
        if os.path.isfile(fp):
            ext = p.rsplit('.', 1)[-1].lower()
            entry = {'path': p, 'status': 'exists', 'exists': True}
            if ext == 'json':
                try:
                    obj = json.load(open(fp, encoding='utf-8'))
                    if isinstance(obj, dict):
                        fields = [k for k in SELF_META if k in obj]
                        has_params = 'params' in obj
                        entry['self_meta'] = bool(fields)
                        entry['meta_fields'] = fields + (['params'] if has_params else [])
                        if not fields:
                            if has_params:
                                params_only.append(p)  # MINOR-3: params-only — отдельный список
                            else:
                                no_meta.append(p)
                    else:
                        entry['self_meta'] = 'unparseable'
                        entry['meta_fields'] = []
                        unpars.append(p)
                except Exception:
                    entry['self_meta'] = 'unparseable'
                    entry['meta_fields'] = []
                    unpars.append(p)
            else:
                entry['self_meta'] = 'n/a'
                entry['meta_fields'] = []
            links.append(entry)
            continue
        # файла нет: prefix-ссылка?
        base = os.path.dirname(fp)
        pre = os.path.basename(fp)
        hits = []
        if os.path.isdir(base):
            hits = [fn for fn in os.listdir(base) if fn.startswith(pre)]
        if hits:
            links.append({'path': p, 'status': 'prefix', 'exists': False,
                          'self_meta': 'n/a', 'meta_fields': [],
                          'prefix_hits': sorted(hits)[:5]})
            prefixes.append(p)
        else:
            links.append({'path': p, 'status': 'missing', 'exists': False,
                          'self_meta': 'n/a', 'meta_fields': []})
            dead.append(p)
    prov_out = {'script_path': os.path.relpath(os.path.abspath(__file__), root),
                'script_sha256': sha256(os.path.abspath(__file__)),
                'git_commit': subprocess.run(
                    ['git', 'rev-parse', '--short', 'HEAD'], cwd=root,
                    capture_output=True, text=True,
                    timeout=10).stdout.strip() or None,
                'device': 'cpu (disk-only)',
                'source_sha256': sha256(src),
                'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z',
                                            time.localtime(t0))}
    prov_out['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    prov_out['duration_s'] = round(time.time() - t0, 2)
    sys.path.insert(0, os.path.join(root, 'tools'))
    from artifact_io import dump_json_atomic  # noqa: E402
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dump_json_atomic({
        'machine': 'strayed_dead_links',
        'machine_subrevision': 'r1',
        'source': os.path.relpath(src, root),
        'total_refs': sum(1 for li in links),
        'links': links,
        'dead_links': dead,
        'no_self_meta': no_meta,
        'params_only': params_only,
        'unparseable': unpars,
        'dir_refs': dirs,
        'prefix_refs': prefixes,
        'provenance': prov_out,
    }, out)
    print(f'[M3] refs={len(links)} missing={len(dead)} '
          f'no_self_meta={len(no_meta)} params_only={len(params_only)} '
          f'unparseable={len(unpars)} '
          f'dir={len(dirs)} prefix={len(prefixes)}')
    for p in dead:
        print(f'  DEAD {p} (md offset {refs[p]})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
