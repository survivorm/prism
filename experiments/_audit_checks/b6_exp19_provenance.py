#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STRAYED B6 — E-19: восстановить продюсера (git-археология, disk-only).

TZ: docs/dynamic/TZ_STRAYED_B6.md (v1.0). Runbook:
docs/dynamic/STRAYED_RUNBOOK.md, задача B6 (строка 288). Карточка:
docs/strayed_experiments.md «E-19 — Q5/метаданные» (строка 1651).

Диск-только (git + чтение JSON), БЕЗ прогонов моделей:
  1. timeline файла exp19_destruction (git log --all --follow);
  2. schema-match: ключи финального dump каждого коммита vs ключи
     артефакта exp19_destruction.json (14);
  3. ручные поля: git log --all --format=%H -S "norm_dJ" по файлу (оба
     пути) → 0 ⇒ norm_dJ/norm_dJ_gauge/norm_dJ_diff/note не производит НИ
     ОДНА версия скрипта из git; первичное доказательство — строка TPU-лога
     на 72a50df (‖ΔJ‖=0.1521… = norm_dJ* артефакта 1:1); сообщение 72a50df
     дословно «…+ reconstruct JSON from...»;
  4. эталон 0.5999650210142136 (exp16_readout_pull.json baseline.bridge,
     assert) vs measured 0.599982738494873 (exp19_destruction.json
     baseline_bridge, assert); gate = |Δ| ≤ 0.05 → pass;
     params.base_bridge = 0.75 → fail (0.7543 — финал exp16 v1,
     docs/paper.md:597);
  5. v6 (HEAD) не пишет схему артефакта: 6/14 ключей, не пишет 8;
  6. rerun_path: Kaggle TPU v5e-8 (--dose 0.1 --base-bridge 0.599965;
     pair/K/n_samples зашито в скрипт); локально — infeasible; решение —
     заказчик (Kaggle-очередь).

Запуск (только через ./run_one.sh + trackio, TZ §2):
  ./run_one.sh b6_exp19_prov "python3 experiments/trackio_run.py \
    exp19_provenance_r1 --rev r1 --seed 0 --device cpu --model 0.8B \
    -- .venv/bin/python experiments/_audit_checks/b6_exp19_provenance.py"
Артефакт: results/exp19_provenance.json (machine exp19_provenance r1).
Сводка:   docs/dynamic/STRAYED_B6_RESULT.md (маркер B6_DONE).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

from artifact_io import dump_json_atomic  # noqa: E402

ART19 = os.path.join(ROOT, 'results', 'exp19_destruction.json')
ART16 = os.path.join(ROOT, 'results', 'exp16_readout_pull.json')
OLD_PATH = 'experiments/exp19_destruction.py'
NEW_PATH = 'experiments/e11_20/exp19_destruction.py'
OUT = os.path.join(ROOT, 'results', 'exp19_provenance.json')
SUMMARY = os.path.join(ROOT, 'docs', 'dynamic', 'STRAYED_B6_RESULT.md')
MACHINE = 'exp19_provenance'
MACHINE_SUBREV = 'r1'

# ожидаемый продюсер (предпрогон TZ §2; assert-сверка в main)
EXPECTED_COMMIT = '72a50df'
EXPECTED_SHA256 = ('afb9b737e5e095b1b61afd258be5b70c7ea5a602fb13a57a1925d20cc9c2e152')
# ключи, которые НИ ОДНА версия git-файла не пишет (TZ §1.3)
MANUAL_KEYS = ['norm_dJ', 'norm_dJ_gauge', 'norm_dJ_diff', 'note']
REF_BRIDGE = 0.5999650210142136  # exp16 step-0 (assert с файлом)
TOL = 0.05


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    r = subprocess.run(['git'] + list(args), cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, f'git {args} failed: {r.stderr}'
    return r.stdout


def git_show_file(sha: str, path: str) -> str | None:
    r = subprocess.run(['git', 'show', f'{sha}:{path}'], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return r.stdout


def result_keys(src: str) -> set[str] | None:
    """Ключи финального `result = {...}` (ast) — точная схема dump'а;
    None, если dict не найден."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'result' \
                        and isinstance(node.value, ast.Dict):
                    found = {k.value for k in node.value.keys
                             if isinstance(k, ast.Constant)
                             and isinstance(k.value, str)}
    return found


def main() -> int:
    t0 = time.time()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(t0))

    art19 = json.load(open(ART19, encoding='utf-8'))
    art16 = json.load(open(ART16, encoding='utf-8'))
    art_keys = sorted(art19.keys())
    assert len(art_keys) == 14, f'arтефакт: {len(art_keys)} ключей ≠ 14'

    # ---- 1. timeline ----
    print('[B6] timeline файла exp19...', flush=True)
    timeline = []
    for path in (NEW_PATH, OLD_PATH):
        out = git('log', '--all', '--format=%h|%ad|%s', '--date=short',
                  '--follow', '--', path)
        for line in out.strip().splitlines():
            h, d, s = line.split('|', 2)
            if not timeline or timeline[-1]['commit'][:7] != h[:7]:
                timeline.append({'commit': h, 'date': d, 'short': s[:110]})
    # уберём дубли (оба пути дают один список)
    seen = set()
    tl = []
    for t in reversed(timeline):  # от старых к новым
        if t['commit'][:7] not in seen:
            seen.add(t['commit'][:7])
            tl.append(t)
    print(f'[B6] timeline: {len(tl)} коммитов', flush=True)

    # ---- 2. schema-match по каждому коммиту ----
    # точность: ключи финального result-dict (ast); fallback — substring
    # (старые версии могут не иметь `result = {...}`)
    # tie-break: среди равных — НОВЕЙШИЙ (TPU-эра); окончательная
    # идентификация — по коммиту артефакта (п.2.1)
    print('[B6] schema-match по коммитам...', flush=True)
    best = None
    matches = {}
    for t in tl:  # от старых к новым → >= даёт новейшего среди лучших
        h = t['commit'][:7]
        src = git_show_file(h, NEW_PATH) or git_show_file(h, OLD_PATH)
        if src is None:
            continue
        rk = result_keys(src)
        if rk is not None:
            found = [k for k in art_keys if k in rk]
            method = 'ast-result-dict'
        else:
            found = [k for k in art_keys if f"'{k}'" in src or f'"{k}"' in src]
            method = 'substr-approx'
        missing = [k for k in art_keys if k not in found]
        matches[h] = {'keys_in_script': len(found), 'missing': missing,
                      'method': method}
        if best is None or len(found) >= best['keys_in_script']:
            best = {'commit': h, 'full': h, 'keys_in_script': len(found),
                    'missing': missing, 'method': method}
    print(f'[B6] best: {best}', flush=True)
    assert best['method'] == 'ast-result-dict', \
        f"producer schema-match не точный: {best['method']}"
    # все коммиты с тем же schema-match (TPU-эра)
    tied = [h for h, m in matches.items()
            if m['keys_in_script'] == best['keys_in_script']
            and m['missing'] == best['missing']
            and m['method'] == 'ast-result-dict']

    # ---- 2.1. коммит АРТЕФАКТА (окончательная идентификация) ----
    # results/exp19_destruction.json закоммичен в git (несмотря на
    # .gitignore:47 — закоммичен ДО правила / force); текущая версия на
    # диске обязана совпасть с версией из коммита-продюсера бит-в-бит.
    art_sha_on_disk = sha256(ART19)
    r_art_log = subprocess.run(['git', 'log', '--all',
                                '--format=%h', '--', 'results/exp19_destruction.json'],
                               cwd=ROOT, capture_output=True, text=True)
    art_commits = [c.strip() for c in r_art_log.stdout.strip().splitlines()
                   if c.strip()]
    assert art_commits, 'results/exp19_destruction.json не в git-истории?'
    producer_commit = None
    for c in art_commits:  # от новых к старым
        r = subprocess.run(['git', 'show', f'{c}:results/exp19_destruction.json'],
                           cwd=ROOT, capture_output=True)
        if r.returncode == 0 and \
                hashlib.sha256(r.stdout).hexdigest() == art_sha_on_disk:
            producer_commit = c
            break
    assert producer_commit == EXPECTED_COMMIT, \
        f'коммит артефакта ≠ {EXPECTED_COMMIT}: {producer_commit}'
    # ранняя версия (3da4486) — partial (доказательство эволюции)
    r_partial = subprocess.run(
        ['git', 'show', f'{art_commits[-1]}:results/exp19_destruction.json'],
        cwd=ROOT, capture_output=True, text=True)
    earliest_art_status = json.loads(r_partial.stdout)['status'] \
        if r_partial.returncode == 0 else None
    print(f'[B6] артефакт коммичен в {len(art_commits)} коммитах; '
          f'текущая версия = {producer_commit}; ранняя status = '
          f'{earliest_art_status}', flush=True)

    # assert: продюсер = 72a50df (TZ §2)
    assert best['commit'] == EXPECTED_COMMIT, \
        f"продюсер ≠ {EXPECTED_COMMIT}: {best}"
    assert len(best['missing']) == len(MANUAL_KEYS), \
        f"неожиданные недостающие ключи: {best['missing']}"
    for k in MANUAL_KEYS:
        assert k in best['missing'], f'{k} не в missing? {best["missing"]}'

    # ---- 3. ручные поля: ни одна версия файла не пишет norm_dJ ----
    # устойчивый счёт (NIT-2): git log --format='%H' -S — без фантомного
    # \n (rev-list -S в git 2.56.0 даёт RC=129; git log -S без --format —
    # фантомный \n через пайп)
    print('[B6] git log --format=%H -S norm_dJ по файлу (оба пути)...',
          flush=True)
    r = subprocess.run(['git', 'log', '--all', '--format=%H', '-Snorm_dJ',
                        '--', OLD_PATH, NEW_PATH],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, f'git log -S failed: {r.stderr}'
    commits_with = [c for c in r.stdout.splitlines() if c.strip()]
    assert commits_with == [], \
        f'norm_dJ ВСТРЕЧАЕТСЯ в git-истории файла: {commits_with[:5]}'
    print('[B6] 0 совпадений — подтверждено (ручная реконструкция)', flush=True)

    # первичное доказательство ручной реконструкции: TPU-лог на 72a50df —
    # строка ‖ΔJ‖ совпадает с norm_dJ* артефакта 1:1
    tpu_log = git_show_file(
        EXPECTED_COMMIT,
        'kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log')
    assert tpu_log is not None, 'TPU-лог не найден на 72a50df'
    dl_lines = [ln for ln in tpu_log.splitlines() if '‖ΔJ‖=' in ln]
    assert dl_lines, 'TPU-лог: строка с ‖ΔJ‖ не найдена'
    dl_line = dl_lines[0]
    for v in (art19['norm_dJ'], art19['norm_dJ_gauge'], art19['norm_dJ_diff']):
        assert str(v) in dl_line, \
            f'‖ΔJ‖-строка лога не содержит {v}: {dl_line[:120]}'

    # sha256 продюсера
    prod_src = git_show_file(EXPECTED_COMMIT, OLD_PATH)
    prod_sha = hashlib.sha256(prod_src.encode('utf-8')).hexdigest()
    assert prod_sha == EXPECTED_SHA256, \
        f'sha256 продюсера ≠ TZ: {prod_sha}'
    full_sha = git('rev-parse', EXPECTED_COMMIT).strip()
    assert full_sha.startswith(EXPECTED_COMMIT)

    # v6 (HEAD) — сверка: пишет 6/14 ключей артефакта, схему — нет
    head_src = open(os.path.join(ROOT, NEW_PATH), encoding='utf-8').read()
    assert 'Dose sweep v6' in head_src, 'v6: description не найден'
    for k in ('collapsed', 'directions'):
        assert k in head_src, f'v6: ключ {k} не найден'
    v6_rk = result_keys(head_src)
    assert v6_rk is not None, 'v6: result-dict не найден (ast)'
    v6_written = sorted(k for k in art_keys if k in v6_rk)
    v6_missing = sorted(k for k in art_keys if k not in v6_rk)
    expected_v6 = ['baseline_KL', 'baseline_bridge', 'description',
                   'params', 'scenarios', 'status']
    assert v6_written == expected_v6, \
        f'v6 пишет ключи ≠ ожидаемых 6/14: {v6_written}'
    print(f'[B6] v6 (HEAD): {len(v6_written)}/14 = {v6_written}', flush=True)

    # params/description mismatch (NIT-3): params-дикт артефакта vs dump'а
    # скрипта 72a50df — общий только device; description артефакта —
    # отредактированная версия (дословно в скрипте отсутствует)
    script_params = {'small_model', 'device', 'max_length', 'min_length',
                     'targets_dir'}
    assert set(art19['params'].keys()) & script_params == {'device'}, \
        'params-persechenie ≠ {device}'
    assert art19['description'] not in prod_src, \
        'description артефакта дословно в скрипте — не реконструкция?'

    # ---- 4. эталон и gate ----
    print('[B6] эталон и gate...', flush=True)
    exp16_ref = float(art16['baseline']['bridge'])
    assert abs(exp16_ref - REF_BRIDGE) < 1e-12, \
        f'exp16 baseline.bridge = {exp16_ref} ≠ {REF_BRIDGE}'
    measured = float(art19['baseline_bridge'])
    assert abs(measured - 0.599982738494873) < 1e-12, \
        f'exp19 baseline_bridge = {measured}'
    delta = abs(measured - exp16_ref)
    gate = 'pass' if delta <= TOL else 'fail'
    assert gate == 'pass', f'gate = {gate} (Δ = {delta})'
    pb = float(art19['params']['base_bridge'])
    pb_gate = 'pass' if abs(measured - pb) <= TOL else 'fail'
    assert pb_gate == 'fail', f'params.base_bridge gate = {pb_gate} (ожидал fail)'

    # paper-сверки (grep)
    paper = open(os.path.join(ROOT, 'docs', 'paper.md'), encoding='utf-8').read()
    assert '0.599965' in paper, 'paper: 0.599965 не найдено'
    assert '0.7543' in paper, 'paper: 0.7543 не найдено'
    refexp = open(os.path.join(ROOT, 'docs', 'ref-exp.md'),
                  encoding='utf-8').read()
    assert '0.599965' in refexp, 'ref-exp: 0.599965 не найдено'

    # ---- 5. артефакт ----
    res = {
        'machine': MACHINE,
        'machine_subrevision': MACHINE_SUBREV,
        'experiment': ('E-19: продюсер results/exp19_destruction.json '
                       'идентифицирован git-археологией (disk-only); '
                       'эталон 0.599965 + gate записаны; перезапуск — '
                       'Kaggle TPU (решение заказчика)'),
        'found': True,
        'commit': full_sha,
        'commit_short': EXPECTED_COMMIT,
        'script_path_at_commit': OLD_PATH,
        'script_path_note': ('до reorg d6ab76b (2026-11-16) — старый путь; '
                             'после reorg: experiments/e11_20/'
                             'exp19_destruction.py'),
        'sha256': prod_sha,
        'schema_match': {
            'artifact_keys': len(art_keys),
            'from_script_keys': best['keys_in_script'],
            'producer': best['commit'],
            'tied_commits_same_schema': tied,
            'tie_resolution': (
                f'все коммиты {tied} имеют идентичный schema-match '
                f'({best["keys_in_script"]}/14, те же 4 недостающих ключа) '
                f'— TPU-эра. Продюсер зафиксирован КОММИТОМ АРТЕФАКТА: '
                f'results/exp19_destruction.json закоммичен в {producer_commit}, '
                f'и текущая версия на диске бит-в-бит совпадает с версией '
                f'этого коммита (sha256 {art_sha_on_disk}); ранняя версия '
                f'({art_commits[-1]}) — status="{earliest_art_status}"'),
            'manual_fields': best['missing'],
            'manual_evidence': (
                'git log --all --format=%H -Snorm_dJ по файлу (оба пути) — '
                'пусто (0 строк): ни одна версия git-файла не пишет '
                'norm_dJ/norm_dJ_gauge/norm_dJ_diff/note. Первичное '
                'доказательство: TPU-лог 72a50df '
                '(kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-'
                f'tpu.log) строка «{dl_line.strip()[:110]}» = norm_dJ* '
                'артефакта 1:1. Сообщение 72a50df дословно «…+ reconstruct '
                'JSON from...» (с «...» в сабже; «device crash» в репо '
                'отсутствует). params-дикт и description артефакта не '
                'совпадают по содержимому с dump-диктом скрипта (общий '
                'только device) — тоже признак ручной реконструкции'),
            'all_commits': matches,
        },
        'timeline': tl,
        'v6_head': {
            'commit': '8b4b166 (exp19 v6: dose sweep); HEAD-контент = '
                      '8b4b166 + d9c9102 (audit v4 followups)',
            'description': 'Dose sweep v6',
            'artifact_keys_written_by_v6': v6_written,
            'artifact_keys_missing_in_v6': v6_missing,
            'note': ('v6 (HEAD) не пишет схему артефакта v2: из 14 ключей '
                     'артефакта пишет 6 (с другим содержимым '
                     'description/params), не пишет 8; ни одна версия '
                     'скрипта в git не пишет все 14 (максимум — 72a50df: '
                     '10/14, остальные 4 — ручные)'),
        },
        'baseline_gate': {
            'ref': exp16_ref,
            'ref_source': 'results/exp16_readout_pull.json baseline.bridge '
                          '(step-0; assert)',
            'ref_crosschecks': ['docs/paper.md:597 (0.599965)',
                                'docs/ref-exp.md:1360/1364 (таблица step 0)',
                                'карточка E-19 (strayed:1663)'],
            'measured': measured,
            'measured_source': 'results/exp19_destruction.json '
                               'baseline_bridge (assert)',
            'tol': TOL,
            'delta': delta,
            'gate': gate,
            'params_base_bridge': pb,
            'params_base_bridge_gate': pb_gate,
            'params_base_bridge_explanation': (
                '0.75 = финал exp16 v1 (0.7543, docs/paper.md:597) — эталон '
                'записан КОНЕЧНЫМ значением exp16 вместо step-0 (баг '
                'карточки E-19); «detector calibration check ±0.05» '
                '(description артефакта) проходит против верного эталона '
                '0.599965 (gate=pass), не проходит против params.base_bridge'),
        },
        'rerun_path': {
            'platform': 'kaggle TPU v5e-8',
            'script_restore': f'git show {EXPECTED_COMMIT}:{OLD_PATH}',
            'run_command': 'python3 exp19_v2.py --device xla --dose 0.1 '
                           '--base-bridge 0.599965',
            'params_cli': {'dose': 0.1, 'base_bridge': exp16_ref},
            'params_cli_note': ('без --dose скрипт пойдёт по knee-lookup '
                                'exp16 (FATAL-ветка; прецедент beeaaf9 — '
                                'явная доза снимала этот FATAL)'),
            'params_hardcoded': {
                'pair': '31_23 (last-layer pair, assert в скрипте)',
                'K': '256 (len(token_set))',
                'n_samples': '4 (n_samples = 2 if cpu else 4, L202)',
            },
            'local_cpu': 'infeasible',
            'local_cpu_reason': (
                'note артефакта: "per-token Jacobian '
                '(compute_jacobian_for_tokens) + direct cosine — no [D,D] '
                'analytical, so TPU-viable (exp16/17/18 are not)" — '
                'per-token Якобианы 4B→0.8B, K=256, device=xla'),
            'decision': 'заказчик (Kaggle-очередь B3→B6→K1, ранбук §8)',
        },
        'artifact_exp19': {
            'path': 'results/exp19_destruction.json',
            'sha256': art_sha_on_disk,
            'commit_of_current_version': producer_commit,
            'commits_in_git_history': art_commits,
            'description': art19['description'],
            'params': art19['params'],
            'status': art19['status'],
        },
        'provenance': {
            'script_path': os.path.relpath(os.path.abspath(__file__), ROOT),
            'script_sha256': None,
            'git_commit': git('rev-parse', '--short', 'HEAD').strip(),
            'started_at': started_iso,
            'finished_at': None,
            'duration_s': None,
        },
    }
    res['provenance']['script_sha256'] = sha256(os.path.abspath(__file__))
    res['provenance']['finished_at'] = time.strftime(
        '%Y-%m-%dT%H:%M:%S%z', time.localtime())
    res['provenance']['duration_s'] = round(time.time() - t0, 2)
    dump_json_atomic(res, OUT)
    print(f'[B6] SAVED {OUT}', flush=True)

    # ---- сводка ----
    L = [
        '# STRAYED B6 — E-19: продюсер идентифицирован (git-археология)',
        '',
        f"Machine: **{MACHINE} {MACHINE_SUBREV}** — disk-only (git + "
        f"чтение JSON), без прогонов.",
        '',
        '## Ключевой результат',
        '',
        f"- **Продюсер найден**: commit `{EXPECTED_COMMIT}` "
        f"({full_sha}), путь `{OLD_PATH}` (до reorg d6ab76b), "
        f"sha256 `{prod_sha}`.",
        f"- **Schema-match: {best['keys_in_script']}/14** ключей артефакта "
        f"производит скрипт 72a50df (ast-result-dict); **4 ключа — ручная "
        f"реконструкция** из TPU-лога: {', '.join(MANUAL_KEYS)} (git "
        f"log --format=%H -Snorm_dJ по файлу — пусто (0 строк); TPU-лог 72a50df "
        f"‖ΔJ‖-строка = norm_dJ* 1:1; сообщение 72a50df «reconstruct JSON "
        f"from...»).",
        f"- **Эталон + gate**: ref = {exp16_ref} (exp16_readout_pull.json "
        f"baseline.bridge), measured = {measured} (exp19 baseline_bridge), "
        f"Δ = {delta:.2e} ≤ 0.05 → **gate = pass**. params.base_bridge = "
        f"{pb} → **fail** (0.75 = финал exp16 v1, 0.7543 — docs/paper.md:597; "
        f"баг карточки: эталон записан конечным значением).",
        f"- **v6 (HEAD) не пишет схему артефакта**: из 14 ключей пишет "
        f"{len(v6_written)} ({', '.join(v6_written)} — с другим содержимым "
        f"description/params), не пишет 8; ни одна версия скрипта в git не "
        f"пишет все 14 — факт карточки E-19 подтверждён.",
        f"- **Результат**: found = true; **перезапуск — Kaggle TPU** "
        f"(per-token Якобианы 4B→0.8B, K=256, xla; локально infeasible) — "
        f'решение заказчика (Kaggle-очередь B3→B6→K1).',
        '',
        '## Timeline файла (git log --all --follow)',
        '',
    ]
    for t in tl:
        L.append(f"- `{t['commit']}` ({t['date']}): {t['short']}")
    L += [
        '',
        '## Строки для заказчика (канон не тронут)',
        '',
        '- `docs/strayed_experiments.md` (карточка E-19, «Что делать»): '
        'п.1 — продюсер идентифицирован (72a50df, 10/14 ключей, 4 — '
        'ручная реконструкция); перезапуск — решение заказчика (Kaggle TPU). '
        'п.2 — эталон 0.599965 + gate = pass записаны в артефакт. '
        'п.3 — карточки в ref-exp нет — заводит заказчик.',
        '- `docs/paper.md`:89 (P3, Exp 19 — гипотеза), :801 (exp16/exp19 '
        'не сопоставимы — разная сборка) — противоречий с найденным нет; '
        'числа 0.599965/0.7543 — :597.',
        '- `docs/ref-exp.md`:1360/1364 — «база при ΔW=0: bridge=0.599965 '
        '(= exp19 baseline — совпадает)» — согласуется с gate=pass.',
        '- `results/exp19_destruction.json` — store не тронут (AGENTS p.10).',
        '',
        '## Провенанс',
        '',
        f"- artifact exp19 sha256: {res['artifact_exp19']['sha256'][:16]}…",
        f"- script_sha256 (B6): {res['provenance']['script_sha256'][:16]}…",
        f"- git_commit: {res['provenance']['git_commit']}",
        f"- started/finished: {res['provenance']['started_at']} / "
        f"{res['provenance']['finished_at']}, "
        f"{res['provenance']['duration_s']}s",
        '',
        '## Отчёт о диффе (runbook п.10)',
        '',
        'Канон не тронут. Свои файлы: b6_exp19_provenance.py, '
        'results/exp19_provenance.json, эта сводка. '
        'git status --short (момент прогона; numstat — при коммите):',
        '```',
        subprocess.run(
            ['git', 'status', '--short',
             os.path.relpath(os.path.abspath(__file__), ROOT),
             os.path.relpath(OUT, ROOT),
             os.path.relpath(SUMMARY, ROOT)],
            cwd=ROOT, capture_output=True, text=True).stdout.rstrip(),
        '```',
        '',
        'B6_DONE',
    ]
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    print(json.dumps({
        'found': True,
        'commit': EXPECTED_COMMIT,
        'gate': gate,
        'delta': delta,
    }, ensure_ascii=False))
    print('B6_DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
