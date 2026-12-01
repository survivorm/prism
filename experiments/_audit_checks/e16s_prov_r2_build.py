#!/usr/bin/env python3
"""E16S r2 шаг 1 — провенанс (B1/N1/N5), TZ_E16S_R2_FIX.md §1.1—§1.7.

Делает ровно:
  * проверяет, что пять логов лежат в logs/E16s/ (§1.0);
  * ищет минимальный префикс N: md5(log[:N]) == trackio.log_md5_at_artifact (§1.4);
  * пишет аддитивные носители results/E16s/<name>_r2_prov.json (§1.2/§1.3) —
    СТАРЫЕ ФАЙЛЫ НЕ ПЕРЕЗАПИСЫВАЕТСЯ ни в одном branch;
  * пишет results/E16s/manifest.json (§1.7);
  * исполняет Q_prov (§1.5) и Q_num (§1.6) и печатает verdict'ы числом (§1.6 FAIL => INSTRUMENT_DEFECT).

tz_sha256 (§1.4): sha256(git show <rev>:docs/dynamic/TZ_E16s.md), <rev> — последний коммит с
committer-date <= started_at артефакта. Считается двумя чтениями (по истории файла TZ и по всей
истории HEAD) и они обязаны сойтись по sha файла, иначе STOP.
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.artifact_io import dump_json_atomic  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TZ = "docs/dynamic/TZ_E16s.md"
SCRIPT_REPLAY = "experiments/e16/e16s_replay.py"
SCRIPT_TOTALITY = "experiments/_audit_checks/e16s_machine_totality.py"
LOG_DIR = "logs/E16s"

# артефакт -> лог (§1.0). Пять объектов мандата провенанса шага 1.
PAIRS = [
    ("replay_r1", "e16s_p1_replay.log"),
    ("replay_r2", "e16s_p1_replay_r2.log"),
    ("p1_teacher_r1", "e16s_p1_teacher.log"),
    ("p1_teacher_r2", "e16s_p1_teacher_r2.log"),
    ("p1b_r2", "e16s_p1b_r2.log"),
]
# §1.6: внешний якорь (12 hex) -> файл ревью, в котором он опубликован (B-R3-1).
ANCHORS = {
    "replay_r2": ("a6fc7b4d924a", "docs/dynamic/E16S_P1_REVIEW_r1.md"),
    "p1b_r2": ("3e03a00317d6", "docs/dynamic/E16S_P1_REVIEW_r1.md"),
    "p1_teacher_r2": ("d0c73fb60cdf", "docs/dynamic/E16S_P1_REVIEW_r1.md"),
    "replay_r1": ("86d2cfd09d3f", "docs/dynamic/TZ_E16S_R2_REVIEW_R2.md"),
    "p1_teacher_r1": ("59926e1e9201", "docs/dynamic/TZ_E16S_R2_REVIEW_R2.md"),
    "tokenset_reduction_probe_r4": ("f00124a37d82", "docs/dynamic/TZ_E16S_R2_REVIEW_R2.md"),
}
# поля, которые шаг 1 добавляет к копии старого артефакта (deep-equal проверяет остальные)
ADDED = ["script_sha256", "tz_sha256", "tz_rev", "log_path", "log_md5_final",
         "log_md5_rule", "log_md5_rule_n", "source_artifact", "source_artifact_sha256",
         "prov_artifact"]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(REPO, p).read_bytes())


def md5_file(p):
    return hashlib.md5(Path(REPO, p).read_bytes()).hexdigest()


def git_show(rev, path):
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{path}"],
                       capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"STOP: git show {rev}:{path} failed: {r.stderr.decode()[:200]}")
    return r.stdout


def find_n(log_bytes, want_md5):
    """Минимальный N (1..len) с md5(prefix)==want_md5, иначе None (NO_MATCH)."""
    for n in range(1, len(log_bytes) + 1):
        if hashlib.md5(log_bytes[:n]).hexdigest() == want_md5:
            return n
    return None


def tz_rev_for(started_at):
    """(rev_short, tz_sha, rev_global_short, same_sha: bool) по §1.4, двумя чтениями."""
    ts = time.mktime(dt.datetime.fromisoformat(started_at).timetuple())
    log = subprocess.run(["git", "-C", str(REPO), "log", "--format=%H %ct", "--", TZ],
                         capture_output=True, text=True).stdout.split("\n")
    rev = None
    for line in log:
        if not line.strip():
            continue
        h, ct = line.split()
        if float(ct) <= ts:
            rev = h
            break
    if rev is None:
        raise SystemExit(f"STOP: нет коммита TZ с committer-date <= {started_at}")
    all_log = subprocess.run(["git", "-C", str(REPO), "log", "--format=%H %ct"],
                             capture_output=True, text=True).stdout.split("\n")
    rev_g = None
    for line in all_log:
        if not line.strip():
            continue
        h, ct = line.split()
        if float(ct) <= ts:
            rev_g = h
            break
    sha_f = sha256_bytes(git_show(rev, TZ))
    same = sha256_bytes(git_show(rev_g, TZ)) == sha_f
    return rev[:11], sha_f, rev_g[:11], same


def main():
    print(f"script_sha256 {SCRIPT_REPLAY} = {sha256_file(SCRIPT_REPLAY)}")
    rows, manifest = [], {}
    g_num = {"a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0, "g": 0}
    fails = []

    for name, log_name in PAIRS:
        src_rel = f"results/E16s/{name}.json"
        prov_name = f"{name}_r2_prov.json"
        prov_rel = f"results/E16s/{prov_name}"
        log_rel = f"{LOG_DIR}/{log_name}"
        pre = json.loads(Path(REPO, src_rel).read_text())
        log_p = Path(REPO, log_rel)
        if not log_p.is_file():
            fails.append(f"MISSING log {log_rel}")
            continue
        log_b = log_p.read_bytes()
        at = (pre.get("trackio") or {}).get("log_md5_at_artifact")
        n = find_n(log_b, at) if at else None
        rev, tz_sha, rev_g, same = tz_rev_for(pre["started_at"])
        assert same, f"STOP {name}: два чтения §1.4 разошлись по sha({TZ})"
        assert rev_g == rev or sha256_bytes(git_show(rev_g, TZ)) == sha256_bytes(git_show(rev, TZ))
        src_sha_head = sha256_bytes(git_show("HEAD", src_rel))
        assert sha256_file(src_rel) == src_sha_head, f"STOP {name}: working tree != HEAD"

        prov = json.loads(json.dumps(pre))  # точная копия старого содержимого
        prov["script_sha256"] = sha256_file(SCRIPT_REPLAY)
        prov["tz_sha256"] = tz_sha
        prov["tz_rev"] = rev
        prov["log_path"] = log_rel
        prov["log_md5_final"] = hashlib.md5(log_b).hexdigest()
        prov["log_md5_rule"] = (
            "md5 первых log_md5_rule_n байт файла log_path, прочитанных при записи артефакта; "
            f"N={n} публикуется полем log_md5_rule_n; значение лежит в trackio.log_md5_at_artifact; "
            "маркер DONE входит только в log_md5_final")
        prov["log_md5_rule_n"] = n if n is not None else "NO_MATCH"
        prov["source_artifact"] = src_rel
        prov["source_artifact_sha256"] = src_sha_head
        prov["prov_artifact"] = prov_rel
        dump_json_atomic(prov, Path(REPO, prov_rel))
        assert sha256_file(src_rel) == src_sha_head, f"STOP {name}: source файл изменился после записи"

        prov_sha = sha256_file(prov_rel)
        manifest[name] = {
            "source_artifact": src_rel,
            "source_artifact_sha256": src_sha_head,
            "prov_artifact": prov_rel,
            "sha256": prov_sha,
            "script_sha256": prov["script_sha256"],
            "tz_sha256": tz_sha,
            "tz_rev": rev,
            "log_path": log_rel,
            "log_md5_final": prov["log_md5_final"],
            "log_md5_rule_n": prov["log_md5_rule_n"],
            "machine": pre.get("machine"),
            "machine_subrevision": pre.get("machine_subrevision"),
            "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        rows.append((name, src_sha_head[:12], prov_sha[:12], rev, log_name, n,
                     prov["log_md5_final"]))

        # --- Q_prov (§1.5) / Q_num (§1.6) по этому объекту, числом ---
        m = manifest[name]
        post = json.loads(Path(REPO, prov_rel).read_text())
        g_num["a"] += int(prov_sha == m["sha256"])
        g_num["b"] += int(prov["script_sha256"] == sha256_file(SCRIPT_REPLAY))
        g_num["c"] += int(tz_sha == sha256_bytes(git_show("1877ddef", TZ)))
        g_num["d"] += int(src_sha_head == sha256_bytes(git_show("HEAD", src_rel)))
        g_num["e"] += int(all(post.get(k) == pre.get(k) for k in pre if k not in ADDED)
                          and set(pre) - set(ADDED) <= set(post))
        g_num["f"] += int(n is not None and hashlib.md5(log_b[:n]).hexdigest() == at)
        g_num["g"] += int(prov["log_md5_final"] == md5_file(log_rel))
        anchor, rfile = ANCHORS[name]
        if sha256_file(src_rel)[:12] != anchor:
            fails.append(f"ANCHOR-MISMATCH {name}: head12 != {anchor}")
        if anchor not in Path(REPO, rfile).read_text():
            fails.append(f"ANCHOR-NOT-IN-REVIEW {name}: {anchor} not in {rfile}")

    dump_json_atomic(manifest, Path(REPO, "results/E16s/manifest.json"))
    print("\nname               src_sha12    prov_sha12   tz_rev      log                        N    log_md5_final")
    for r in rows:
        print(f"{r[0]:<17} {r[1]}  {r[2]}  {r[3]:<10}  {r[4]:<25} {str(r[5]):<5} {r[6]}")
    print("\nQ_prov/Q_num счётчики (каждый обязан быть 5):")
    for k, v in g_num.items():
        print(f"  {k}: {v}")
    print("manifest objects:", len(manifest))
    print("FAILS:", fails if fails else "none")
    bad = [k for k, v in g_num.items() if v != len(PAIRS)]
    print("VERDICT:", "INSTRUMENT_DEFECT" if (bad or fails) else "PROV_OK")
    print("E16S_PROV_BUILD_DONE")


if __name__ == "__main__":
    main()
