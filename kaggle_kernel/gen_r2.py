#!/usr/bin/env python3
"""gen_r2.py — генератор B3 r2 split-run (addendum r2.1 §2).

Usage: python gen_r2.py <phase> <expected_sha> <out_dir>
  phase:        s1 | s2
  expected_sha: s2 — sha256 b3_J_s1.pt (SHA_S1, введён оператором после COMPLETE s1);
                s1 — произвольный placeholder (константа в s1 не используется)
  out_dir:      каталог, куда пишутся script.py + kernel-metadata.json

Один исходник: kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py.
Подстановка: PHASE, EXPECTED_S1_SHA, SOURCE_SHA256 (sha256 исходника — gen считает на лету).
s1: dataset_sources = [prism-b2-pool] (pool-файлы).
s2: dataset_sources = [prism-b2-pool, prism-b3-s1out] (pool для doc-идов + b3_J_s1.pt).
Скрипт в git; на Kaggle идёт только сгенерированный out_dir.
"""
import hashlib
import json
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "kernel-exp8-svd-tpu", "exp8_svd.py")
PLACEHOLDERS = ("__PHASE__", "__EXPECTED_S1_SHA__", "__SOURCE_SHA256__")
S1OUT = "voroninmichael/prism-b3-s1out"
POOL = "voroninmichael/prism-b2-pool"


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: gen_r2.py <phase: s1|s2> <expected_sha> <out_dir>")
    phase, expected_sha, out_dir = sys.argv[1:4]
    if phase not in ("s1", "s2"):
        sys.exit(f"phase: {phase!r} (s1|s2)")
    if not (len(expected_sha) == 64 and all(c in "0123456789abcdef" for c in expected_sha)) \
            and not (phase == "s1" and expected_sha == "unused_s1"):
        sys.exit(f"expected_sha: 64 hex (s1: 'unused_s1')")
    src = open(SRC, encoding="utf-8").read()
    for ph in PLACEHOLDERS:
        n = src.count(ph)
        if n != 1:
            sys.exit(f"placeholder {ph} count != 1: {n} (source: {SRC})")
    source_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    out = src.replace("__PHASE__", phase) \
             .replace("__EXPECTED_S1_SHA__", expected_sha) \
             .replace("__SOURCE_SHA256__", source_sha)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "script.py"), "w", encoding="utf-8") as f:
        f.write(out)
    ds = [POOL] if phase == "s1" else [POOL, S1OUT]
    meta = {
        "id": f"voroninmichael/prism-b3-{phase}",   # addendum §2: slug prism-b3-s1 / prism-b3-s2
        "title": f"Prism: b3-{phase}",              # title резолвится в slug (Kaggle clean-URL)
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "true",
        "enable_internet": "true",
        "dataset_sources": ds,
    }
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"GEN_OK phase={phase} source_sha256={source_sha} dataset_sources={ds} out={out_dir}")


if __name__ == "__main__":
    main()
