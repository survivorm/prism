#!/usr/bin/env python3
"""Разовая выгрузка уникальных (не-кэшевых) артефактов results/ в HF dataset repo.

Пишет /tmp/hf_upload_manifest.json (путь, размер, sha256_16, hf_path, revision) — источник для
artifacts/registry.json. Регенерируемые кэши (*_jcache*, P1_own/P2_corpus/P3_rnull/P4_T*,
tokenizer.json, gen_AT_C*) НЕ выгружаются (docs/ARTIFACTS_STORAGE.md §6).
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "survivor-m/prism-artifacts"

FILES = [
    "results/exp48b_lfm3_gen_kinematics.npz",
    "results/exp16_lm_head_final.pt",
    "results/AT0/store/f7cc011ef856a6dc.json",
    "results/AT0/store/5b05537017013a4f.json",
    "results/AT0/store/de81c922bc71a71b.json",
    "results/AT0/store/d884e197539b85a9.json",
    "results/AT0/store/23281c64cc418ff1.json",
    "results/AT0/store/1af1e9f3c1f14ba8.json",
    "results/e52_4b/exp47b_gen_kinematics.npz",
    "results/exp45b_leaf_table.npz",
    "results/r52d_q08_int2/exp47b_gen_kinematics.npz",
    "results/r52d_q08_int4/exp47b_gen_kinematics.npz",
    "results/exp16_deltas/exp16_dW_snapshots.pt",
    "results/exp38g_jlens/lens.pt",
    "results/AT2b/AT2b.json",
    "results/AT2c/AT2c.json",
    "results/AT2/AT2.json",
    "results/AT8/AT8_2_R2_store.json",
    "results/AT8/AT8_2_R2_series.npz",
    "results/exp36_gauge_anatomy.json",
    "results/e69c/lora_r16.pt",
] + [f"results/e52_4b/exp47b_gen_kinematics/{d}_{i}_V.npy"
     for d in ("chat", "code", "math", "wiki") for i in range(4)]


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=REPO, repo_type="dataset", private=False, exist_ok=True)
    print("repo:", REPO, flush=True)
    man = []
    for rel in FILES:
        p = ROOT / rel
        if not p.exists():
            print("НЕТ:", rel, flush=True)
            continue
        hf_path = rel.replace("results/", "", 1)
        try:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=hf_path, repo_id=REPO,
                            repo_type="dataset")
            rev = api.dataset_info(REPO).sha
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {rel}: {type(e).__name__}: {e}", flush=True)
            continue
        rec = dict(local_path=rel, size=p.stat().st_size, sha256_16=sha16(p),
                   hf_path=hf_path, hf_revision=rev)
        man.append(rec)
        Path("/tmp/hf_upload_manifest.json").write_text(
            json.dumps(dict(repo=REPO, items=man), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"OK {rel} ({p.stat().st_size/1e6:.1f}MB) sha {rec['sha256_16']}", flush=True)
    print("HF_UPLOAD_DONE", len(man), "файлов", flush=True)


if __name__ == "__main__":
    sys.exit(main())
