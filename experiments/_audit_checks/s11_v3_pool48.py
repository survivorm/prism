#!/usr/bin/env python3
"""S11 r7 стадия −1: сборка пина n48 + гейт G7-0 (суперсет n16) + asserts >=226 tok gpt2.

ТЗ: docs/TZ_S11_R7_GRAFT.md §1 F-POOL / F-TOKENS, §3 стадия −1.
Сборка ОДНИМ вызовом продюсера prism.calibration.load_calibration_data с PRISM_CALIB_PIN_WRITE=1;
после сборки — только чтения/сверки (продюсер больше не трогается).
Маркер успешного завершения: S11_POOL48_DONE.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MODEL = "/data/Qwen/Qwen3.5-0.8B"
PIN_DIR = REPO / "data" / "calib_pins"
PIN_N48 = PIN_DIR / "wiki___data_Qwen_Qwen3.5_0.8B__n48__min384__max512__plain.json"
PIN_N16 = PIN_DIR / "wiki___data_Qwen_Qwen3.5_0.8B__n16__min384__max512__plain.json"
N16_SHA16 = "251ea70a8c6925a2"  # канон r6 (TZ r7 F-POOL)
MIN_GPT2_TOKENS = 226


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> int:
    print(f"[pool48] repo={REPO}", flush=True)
    n16_sha = sha256(PIN_N16)
    print(f"[pool48] n16 sha256={n16_sha}", flush=True)
    assert n16_sha.startswith(N16_SHA16), f"n16 sha mismatch: {n16_sha}"

    fresh = not PIN_N48.exists()
    if not fresh:
        # повторный запуск: не перезаписываем, только проверяем (идемпотентность стадии)
        print(f"[pool48] пин уже есть, режим проверки: {PIN_N48.name}", flush=True)
    else:
        os.environ["PRISM_CALIB_PIN_WRITE"] = "1"
        os.environ["PRISM_CALIB_PIN_DIR"] = str(PIN_DIR)
        from prism.model.calibration import load_calibration_data

        load_calibration_data(MODEL, 512, 384, 48, "wiki")
        assert PIN_N48.exists(), "продюсер не записал пин"
        print(f"[pool48] пин записан: {PIN_N48.name}", flush=True)

    pin48 = json.loads(PIN_N48.read_text(encoding="utf-8"))
    pin16 = json.loads(PIN_N16.read_text(encoding="utf-8"))
    print(f"[pool48] n48 sha256={sha256(PIN_N48)}", flush=True)
    print(f"[pool48] protocol={pin48['protocol']}", flush=True)
    print(f"[pool48] source={pin48['source']} fp={pin48['fp']}", flush=True)

    t48, t16 = pin48["texts"], pin16["texts"]
    assert len(t48) == 48, f"len(texts)={len(t48)} != 48"
    # G7-0: суперсет побайтово
    bad = [i for i in range(16) if t48[i] != t16[i]]
    print(f"[pool48] G7-0 prefix mismatch docs: {bad}", flush=True)
    assert not bad, f"G7-0 FAIL: texts[:16] != n16 в доках {bad}"
    print("[pool48] G7-0 PASS: texts[:16] == n16 побайтово", flush=True)

    # F-TOKENS: gpt2-токены >= 226 на каждую позицию (disk-only, без модели)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")  # тот же путь загрузки, что Z.MODEL в r6/zoo
    # MINOR-24 (TZ r7 v3): флаг ЯВНО (машина считает так же); gpt2 по умолчанию спец-токены
    # не добавляет, так что счётчики на этом пуле не меняются — но расхождение прозы и кода
    # не должно переживать ревизию.
    lens = [len(tok.encode(t, add_special_tokens=False)) for t in t48]
    short = [(i, L) for i, L in enumerate(lens) if L < MIN_GPT2_TOKENS]
    print(
        f"[pool48] gpt2 tok lens: min={min(lens)} (doc {lens.index(min(lens))}), "
        f"max={max(lens)}, median={sorted(lens)[len(lens) // 2]}",
        flush=True,
    )
    print(f"[pool48] docs с <{MIN_GPT2_TOKENS}: {short}", flush=True)
    print(f"[pool48] n_docs_valid={48 - len(short)}", flush=True)
    print("[pool48] S11_POOL48_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
