#!/usr/bin/env python3
"""TB7b exp125: disk-only claim-ревизия r3.1 (внешнее ревью B, REVISE, 08.12).

Ничего не пересчитывает по модели: читает опубликованный артефакт r3 (sha проверяется
assert'ом) и выносит ВЕРДИКТЫ по правилам, записанным ДО данных в спеке r2.4:
  1) q4: ratio ∈ (2.5, 9.1] → «находка (метод не сходит), требует новой спеки» —
     в r3-артефакте был только ratio+rule без verdict (замечание B1/Q4);
  2) claim.replication.status = SINGLE_METHOD с reason/budget/next_step (Р-4/Р-8,
     замечание B4): bootstrap не канал (Р-5), NLL не заявлен, A=один канал,
     E без позитивного контроля.
Оригинальный артефакт НЕ изменяется (правило 10): вердикт — отдельный claim-файл,
самообъясняющий, с провенансом.base = results/E16s/exp125_sb6_tb7b_ladder_r3.json
out  = results/E16s/exp125_sb6_tb7b_ladder_r3_claim.json
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.artifact_io import dump_json_atomic  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "results/E16s/exp125_sb6_tb7b_ladder_r3.json"
BASE_SHA = "24dbbdb1c84e108c2c46ed901bae291f715903e627633bbf18fa60edd006aedd"
REV_A = REPO / "docs/dynamic/SB6_TB7B_LADDER_RUN_REVIEW_A.md"
REV_B = REPO / "docs/dynamic/SB6_TB7B_LADDER_RUN_REVIEW_B.md"
OUT = REPO / "results/E16s/exp125_sb6_tb7b_ladder_r3_claim.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    got = sha(BASE)
    assert got == BASE_SHA, f"BASE_SHA_MISMATCH: {got}"
    base = json.loads(BASE.read_text())
    q4 = base["q4"]
    ratio = float(q4["unified_ratio_rtn4_gptq4"])
    # правило сп. r2.4 (ДО данных): (2.5, 9.1] → находка; вне — согласование
    if 2.5 < ratio <= 9.1:
        verdict_q4 = ("находка: метод не сходит с кросс-пайплайном exp45 "
                      f"({ratio:.4f}× против 9.1×); требуется новая спека "
                      "(TB7c: та же лестница в практической конфигурации)")
    elif ratio <= 2.5:
        verdict_q4 = "согласование: методы сходятся в порядке величин"
    else:
        verdict_q4 = "расхождение в большую сторону — требует разбора"
    claim = {
        "claim": {
            "experiment": "exp125_tb7b_ladder_r3",
            "machine": "sb6_tb7b_ladder",
            "machine_subrevision": "r3.1-claim-disk-only",
            "base_artifact": str(BASE.relative_to(REPO)),
            "base_artifact_sha256": BASE_SHA,
            "script_sha": sha(Path(__file__).resolve()),
            "reviews": {
                "A": {"file": str(REV_A.relative_to(REPO)), "sha256": sha(REV_A),
                      "verdict": "PASS"},
                "B": {"file": str(REV_B.relative_to(REPO)), "sha256": sha(REV_B),
                      "verdict": "REVISE (закрыт этим файлом: q4-verdict + claim)"},
            },
            "q4": {**q4, "verdict": verdict_q4,
                   "verdict_source": "правило спеки SB6_TB7B_OFFLINE_LADDER.md r2.4 §2 Q4, "
                                     "вычислено disk-only из base.q4 без перепрогона"},
            "replication": {
                "status": "SINGLE_METHOD",
                "reason": ("Арифметика и гейты внешне подтверждены (ревью A/B), но по Р-5 "
                           "bootstrap-CI внутри одного измерения — не канал; NLL в этом "
                           "объекте не заявлен (в сторе нет id-токенов); KL+JSD+agree@1 — "
                           "один readout-канал; E-контроли (randd/permd) только нулевого "
                           "типа, позитивного контроля с предзаписанным не-нулём нет."),
                "budget": ("минимальный C-канал: пилот-механизмом (512 позиций) split "
                           "чёткие/нечёткие документы со сверкой знака ρ_method(b2) — "
                           "минуты, не 1.7 ч; per-doc массив KL в артефакт — следующая "
                           "ревизия машины (нулевая добавочная стоимость)."),
                "next_step": "exp125-r4: повторный прогон head-машины с per-doc KL в "
                             "артефакте + C-сплит (после закрытия TB7c, очередь CPU)",
            },
        },
    }
    dump_json_atomic(OUT, claim)
    print(f"[claim] written {OUT}")
    print(f"[claim] q4 verdict: {verdict_q4}")
    print("TB7B_CLAIM_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
