"""M2 (strayed-2): реестр нулей/шумовых полов — сборка из артефактов с assert на источник.

Зачем. В 47 записях strayed систематический класс CL2: нули и шумовые полы
считаются по-разному в разных карточках, а иногда цитируются из ad-hoc-сессий
(случаи E-38c «0.051» и E-32r.3 «1.556» — числа не воспроизвелись). Правило
итерации 2 (§5 ТЗ): каждый новый/переписанный вердикт обязан ссылаться на
запись этого реестра, а число в записи берётся из артефакта с assert, а не из
текста карточки.

Что делает. Для каждого нуля: (1) читает артефакт-источник, (2) assert'ом
сверяет число с ожидаемым (если артефакт поехал — падаем громко, а не пишем
тихо другое число), (3) пишет запись с полями: id, quantity, null_value,
statistic, unit, applies_to, params, source {path, field}, note, horizon
(«чем нуль НЕ является»).

Запуск: .venv/bin/python experiments/_audit_checks/build_null_registry.py
Выход:  results/_audit_checks/null_registry.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

AUDIT = os.path.join(ROOT, "results/_audit_checks/audit_checks.json")
REVIEW_A = os.path.join(ROOT, "docs/dynamic/TZ_STRAYED2_REVIEW_A.md")
OUT = os.path.join(ROOT, "results/_audit_checks/null_registry.json")
SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def close(a, b, rel=1e-3):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def main():
    audit = json.load(open(AUDIT))["checks"]
    nulls = []

    # --- 1. Пол матричного косинуса F = 1/sqrt(r_eff(K+D-r_eff)) -----------------
    c2 = audit["C2_cosine_floor"]
    assert c2["params"]["K"] == 64 and c2["params"]["D"] == 1024, c2["params"]
    F16, F28, F32 = (c2["r=16"]["F_analytic"], c2["r=28"]["F_analytic"], c2["r=32"]["F_analytic"])
    for r, val in ((16, F16), (28, F28), (32, F32)):
        assert close(val, 1.0 / math.sqrt(r * (64 + 1024 - r)), 1e-9), (r, val)
    assert close(F16, 0.007636, 2e-3) and close(F28, 0.005805, 2e-3) and close(F32, 0.005440, 2e-3)
    nulls.append({
        "id": "N1_matrix_cosine_floor_F",
        "quantity": "jacobian cosine / C_b / C_F (матричный косинус K x D)",
        "null_value": {"r=16": F16, "r=28": F28, "r=32": F32},
        "formula": "F = 1/sqrt(r_eff*(K+D-r_eff))",
        "statistic": "sd одного дро (не SE среднего)",
        "unit": "cosine",
        "applies_to": ["E-0.1", "E-27.5/27.6", "A1"],
        "params": {"K": 64, "D": 1024, "n_draws": 400, "r_eff_range": [24.4, 31.6]},
        "source": {"path": "results/_audit_checks/audit_checks.json",
                   "field": "checks.C2_cosine_floor.r=*/F_analytic"},
        "note": "для среднего по n парам строгое сравнение идёт с F/sqrt(n); "
                "F - масштаб одного дро",
        "not_applies_to": "матричный косинус НЕ сравнивать с 1/sqrt(D)=0.03125 (это пол пары векторов, "
                          "размерность не та; источник E-0.1 завышал вердикты в 4-8x)",
    })

    # --- 2. Пол косинуса пары векторов 1/sqrt(D) --------------------------------
    f_pair = c2["params"]["F_1_over_sqrtD"]
    assert close(f_pair, 1.0 / math.sqrt(1024), 1e-12), f_pair
    nulls.append({
        "id": "N2_pair_vector_cosine_floor",
        "quantity": "cos одной пары векторов длины D",
        "null_value": f_pair,
        "formula": "1/sqrt(D)",
        "statistic": "sd (для одного дро)",
        "unit": "cosine",
        "applies_to": ["column-wise cos на positional-базисе (E-31 follow-up)", "A2"],
        "params": {"D": 1024},
        "source": {"path": "results/_audit_checks/audit_checks.json",
                   "field": "checks.C2_cosine_floor.params.F_1_over_sqrtD"},
        "note": "нуль именно для ОДНОГО вектора против одного; на матрицы не переносится (см. N1)",
        "not_applies_to": "матричный косинус, средние по позициям без поправки на зависимость",
    })

    # --- 3. Нуль rho_gf на случайном J (оператор P(JJ^T)P) ----------------------
    c4 = audit["C4_rho_null_random_j"]
    mu_uni, sd_uni = c4["p_uniform"]["mean"], c4["p_uniform"]["sd"]
    mu_dir, sd_dir = c4["p_dirichlet"]["mean"], c4["p_dirichlet"]["sd"]
    assert close(mu_uni, 0.0322, 2e-3), mu_uni
    assert close(mu_dir, 0.0201, 5e-3), mu_dir
    assert c4["params"]["n_draws"] == 50
    nulls.append({
        "id": "N3_rho_gf_operator_random_J",
        "quantity": "rho_gf (E-30/E-34: остаток оператора P(JJ^T)P)",
        "null_value": {"p_uniform": mu_uni, "p_dirichlet": mu_dir},
        "null_sd": {"p_uniform": sd_uni, "p_dirichlet": sd_dir},
        "statistic": "mean по 50 дро, sd по дро (не SE)",
        "unit": "rho",
        "applies_to": ["E-30", "E-30b", "E-34"],
        "params": {"K": 128, "D": 1024, "n_draws": 50},
        "source": {"path": "results/_audit_checks/audit_checks.json",
                   "field": "checks.C4_rho_null_random_j.p_*/mean|sd"},
        "note": "наблюдаемое rho_gf 0.064-0.069 = 2.1-3.3x нуля в зависимости от gauge; "
                "прежняя редакция цитировала 0.023 (в audit_claim) - заменено",
        "supersedes": {"value": 0.023, "why": "не воспроизвелось, была одна цифра без gauge-разброса"},
    })

    # --- 4. Нуль гейта вырожденности E-38c (min_ratio_t) ------------------------
    c5 = audit["C5_degeneracy_noise"]
    m = c5["matched_statistic"]
    assert close(m["median"], 0.1858, 5e-3), m["median"]
    obs = m["observed_real_min_ratio_t"]
    assert len(obs) == 6 and max(obs) < m["q01"], (obs, m["q01"])
    nulls.append({
        "id": "N4_degeneracy_min_ratio_t",
        "quantity": "min_t gap_min(t)/eps(t) — гейт near-degeneracy [M-4] (E-38c)",
        "null_value": m["median"],
        "null_dist": {"q01": m["q01"], "q05": m["q05"], "q95": m["q95"], "q99": m["q99"]},
        "statistic": "медиана согласованной статистики по 2000 симуляциям (min по 64 t, медиана по 32 докам)",
        "unit": "ratio (безразмерно)",
        "applies_to": ["E-38c", "A6"],
        "params": c5["params"],
        "observed": obs,
        "source": {"path": "results/_audit_checks/audit_checks.json",
                   "field": "checks.C5_degeneracy_noise.matched_statistic"},
        "note": "наблюдаемые 0.071-0.089 лежат НИЖЕ q01 нуля => поле вырожденнее случайной матрицы "
                "той же формы (не 'шум'), вердикт r2 сохранён",
        "supersedes": {"value": 0.051, "why": "ad-hoc число не воспроизвелось (audit_claim C5)"},
    })

    # --- 5. Нуль overlap двух случайных подпространств (r=8, K=64) --------------
    c3 = audit["C3_overlap_null"]
    assert close(c3["mean"], c3["analytic_r_over_K"], 2e-2), (c3["mean"], c3["analytic_r_over_K"])
    nulls.append({
        "id": "N5_overlap_random_subspaces_r8_K64",
        "quantity": "overlap (нормированное пересечение) двух независимых случайных подпространств",
        "null_value": c3["mean"], "null_sd": c3["sd"],
        "analytic": c3["analytic_r_over_K"],
        "statistic": "mean по 2000 дро", "unit": "overlap (доля)",
        "applies_to": ["E-38g", "E-38d"],
        "params": c3["params"],
        "source": {"path": "results/_audit_checks/audit_checks.json",
                   "field": "checks.C3_overlap_null"},
        "note": "overlap ~ r/K при независимости: 'малое' число без сравнения с этим нулём не значит 'дизъюнктно'",
        "not_applies_to": "не путать с парой (12,102) — там нуль 0.0995 (N6)",
    })

    # --- 6. Нуль overlap для (r1=12, r2=102) — тот случай, что в E-38g ----------
    c7 = audit["C7_subspace_overlap_null"]
    n = c7["null"]
    assert close(n["mean"], c7["analytic_r2_over_D"], 2e-2), (n["mean"], c7["analytic_r2_over_D"])
    assert close(c7["observed_overlap"], 0.0596, 1e-2), c7["observed_overlap"]
    z = (c7["observed_overlap"] - n["mean"]) / n["sd"]
    assert close(z, c7["z_vs_null"], 5e-3), (z, c7["z_vs_null"])
    nulls.append({
        "id": "N6_overlap_random_subspaces_r12_r102",
        "quantity": "overlap наблюдённого tail-подпространства с jlens-хвостом (E-38g)",
        "null_value": n["mean"], "null_sd": n["sd"],
        "null_dist": {"q01": n["q01"], "q05": n["q05"], "q99": n["q99"]},
        "analytic": c7["analytic_r2_over_D"],
        "statistic": "MC по 2000 парам независимых подпространств", "unit": "overlap (доля)",
        "applies_to": ["E-38g"],
        "params": c7["params"],
        "observed": {"value": c7["observed_overlap"], "z": c7["z_vs_null"],
                     "below_q01": c7["observed_below_q01"]},
        "source": {"path": "results/_audit_checks/audit_checks.json",
                   "field": "checks.C7_subspace_overlap_null"},
        "note": "порог 'anticorrelated' из этого нуля = q01 = 0.091; предлагаемый C6-порог mu-3sd "
                "пересчитать в C6 (в реестре пока q01/q99, а не mu-3sd)",
        "not_applies_to": "порог tails_anticorrelated 'по широкому окну' (0.05-0.30) не откалиброван",
    })

    # --- 7. Нуль угла между случайными 1-мерными подпространствами -------------
    # Чанками: 2e6 x 1024 float64 = 16 GB, первый прогон был убит OOM (RC=137).
    rng = np.random.default_rng(0)
    D, N, CH = 1024, 2_000_000, 50_000
    s1 = s2 = 0.0
    for _ in range(N // CH):
        a = rng.standard_normal((CH, D))
        b = rng.standard_normal((CH, D))
        cos = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ang = np.arccos(np.clip(cos, -1, 1))
        s1 += float(ang.sum())
        s2 += float((ang * ang).sum())
        del a, b, cos, ang
    mean_ang = s1 / N
    sd_ang = math.sqrt(max(s2 / N - mean_ang * mean_ang, 0.0))
    assert abs(mean_ang - math.pi / 2) < 2e-3, mean_ang
    assert abs(sd_ang - 1 / math.sqrt(D)) < 5e-4, sd_ang
    nulls.append({
        "id": "N7_angle_random_1d_subspaces",
        "quantity": "угол между двумя случайными 1-мерными подпространствами R^D (E-32r.3 d_3,gf)",
        "null_value": mean_ang, "null_sd": sd_ang,
        "analytic": {"mean": math.pi / 2, "sd": 1 / math.sqrt(D)},
        "statistic": "MC, n=2e6, seed=0", "unit": "радианы",
        "applies_to": ["E-32r.3", "C4"],
        "params": {"D": D, "n": N, "seed": 0},
        "source": {"path": "experiments/_audit_checks/build_null_registry.py",
                   "field": "N7 (пересчёт при сборке реестра)"},
        "note": "E[arccos] = pi/2 по симметрии; наблюдаемое 1.48-1.50 всего на ~5% ниже нуля",
        "supersedes": {"value": 1.556, "why": "невоспроизводимо; при неориентированном варианте 1.546 — "
                                              "другой объект (угол между прямыми), не тот же агрегат"},
    })

    # --- 8. T_eff как нуль для C_F (E-28/E-29) ---------------------------------
    #  tr(F)/D: 8.3/1024 — из артефакта E-28 не хранится, поэтому провенанс — строка карточки.
    ref = open(os.path.join(ROOT, "docs/ref-exp.md"), encoding="utf-8").read().splitlines()
    line = next((i + 1 for i, L in enumerate(ref) if L.startswith("| L6  | 8.3 | 0.038")), None)
    assert line is not None, "строка таблицы E-28 с T_eff=8.3 не найдена"
    t_eff = 8.3
    nulls.append({
        "id": "N8_cf_trace_frac",
        "quantity": "нуль для C_F (нормированный след детерминированной части F)",
        "null_value": t_eff / 1024,
        "formula": "tr(F)/D, T_eff = 8.3 (L6)",
        "statistic": "детерминированная величина (не распределение)", "unit": "доля",
        "applies_to": ["E-28", "E-29", "C9"],
        "params": {"D": 1024, "T_eff_L6": t_eff},
        "source": {"path": "docs/ref-exp.md", "field": f"line {line} (таблица E-28, T_eff=8.3)"},
        "note": "C_F 0.038/0.055 = 4.7-6.8x этого нуля; нуль нужен, чтобы не читать C_F как долю без опоры",
        "caveat": "число из карточки, не из артефакта: в results/ exp28 хранит углы/ранги, T_eff не сохранён. "
                  "Первый кандидат на пересчёт в C9 (шаг 'добавить нули tr(F)/D').",
    })

    registry = {
        "registry": "null_registry",
        "machine": "M2",
        "machine_subrevision": "v1",
        "built_at": date.today().isoformat(),
        "built_by": "experiments/_audit_checks/build_null_registry.py",
        "script_sha": SCRIPT_SHA,
        "sources_sha": {"results/_audit_checks/audit_checks.json":
                        hashlib.sha256(open(AUDIT, "rb").read()).hexdigest()},
        "policy": "вердикт/карточка ссылается на id записи; число берётся из source-артефакта, не из текста; "
                  "каждый null применим только к тому агрегату, на котором он посчитан",
        "n": len(nulls),
        "nulls": nulls,
        "open": [
            "C6: порог tails_anticorrelated = mu-3sd из N6 (сейчас в реестре q01/q99)",
            "C9: пересчитать tr(F)/D из кэша, чтобы N8 перестал зависеть от карточки",
            "S1/S1b/S2/S3: пол метрики моста (self-bridge) и SNR_gf — ещё не посчитаны, записей нет",
            "C4 (пакет): публиковать оба числа d_3,gf против N7 при правке карточки",
        ],
    }
    dump_json_atomic(registry, OUT)
    print(f"OK: {OUT}  n_null={len(nulls)}  script_sha={SCRIPT_SHA[:12]}")
    for x in nulls:
        print(f"  {x['id']:42s} {json.dumps(x['null_value'])[:60]}")


if __name__ == "__main__":
    main()
