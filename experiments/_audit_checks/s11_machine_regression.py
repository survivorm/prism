"""Регрессия машины S11 (r1/r1b/r2c) без моделей — минуты.

Запуск: .venv/bin/python experiments/_audit_checks/s11_machine_regression.py

Проверяет:
  R1  --machine r1  : вердикты БИТОВО идентичны published results/local_probe/s11_analysis.json
  R2  --machine r1b : gpt2 «не идентифицировано»; verdict_total НЕ содержит «не подтверждена»
  R3  --machine r2c : ВСЕ ветки дерева TZ §6.3 (синтетические артефакты):
      - гейт-провал -> «вердикта нет (гейт: ...)»
      - MDE-кап    -> «не идентифицировано: MDE=… (> кап …)»
      - H_alloc / H_alloc_null / «не идентифицировано» (оси A)
      - T35_shape / T35_shape_null / «не идентифицировано» (ось B)
      - агрегаты: универсальный (3/3) — только если у ВСЕХ 3 исход и одинаковый;
        2/3 одинаковых + 1 гейт-провал -> «модельно-зависимо» (дефект, найден
        внешним ревью 30.11 — проверен именно этот случай);
        2 разрешённых разных + 1 без -> «модельно-зависимо»; <2 -> «вердикта нет»
      - truncated -> «частичный прогон»
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PY = os.path.join(ROOT, ".venv", "bin", "python")
MACHINE = os.path.join(ROOT, "tools", "phi_s11_analysis.py")
PUB_R1 = os.path.join(ROOT, "results", "local_probe", "s11_analysis.json")
R1_ART = os.path.join(ROOT, "results", "kaggle_out", "phi-s11", "results", "theory_phi", "s11.json")


def run_machine(machine, art, out):
    p = subprocess.run([PY, MACHINE, "--machine", machine, "--json", art, "--out", out],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, f"машина {machine} упала: {p.stderr[-500:]}"
    return json.load(open(out)), p.stdout


def model(name, sd_perm, sd_shape, z_norm, d_med, z_norm_k, d_med_k, d_shape, p_t,
          fail_gate=None, dtype="torch.float32", win_grid=None):
    """Синтетическая модель-запись (структура как у стадии).

    win_grid: {k: value} — win-phi по докам; чтобы пройти G2_vs_s7, передаём
    фактические s7-спаны модели (медиана по докам = span -> dev = 0)."""
    wg = win_grid or {"1": 0.0, "2": 0.05, "4": 0.3, "8": 0.4}
    m = {
        "mid_layer": {"gpt2-124M": 6, "opt-125m": 7, "SmolLM2-1.7B": 12}[name],
        "dtype": dtype, "duration_s": 100.0, "ndoc": 8,
        "docs": {"d%d" % i: {"n_tokens": 126, "n_sel_ok": True, "arms": {
            "topk_nosink": {"4": 0.1}, "topk_all": {"4": 0.2},
            "win": dict(wg)}} for i in range(8)},
        "arms_med": {"topk_all": {"4": 0.2}},
        "overlap": {"topk_nosink": {"4": 0.33}},
        "base": {"phi": 0.3},
        "r2c": {
            "n_docs_r2c": 40, "docs": ["c%d" % i for i in range(40)],
            "per_doc": {},
            "axis_a": {
                "perm_w4": {"Z": z_norm * 3, "Z_norm": z_norm, "d_med": d_med,
                            "sd_perm": sd_perm, "sign_pos": "38/40", "n_defined": 40,
                            "z_excluded": [], "p_doc_min": 0.001},
                "perm_w4k": {"Z": z_norm_k * 3, "Z_norm": z_norm_k, "d_med": d_med_k,
                             "sd_perm": sd_perm, "sign_pos": "37/40", "n_defined": 40,
                             "z_excluded": [], "p_doc_min": 0.002},
            },
            "axis_b": {
                "P34_minus_P25": {"d_med": d_shape, "sd": 0.02, "t": d_shape / 0.02 * 6,
                                  "p_t": p_t, "sign_pos": "35/40", "n": 40, "rows": 20,
                                  "per_doc": {}},
                "P23_minus_P14": {"d_med": 0.01, "sd": 0.02, "t": 1.0, "p_t": 0.16,
                                  "sign_pos": "22/40", "n": 40, "rows": 14, "per_doc": {}},
            },
            "deg_frac": {"win": 1.0, "pair34": 0.25, "pair25": 0.2, "pair14": 0.25,
                         "pair23": 0.25, "perm_w4": 0.25, "perm_w4k": 1.0, "perm_w4s": 1.0},
            "dist_stats": {"win": {"mean": 0.0, "med": 0.0, "p90": 0.0, "p99": 0.0,
                                   "max": 0.0, "far_frac": 0.0, "n_pairs": 122}},
            "floor_frac": {"win": 0.0, "pair14": 0.375, "perm_w4": 0.125},
            "w_gap_med": 0.44, "w_gap_p10": 0.29,
            "live": {"identity_max_dev": 0.0, "multiset_dev": 0.0, "perm_changes_H": [1400.0]},
            "t_per_forward_med": 0.05,
            "perm_meta": {"mechanism": "ALL_ATTENTION_FUNCTIONS:prism_perm", "P": 8,
                          "identity_max_dev": 0.0, "multiset_dev": 0.0,
                          "live_ladder": {"0.25": 0.015, "0.50": 0.02, "1.00": 0.03},
                          "plans_sha256": "ab12", "synth_recovery": {
                              "delta_true": [0.0, 0.10, 0.30],
                              "delta_hat": [0.01, 0.11, 0.32],
                              "max_abs_err": 0.03, "tol": 0.05},
                          "z_excluded": {}},
        },
        "fp32": {"docs": {}, "delta16_topk_nosink": 0.0, "delta32_topk_nosink": 0.001,
                 "shift_topk_nosink": 0.001, "delta16_topk_all": 0.0,
                 "delta32_topk_all": 0.001, "shift_topk_all": 0.001},
    }
    if fail_gate:
        # провал G4a_chain: identity_max_dev выше допуска
        m["r2c"]["live"]["identity_max_dev"] = 0.5
        m["r2c"]["perm_meta"]["identity_max_dev"] = 0.5
    return m


def art3(models, truncated=False):
    return {
        "stage_sha256_16": "test16test16test", "truncated": truncated, "errors": {},
        "s11_version": "r2c", "ks": ["1", "2", "4", "8"], "arms": [], "seed": 20261121,
        "maxlen": 512, "ndoc": 8, "rows0": 4, "k_main": "4",
        "arms_r2c": ["win", "pair34", "pair25", "pair14", "pair23",
                     "perm_w4", "perm_w4k", "perm_w4s"],
        "rows_phi_from": {"win": 4, "pair34": 4, "pair25": 5, "pair14": 4, "pair23": 4,
                          "perm_w4": 4, "perm_w4k": 4, "perm_w4s": 4},
        "n_model": {"gpt2-124M": 18, "opt-125m": 40, "SmolLM2-1.7B": 40},
        "pilot_ref": {"path": "results/local_probe/s11_pilot_r2c.json",
                      "sha256": "d2b588a859c2e18ef96c3a1c749d040137188e28c9951a98bd60081d31427c5d"},
        "mde_inputs": {"sd_perm": {"gpt2-124M": 0.0476, "opt-125m": 0.0841,
                                   "SmolLM2-1.7B": 0.0409},
                       "sd_shape": {"gpt2-124M": 0.0457, "opt-125m": 0.0242,
                                    "SmolLM2-1.7B": 0.0972},
                       "P": 8,
                       "n": {"gpt2-124M": 18, "opt-125m": 40, "SmolLM2-1.7B": 40}},
        "seed_r2c": 20261121,
        "models": models,
    }


# H_alloc: Z_norm=2.5>1.645, d=0.05>0.03; T35_shape: |d_shape|=0.05 ≥ 0.03, p≤0.1
GOOD = dict(sd_perm=0.03, sd_shape=0.02, z_norm=2.5, d_med=0.05,
            z_norm_k=2.1, d_med_k=0.045, d_shape=0.05, p_t=0.01)
# H_alloc_null: Z_norm=0.5<1.645, mde_perm=0.032*2.4866*sqrt(1.125)/sqrt(40)=0.0123≤0.03
NULL = dict(sd_perm=0.03, sd_shape=0.02, z_norm=0.5, d_med=0.004,
            z_norm_k=0.4, d_med_k=0.003, d_shape=0.02, p_t=0.2)
# не идентифицировано (ось A): Z_norm=1.0<1.645, mde_perm>0.03
UNID = dict(sd_perm=0.08, sd_shape=0.02, z_norm=1.0, d_med=0.02,
            z_norm_k=0.9, d_med_k=0.015, d_shape=0.04, p_t=0.05)
# MDE-кап: sd_perm=0.1 -> mde_80_perm = 2.4866*0.1*1.0607/6.325 = 0.042 (нет, кап 0.1)
CAP = dict(sd_perm=0.3, sd_shape=0.02, z_norm=2.5, d_med=0.05,
           z_norm_k=2.1, d_med_k=0.045, d_shape=0.05, p_t=0.01)


def check(name, cond, msg=""):
    status = "PASS" if cond else "FAIL"
    print(f"  {status} {name} {msg}")
    if not cond:
        raise SystemExit(f"РЕГРЕССИЯ СЛОМАЛАСЬ: {name} {msg}")


def main():
    S7 = json.load(open("results/kaggle_out/phi-s7/results/theory_phi/s7.json"))
    S7SP = {n: {k: float(v) for k, v in (mm.get("span") or {}).items()}
            for n, mm in S7["models"].items()}
    # ---- R1: битовая регрессия vs published
    out, _ = run_machine("r1", R1_ART, "/tmp/s11_reg_r1.json")
    pub = json.load(open(PUB_R1))
    check("R1 gpt2 вердикт",
          out["models"]["gpt2-124M"]["verdict"] == pub["models"]["gpt2-124M"]["verdict"],
          repr(out["models"]["gpt2-124M"]["verdict"]))
    check("R1 verdict_total", out["verdict_total"] == pub["verdict_total"],
          repr(out["verdict_total"]))
    check("R1 models битово", out["models"] == pub["models"])
    check("R1 opt вердикт",
          "G3_fp32" in out["models"]["opt-125m"]["verdict"] and
          out["models"]["opt-125m"]["verdict"] == pub["models"]["opt-125m"]["verdict"])

    # ---- R2: r1b
    out2, _ = run_machine("r1b", R1_ART, "/tmp/s11_reg_r1b.json")
    v_gpt2 = out2["models"]["gpt2-124M"]["verdict"]
    check("R2 r1b gpt2 «не идентифицировано»", "не идентифицировано" in v_gpt2, repr(v_gpt2))
    check("R2 r1b verdict_total без «не подтверждена»",
          "не подтверждена" not in out2["verdict_total"], repr(out2["verdict_total"]))

    # ---- R3: r2c ветки
    M = {"gpt2-124M": "gpt2-124M", "opt-125m": "opt-125m", "SmolLM2-1.7B": "SmolLM2-1.7B"}
    W = {n: S7SP.get(n, {}) for n in M}

    # 3.1 гейт-провал
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **GOOD, fail_gate="G4a_chain", win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_gate.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_gate.json", "/tmp/s11_reg_r2c_gate_out.json")
    vg = o["models"]["gpt2-124M"]["verdict"]
    check("R3 гейт-провал", vg == "вердикта нет (гейт: G4a_chain)", repr(vg))
    check("R3 агрегат при 2/3 (гейт-провал) -> модельно-зависимо",
          o["verdict_total"].startswith("модельно-зависимо"), repr(o["verdict_total"]))
    check("R3 detail включает провалившуюся модель",
          "вердикта нет (гейт: G4a_chain)" in o["verdict_total"], repr(o["verdict_total"]))

    # 3.2 универсальный 3/3 (все три с одинаковым разрешённым исходом)
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **GOOD, win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_33.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_33.json", "/tmp/s11_reg_r2c_33_out.json")
    check("R3 универсальный 3/3",
          o["verdict_total"].startswith("универсальный исход (3/3)"),
          repr(o["verdict_total"]))

    # 3.3 MDE-кап
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **CAP, win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_cap.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_cap.json", "/tmp/s11_reg_r2c_cap_out.json")
    va = o["models"]["gpt2-124M"]["axis_a_outcome"]
    check("R3 MDE-кап", va.startswith("не идентифицировано: MDE="), repr(va))

    # 3.4 H_alloc_null (ось A null: Z_norm < 1.645 при mde_perm ≤ 0.03)
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **NULL, win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_null.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_null.json", "/tmp/s11_reg_r2c_null_out.json")
    vn = o["models"]["gpt2-124M"]["axis_a_outcome"]
    check("R3 H_alloc_null", vn.startswith("H_alloc_null"), repr(vn))
    vb = o["models"]["gpt2-124M"]["axis_b_outcome"]
    check("R3 T35_shape_null (|d|=0.02 < 0.03)", vb.startswith("T35_shape_null"), repr(vb))
    check("R3 агрегат 3/3 разных исходов -> модельно-зависимо",
          o["verdict_total"].startswith("модельно-зависимо"), repr(o["verdict_total"]))

    # 3.5 не идентифицировано (ось A: Z_norm < 1.645, mde_perm > 0.03)
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **UNID, win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_unid.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_unid.json", "/tmp/s11_reg_r2c_unid_out.json")
    vu = o["models"]["gpt2-124M"]["axis_a_outcome"]
    check("R3 не идентифицировано", vu.startswith("не идентифицировано (MDE="), repr(vu))

    # 3.6 truncated
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **GOOD, win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"])}, truncated=True)
    json.dump(a, open("/tmp/s11_reg_r2c_trunc.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_trunc.json", "/tmp/s11_reg_r2c_trunc_out.json")
    check("R3 truncated -> частичный прогон",
          o["verdict_total"].startswith("частичный прогон"), repr(o["verdict_total"]))

    # 3.7 <2 разрешённых
    a = art3({M["gpt2-124M"]: model("gpt2-124M", **UNID, win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, fail_gate="G4a_chain", win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **UNID, win_grid=W["SmolLM2-1.7B"])})
    # здесь: 2 «не идентифицировано» (разрешённые исходы) + 1 гейт -> 2 разрешённых -> модельно-зависимо
    json.dump(a, open("/tmp/s11_reg_r2c_unid2.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_unid2.json", "/tmp/s11_reg_r2c_unid2_out.json")
    check("R3 2 разрешённых (не идентифицировано) -> модельно-зависимо",
          o["verdict_total"].startswith("модельно-зависимо"), repr(o["verdict_total"]))

    a = art3({M["gpt2-124M"]: model("gpt2-124M", **GOOD, fail_gate="G4a_chain", win_grid=W["gpt2-124M"]),
              M["opt-125m"]: model("opt-125m", **GOOD, fail_gate="G4a_chain", win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, fail_gate="G4a_chain", win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_nopermit.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_nopermit.json",
                       "/tmp/s11_reg_r2c_nopermit_out.json")
    check("R3 0 разрешённых -> вердикта нет",
          o["verdict_total"].startswith("вердикта нет"), repr(o["verdict_total"]))

    # 3.8 G7_dose: публикуется, не в гейтах
    o = json.load(open("/tmp/s11_reg_r2c_33_out.json"))
    g7 = o["models"]["gpt2-124M"].get("g7_dose") or {}
    check("R3 G7_dose опубликован",
          g7.get("ok") is True and set(g7.get("values") or {}) == {"0.25", "0.50", "1.00"}
          and "monotone_non_decreasing" in (g7.get("detail") or ""))
    check("R3 G7_dose не в gates", "G7_dose" not in (o["models"]["gpt2-124M"].get("gates") or {}))

    # 3.9 MAJOR-2 (ревью r2c.3): bf16-детект по РЕАЛЬНОЙ строке стадии "torch.bfloat16"
    #     и rel-ветка TZ §6.2(a): абсолютный dev=0.4 НЕ проходит fp32-ветку (<=0.0),
    #     но проходит bf16 rel-ветку (idrel=5e-4 <= 1e-3) -> G4a ok=True, tol_kind=relative.
    #     (До фикса: "bf16" не является подстрокой "torch.bfloat16" -> is_bf16=False ->
    #      fp32-ветка -> ok=False. Тест ловит возврат к детекту по подстроке "bf16".)
    m_bf = model("gpt2-124M", **GOOD, dtype="torch.bfloat16", win_grid=W["gpt2-124M"])
    m_bf["r2c"]["live"]["identity_max_dev"] = 0.4
    m_bf["r2c"]["live"]["identity_max_dev_rel"] = 5e-4
    m_bf["r2c"]["perm_meta"]["identity_max_dev"] = 0.4
    a = art3({M["gpt2-124M"]: m_bf,
              M["opt-125m"]: model("opt-125m", **GOOD, win_grid=W["opt-125m"]),
              M["SmolLM2-1.7B"]: model("SmolLM2-1.7B", **GOOD, win_grid=W["SmolLM2-1.7B"])})
    json.dump(a, open("/tmp/s11_reg_r2c_bf16.json", "w"))
    o, _ = run_machine("r2c", "/tmp/s11_reg_r2c_bf16.json", "/tmp/s11_reg_r2c_bf16_out.json")
    g4a = (o["models"]["gpt2-124M"].get("gates") or {}).get("G4a_chain") or {}
    check("R3 bf16 (torch.bfloat16) -> rel-ветка: G4a ok=True, tol_kind=relative",
          g4a.get("ok") is True and g4a.get("tol_kind") == "relative (TZ §6.2(a))",
          repr(g4a))

    print("S11_MACHINE_REGRESSION_OK")


if __name__ == "__main__":
    main()
