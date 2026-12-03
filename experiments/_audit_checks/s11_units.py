"""Юнит-тесты отбора токенов для S11 (без моделей, секунды).

Причина файла: в S10 сам-аудит нашёл, что guard без теста — мёртвый код, а off-by-one
«attention слоя l -> hidden[l]» не виден глазами. Здесь проверяется именно арифметика
отбора/маски, на которой стоит вся стадия; модель проверяется в смоуке (phi_s11 smoke).

Запуск: .venv/bin/python experiments/_audit_checks/s11_units.py
"""
import os
import sys

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_units")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LIB = os.path.join(HERE, "phi_lib.py")
STAGE = os.path.join(HERE, "phi_s11_importance.py")


def load_cell():
    """Собирает ячейку как Kaggle (lib + стадия), обрезая в самом конце — до запуска стадии."""
    src = open(LIB).read() + "\n# ---- стадия ----\n" + open(STAGE).read()
    head = src.split("\nstage = Stage(STAGE, MARKER")[0]
    ns = {"__name__": "s11cell"}
    exec(compile(head, "s11cell", "exec"), ns)
    return ns


def main():
    ns = load_cell()
    np, torch = ns["np"], ns["torch"]
    select_topk, select_window = ns["select_topk"], ns["select_window"]
    select_rand, mask_from_allow = ns["select_rand"], ns["mask_from_allow"]
    median_dist, window_mask = ns["median_dist"], ns["window_mask"]
    KS = ns["KS"]

    # 1. select_window == phi_lib.window_mask (семантика 0 <= i-j < k), иначе плечо win
    #    перестаёт быть репликой S7 и сравнение с историей недействительно.
    T = 24
    for k in KS + [3, 16]:
        a = select_window(T, k)
        wm = window_mask(T, k, torch.float32)[0, 0].numpy()
        ref = (wm == 0)
        assert (a == ref).all(), f"select_window != window_mask при k={k}"
        assert a.any(axis=1).all(), f"пустая строка в окне k={k}"

    # 2. select_topk: ровно min(k,i+1) пар, только j<=i, и это ГЛОБАЛЬНЫЙ top-k по строке
    rng = np.random.default_rng(7)
    S = rng.normal(size=(T, T)).astype(np.float32)
    for k in KS + [3, 11]:
        a = select_topk(S, k)
        assert a.any(axis=1).all(), f"пустая строка topk k={k}"
        for i in range(T):
            cols = np.where(a[i])[0]
            assert len(cols) == min(k, i + 1), f"k={k} i={i}: выбрано {len(cols)}"
            assert cols.max() <= i, f"k={k} i={i}: выбран будущий токен {cols.max()}"
            best = np.sort(S[i, :i + 1])[::-1][:len(cols)]
            assert np.allclose(np.sort(S[i, cols])[::-1], best), f"k={k} i={i}: не top-k"

    # 3. nosink: при i>=1 токен 0 не выбирается никогда; строка 0 всё равно не пустая
    cand = np.ones(T, dtype=bool)
    cand[0] = False
    for k in KS:
        a = select_topk(S, k, cand)
        assert a.any(axis=1).all(), f"nosink k={k}: пустая строка"
        assert not a[1:, 0].any(), f"nosink k={k}: sink всё равно выбран"
        assert a[0, 0], f"nosink k={k}: строка 0 обязана видеть сама себя"

    # 4. rand: k пар, причинность, детерминизм по seed
    for k in KS:
        a1 = select_rand(T, k, np.random.default_rng(11))
        a2 = select_rand(T, k, np.random.default_rng(11))
        assert (a1 == a2).all(), f"rand k={k} недетерминирован"
        assert a1.any(axis=1).all()
        for i in range(T):
            assert a1[i].sum() == min(k, i + 1) and a1[i, i + 1:].sum() == 0

    # 5. маска: 0 на разрешённых, finfo.min на запрещённых, ни одной полностью закрытой строки
    a = select_topk(S, 4)
    m = mask_from_allow(a, torch.float32)[0, 0]
    neg = torch.finfo(torch.float32).min
    assert torch.equal(m[a], torch.zeros(int(a.sum())))
    assert torch.equal(m[~torch.from_numpy(a)], torch.full((int((~a).sum()),), neg))
    ab = select_window(T, 2)
    mb = mask_from_allow(ab, torch.bfloat16)[0, 0]
    assert not (mb == torch.finfo(torch.bfloat16).min).all(dim=1).any(), "есть закрытая строка (bf16)"

    # 6. median_dist: для окна k расстояния 0..k-1 почти равномерны, короткие строки
    #    добавляют нулей -> медиана k=4 равна 1.0 (счёт: d0=24, d1=23, d2=22, d3=21,
    #    середины 90 значений попадают в d=1). Это опора для H_merged: «near» при k=4
    #    в типичном случае смотрит на 1 токен назад, и если top-k даёт столько же —
    #    важность и близость на этих моделях неразделимы.
    md = {k: median_dist(select_window(T, k)) for k in KS}
    assert md[1] == 0.0 and md[4] == 1.0, md
    assert md[1] <= md[2] < md[4] < md[8], md
    d = median_dist(a)
    assert d is not None and 0.0 <= d <= T - 1

    # 7. guard off-by-one присутствует в коде стадии (attention[l] -> hidden[l+1])
    src = open(STAGE).read()
    assert "len(atts) != int(H.shape[0]) - 1" in src, "в стадии нет проверки согласования слоёв"
    assert "ai = mid - 1" in src
    print(f"OFFBYONE: mid_layer=6 -> mid_attn_index=5; median_dist по k={md}")

    # ---- r2c (TZ §8): U3 — план биекция; U11 — восстановление Δ_true (гейт c)
    # U1/U2 (битово identity≡eager, multiset_dev) требуют модель — покрыты live-контролями
    # пилота/смоука (identity_max_dev/multiset_dev в артефакте, проверяет checker/machine G4a_chain).
    carrier_allow, perm_plan = ns["carrier_allow"], ns["perm_plan"]
    PERM_ARMS = ns["PERM_ARMS"]
    ARMS_R2C = ns["ARMS_R2C"]
    for Tt in (76, 126, 320):
        for arm, (offs, rows0, P) in PERM_ARMS.items():
            allow = carrier_allow(Tt, offs)
            plan = perm_plan(allow, np.random.default_rng(3))
            for i in range(Tt):
                slots = set(np.flatnonzero(allow[i]))
                # внутри носителя: биекция (изображение = тот же набор слотов)
                img = {int(plan[i, j]) for j in slots if plan[i, j] >= 0}
                assert img == slots, f"U3 {arm} T={Tt} i={i}: план не биекция носителя"
                # вне носителя: план = -1 (в хуке — identity, gidx через rows)
                assert (plan[i, ~allow[i]] < 0).all(), f"U3 {arm} T={Tt} i={i}: вне носителя не -1"

    # U4 (TZ §8): per-arm ROWMIN/носитель. Пары — носитель БЕЗ self: i ≥ rows0 — ровно 2 ключа,
    # i < rows0 — обрубленное окно (self только если строка пуста).
    Tt = 200
    for arm, (offs, rows0) in ARMS_R2C.items():
        allow = carrier_allow(Tt, offs)
        for i in range(rows0, Tt):
            got = sorted(int(j) for j in np.flatnonzero(allow[i]))
            assert got == sorted(i - d for d in offs), f"U4 {arm} i={i}: носитель {got}"
            assert len(got) == 2, f"U4 {arm} i={i}: не ровно 2 ключа"
        for i in range(rows0):
            got = sorted(int(j) for j in np.flatnonzero(allow[i]))
            expect = sorted(j for d in offs for j in [i - d] if 0 <= j <= i) or [i]
            assert got == expect, f"U4 {arm} i={i}: крайний носитель {got} != {expect}"
    # self в win: win@k=4 = {i, i-1, i-2, i-3} (rows0=4)
    win4 = carrier_allow(Tt, (0, 1, 2, 3))
    for i in range(4, Tt):
        assert sorted(int(j) for j in np.flatnonzero(win4[i])) == [i - 3, i - 2, i - 1, i]

    # U5 (TZ §8): sum(dist) на 1000 строк: pair34/pair25 = 7, pair23/pair14 = 5;
    # pair34 ∩ pair25 = ∅ (не-self ключи).
    T5 = 1000
    sums = {}
    for arm, (offs, rows0) in ARMS_R2C.items():
        allow = carrier_allow(T5, offs)
        s = [sum(i - int(j) for j in np.flatnonzero(allow[i])) for i in range(rows0, T5)]
        sums[arm] = s
    assert all(x == 7 for x in sums["pair34"]), "U5 pair34: sum(dist) != 7"
    assert all(x == 7 for x in sums["pair25"]), "U5 pair25: sum(dist) != 7"
    assert all(x == 5 for x in sums["pair23"]), "U5 pair23: sum(dist) != 5"
    assert all(x == 5 for x in sums["pair14"]), "U5 pair14: sum(dist) != 5"
    a34 = carrier_allow(T5, ARMS_R2C["pair34"][0])
    a25 = carrier_allow(T5, ARMS_R2C["pair25"][0])
    for i in range(5, T5):
        assert not (set(np.flatnonzero(a34[i])) & set(np.flatnonzero(a25[i]))), \
            f"U5 i={i}: pair34 ∩ pair25 != ∅"

    # U6 (TZ §8): contrasts_n/med_arm игнорируют NaN/inf/bool (машина — import'ом, без прогонов)
    import importlib.util as _ilu
    _mspec = _ilu.spec_from_file_location(
        "s11_machine", os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "phi_s11_analysis.py"))
    _mod = _ilu.module_from_spec(_mspec)
    _saved_argv = sys.argv
    sys.argv = ["phi_s11_analysis.py", "--machine", "r2c"]
    try:
        _mspec.loader.exec_module(_mod)
    finally:
        sys.argv = _saved_argv
    _docs = {"d0": {"arms": {"win": {"4": float("nan")}}},
             "d1": {"arms": {"win": {"4": float("inf")}}},
             "d2": {"arms": {"win": {"4": True}}},
             "d3": {"arms": {"win": {"4": 0.3}}},
             "d4": {"arms": {"win": {"4": 0.5}}}}
    assert _mod.med_arm(_docs, "win", "4") == 0.4, "U6 med_arm: NaN/inf/bool попали в медиану"
    assert _mod.contrasts_n(_docs, "win", "4") == 2, "U6 contrasts_n: NaN/inf/bool досчитаны"

    # U7 (TZ §8): MDE-коэффициенты при n=8 и n=40 (формулы TZ §5.1-5.3; TZ-текст U7 «0.879»
    # противоречит §5.1 — код следует §5.1 с фактором √(1+1/P), проверено ревью 30.11).
    from math import sqrt as _mqrt
    z095, z080 = 1.6449, 0.8416
    assert abs(_mod.mde_80_perm(8, 8, 1.0) - (z095 + z080) * _mqrt(1 + 1 / 8) / _mqrt(8)) < 1e-4, \
        "U7 mde_80_perm(n=8)"
    assert abs(_mod.mde_80_perm(40, 8, 1.0) - (z095 + z080) * _mqrt(1 + 1 / 8) / _mqrt(40)) < 1e-4, \
        "U7 mde_80_perm(n=40)"
    from scipy import stats as _sp
    assert abs(_mod.mde_80_t(8, 1.0) - (_sp.t.ppf(0.95, 7) + z080) / _mqrt(8)) < 1e-4, "U7 mde_80_t(n=8)"
    assert abs(_mod.mde_80_t(40, 1.0) - (_sp.t.ppf(0.95, 39) + z080) / _mqrt(40)) < 1e-4, \
        "U7 mde_80_t(n=40)"
    assert abs(_mod.mde_80_sign(8, 1.0) - _sp.norm.ppf(0.8 ** (1 / 8))) < 1e-4, "U7 mde_80_sign(n=8)"
    assert abs(_mod.mde_80_sign(40, 1.0) - _sp.norm.ppf(0.8 ** (1 / 40))) < 1e-4, "U7 mde_80_sign(n=40)"
    # монотонность: mde_80_t убывает, mde_80_sign растёт (TZ §8 U7)
    assert _mod.mde_80_t(8, 1.0) > _mod.mde_80_t(40, 1.0), "U7 mde_80_t не убывает"
    assert _mod.mde_80_sign(40, 1.0) > _mod.mde_80_sign(8, 1.0), "U7 mde_80_sign не растёт"

    # U9 (TZ §8): гейт дозы — логика g7_dose_check на 4 синтетических лестницах
    assert _mod.g7_dose_check({"0.25": 0.015, "0.50": 0.02, "1.00": 0.03})["ok"] is True
    r = _mod.g7_dose_check({"0.25": 0.1331, "0.50": 0.1366, "1.00": 0.0975})
    assert r["ok"] is False and "немонотонный" in r["detail"], "U9: немонотонная лестница"
    r = _mod.g7_dose_check({"0.25": 0.005, "0.50": 0.01, "1.00": 0.02})
    assert r["ok"] is False and "флора" in r["detail"], "U9: лестница под флором"
    r = _mod.g7_dose_check({"0.25": 0.03, "0.50": 0.04, "1.00": 0.05})
    assert r["ok"] is False and "не насыщается" in r["detail"], "U9: не насыщение"

    # U10 + N2 (TZ §8, ревью 30.11): r2c_aggregate — функциональный тест на синтетическом
    # per_doc: формулы оси A (Z, Z_norm, Δ=median, sd_perm пул), ось B (d_med, t, p=1−Φ(t)),
    # floor_frac (φ == 0.005). Это регрессионная сеть «агрегат = пересчёт из per_doc».
    def _perm_rec(act, perms):
        mu = float(np.mean(perms))
        sd = float(np.std(perms, ddof=1))
        return {"act": act, "mean_perm": mu, "d": act - mu, "z": (act - mu) / sd,
                "p": 0.5, "sd_doc": sd, "perms": list(perms)}
    pdA = {"r2c": {"T": 320,
                   "phi": {"win": 0.005, "pair34": 0.5, "pair25": 0.1, "pair14": 0.2, "pair23": 0.4,
                           "perm_w4": 0.3, "perm_w4k": 0.28, "perm_w4s": 0.2},
                   "perm": {"perm_w4": _perm_rec(0.3, [0.25, 0.35, 0.27, 0.33, 0.30, 0.28, 0.34, 0.29]),
                            "perm_w4k": _perm_rec(0.28, [0.24, 0.26, 0.25, 0.27, 0.23, 0.29, 0.25, 0.28]),
                            "perm_w4s": _perm_rec(0.2, [0.18, 0.20, 0.22, 0.21])},
                   "contrast": {"P34_minus_P25": 0.40, "P23_minus_P14": 0.20,
                                "P25_minus_P14": -0.10, "P34_minus_P23": 0.10},
                   "w_gap": 0.5, "t_per_forward": 0.1}}
    pdB = {"r2c": {"T": 280,
                   "phi": {"win": 0.012, "pair34": 0.48, "pair25": 0.09, "pair14": 0.19, "pair23": 0.39,
                           "perm_w4": 0.31, "perm_w4k": 0.27, "perm_w4s": 0.21},
                   "perm": {"perm_w4": _perm_rec(0.31, [0.29, 0.34, 0.30, 0.33, 0.31, 0.32, 0.30, 0.31]),
                            "perm_w4k": _perm_rec(0.27, [0.26, 0.28, 0.27, 0.26, 0.27, 0.28, 0.27, 0.27]),
                            "perm_w4s": _perm_rec(0.21, [0.20, 0.22, 0.21, 0.22])},
                   "contrast": {"P34_minus_P25": 0.42, "P23_minus_P14": 0.21,
                                "P25_minus_P14": -0.09, "P34_minus_P23": 0.09},
                   "w_gap": 0.6, "t_per_forward": 0.12}}
    fake_pd = {"dA": pdA, "dB": pdB}
    agg = ns["r2c_aggregate"]("gpt2-124M", fake_pd, None)
    w4 = agg["axis_a"]["perm_w4"]
    dmed_exp = float(np.median([pdA["r2c"]["perm"]["perm_w4"]["d"],
                                pdB["r2c"]["perm"]["perm_w4"]["d"]]))
    assert w4["d_med"] == dmed_exp, "U10 d_med != median_d"
    pooled = pdA["r2c"]["perm"]["perm_w4"]["perms"] + pdB["r2c"]["perm"]["perm_w4"]["perms"]
    assert abs(w4["sd_perm"] - float(np.std(np.asarray(pooled, float), ddof=1))) < 1e-12, \
        "U10 sd_perm != std пула"
    zs = [pdA["r2c"]["perm"]["perm_w4"]["z"], pdB["r2c"]["perm"]["perm_w4"]["z"]]
    assert abs(w4["Z"] - float(np.mean(zs)) * 2 ** 0.5) < 1e-12, "U10 Z != mean(z)*sqrt(n)"
    assert abs(w4["Z_norm"] - w4["Z"] / (1 + 1 / 8) ** 0.5) < 1e-12, "U10 Z_norm"
    b34 = agg["axis_b"]["P34_minus_P25"]
    assert b34["d_med"] == float(np.median([0.40, 0.42])), "U10 axis_b d_med"
    vals = np.array([0.40, 0.42])
    t_exp = float(np.mean(vals)) / (float(np.std(vals, ddof=1)) / 2 ** 0.5)
    assert abs(b34["t"] - t_exp) < 1e-12, "U10 axis_b t"
    from math import erf as _erf
    assert abs(b34["p_t"] - 0.5 * (1 - _erf(t_exp / 2 ** 0.5))) < 1e-12, "U10 p_t != 1-Φ(t)"
    assert agg["floor_frac"]["win"] == 0.5, "U10 floor_frac (φ==0.005) не посчитана"
    assert agg["live"]["identity_max_dev_rel"] is not None, "N3: нет identity_max_dev_rel"

    # U2b (TZ §2.2, дефект пойман 30.11): семантика хука — перестановка КЛЮЧЕЙ внутри
    # носителя строки: p_new[i,j] = p[i, plan[i,j]] (мультимножество весов строки сохраняется).
    # Модели нет: синтетические Q/K/V; ожидаемый out считается явным per-row gather по ключам.
    # (Этот тест ловит возврат к gather по dim 2 — строке, а не ключу.)
    T_u, H_u, D_u = 16, 2, 8
    rng_u = np.random.default_rng(41)
    Q = torch.from_numpy(rng_u.normal(size=(1, H_u, T_u, D_u)).astype(np.float32))
    K = torch.from_numpy(rng_u.normal(size=(1, H_u, T_u, D_u)).astype(np.float32))
    V = torch.from_numpy(rng_u.normal(size=(1, H_u, T_u, D_u)).astype(np.float32))
    mask2d = torch.full((1, T_u), float("-inf"))
    for i in range(T_u):
        mask2d[0, :i + 1] = 0.0
    allow_u = ns["carrier_allow"](T_u, (1, 2, 3, 4))   # win-аналог носителя (4 слота при i>=4)
    plan_u = ns["perm_plan"](allow_u, np.random.default_rng(5))

    def _u2b_check(nn):
        """Семантика-проверка хука из namespace nn (dim 3: per-row gather по ключам)."""
        st = nn["_STATE_R2C"]
        st["mode"], st["plan"], st["carrier"], st["check_ms"] = "perm", plan_u, allow_u, False
        out_hook = nn["_r2c_perm_attention"](None, Q, K, V, mask2d, dropout=0.0, scaling=1.0)[0]
        scores = torch.matmul(Q, K.transpose(2, 3)) * 1.0 + mask2d[:, None, None, :].to(Q.dtype)
        p_ref = torch.softmax(scores.float(), dim=-1)
        p_perm = torch.zeros_like(p_ref)
        for i in range(T_u):
            for j in range(T_u):
                if allow_u[i, j]:
                    p_perm[0, :, i, j] = p_ref[0, :, i, int(plan_u[i, j])]
        expected = torch.matmul(p_perm, V).transpose(1, 2).contiguous()
        assert torch.allclose(out_hook, expected, rtol=1e-5, atol=1e-6), \
            "U2b: хук не переставляет КЛЮЧИ внутри носителя (p_new[i,j] != p[i, plan[i,j]])"
        for i in range(4, T_u):
            keep = allow_u[i]
            a = np.sort(p_ref[0, 0, i][torch.from_numpy(keep)].numpy())
            b = np.sort(p_perm[0, 0, i][torch.from_numpy(keep)].numpy())
            assert np.abs(a - b).max() == 0.0, f"U2b: мультимножество строки {i} не сохранено"
        st["mode"], st["plan"], st["carrier"], st["check_ms"] = "identity", None, None, True

    _u2b_check(ns)
    print("U2B_OK: хук = перестановка ключей в носителе (мультимножество строки сохраняет)")

    # U2b-mut (TZ-ревизия §6, NOTE N6: мутационная проверка в репо, не проза): exec-копия
    # ячейки с возвратом хука к dim 2 обязана ПРОВАЛИТЬ проверку U2b — иначе тест декорация.
    stage_src = open(STAGE, encoding="utf-8").read()
    for a, b in (
        ("p_new = torch.gather(p, 3, gidx)", "p_new = torch.gather(p, 2, gidx)"),
        ("cols = torch.arange(S, device=p.device)[None, :]", "rows = torch.arange(T, device=p.device)[:, None]"),
        ("torch.where(idx >= 0, idx, cols)", "torch.where(idx >= 0, idx, rows)"),
    ):
        assert stage_src.count(a) == 1, f"U2b-mut: паттерн {a!r} не найден ровно один раз"
        stage_src = stage_src.replace(a, b)
    mut_head = (open(LIB, encoding="utf-8").read() + "\n# ---- стадия ----\n" + stage_src) \
        .split("\nstage = Stage(STAGE, MARKER")[0]
    ns_mut = {"__name__": "s11cell_mut"}
    exec(compile(mut_head, "s11cell_mut", "exec"), ns_mut)
    try:
        _u2b_check(ns_mut)
        raise AssertionError("U2b-mut: dim-2-мутант ПРОШЁЛ проверку U2b — тест не ловит регрессию")
    except AssertionError as e:
        assert "не переставляет КЛЮЧИ" in str(e) or "мультимножество" in str(e), \
            f"U2b-mut: мутант пал не по U2b-ассерту: {e}"
    print("U2B_MUT_OK: dim-2-мутант проваливает U2b (тест ловит регрессию)")

    # U11: _synth_recovery — |Δ̂ − Δ_true| ≤ 0.05 для Δ_true ∈ {0.00, 0.10, 0.30}
    sr = ns["_synth_recovery"]()
    assert sr["max_abs_err"] <= sr["tol"], f"U11: synth max_abs_err={sr['max_abs_err']} > {sr['tol']}"
    assert sr["delta_true"] == [0.0, 0.10, 0.30], f"U11: delta_true={sr['delta_true']}"
    print(f"R2C_UNITS_OK: U3 (биекция на T=76/126/320, 3 носителя), U11 (synth max_abs_err={sr['max_abs_err']:.3f} ≤ {sr['tol']})")
    print("S11_UNITS_OK")


if __name__ == "__main__":
    main()
