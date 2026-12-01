"""Тесты общего провенанса S11 v2 (`experiments/_audit_checks/s11_v2_provenance.py`).

Зачем: приёмка «бит-в-бит» зондов S11 v2 (перенос артефактов из /tmp в results/local_probe)
решается этим модулем, а ложноположительная приёмка означает «числа дизайна признаны
воспроизводимыми зря». Пойманный на само-аудите класс: `get_path` с replace'ом `[*]` → `.[*].`
не раскрывал `per_doc[*].d` и сравнивал две заглушки ⇒ `identical=True` на пустоте. Отсюда
тесты 1–3 (раскрытие пути, отсутствие ключа, НЕ-словарь) и тест 4 (изменение одного числа
обязано ронять required_identical).
"""
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "experiments", "_audit_checks"))

import s11_v2_provenance as P  # noqa: E402


def _doc(tmp_path, name, obj):
    p = os.path.join(str(tmp_path), name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return p


def test_get_path_expands_star():
    obj = {"summary": {"median_d": 0.00625}, "per_doc": [{"d": 0.005}, {"d": None}, {"d": -0.005}]}
    assert P.get_path(obj, "summary.median_d") == [0.00625]
    assert P.get_path(obj, "per_doc[*].d") == [0.005, None, -0.005]


def test_get_path_missing_key_is_absent_not_stub():
    obj = {"per_doc": [{"d": 0.005}]}
    # ключа нет на последнем уровне ⇒ ABSENT (это «в артефакте нет такого поля»);
    # путь, уткнувшийся в скаляр/отсутствующего родителя ⇒ UNRESOLVED (приёмка не проходит):
    # именно так ловится опечатка в имени поля, иначе обе стороны дают одинаковую заглушку
    assert P.get_path(obj, "per_doc[*].nope") == [P.ABSENT]
    assert P.get_path(obj, "summary.nope") == [P.UNRESOLVED]
    assert P.get_path(obj, "per_doc.d") == [P.UNRESOLVED]


def test_get_path_non_dict_is_unresolved():
    # путь уходит в скаляр: обязан быть UNRESOLVED, а не тихая заглушка (иначе identical=True на пустоте)
    obj = {"per_doc": [0.005, 0.01]}
    assert P.get_path(obj, "per_doc[*].d") == [P.UNRESOLVED, P.UNRESOLVED]


def test_bitcheck_detects_single_number_change(tmp_path):
    ref = {"summary": {"median_d": 0.00625, "mde_80": 0.041},
           "per_doc": [{"d": 0.005}, {"d": 0.0075}]}
    new = json.loads(json.dumps(ref))
    new["per_doc"][1]["d"] = 0.0076                      # одно число, допуск 0
    p = _doc(tmp_path, "ref.json", ref)
    bc = P.bitcheck(p, new, ("summary.median_d", "summary.mde_80", "per_doc[*].d"))
    assert bc["ran"] is True
    assert bc["required_identical"] is False
    assert bc["fields"]["per_doc[*].d"]["identical"] is False
    assert ("/per_doc[1]/d" in bc["full_diff_changed_paths"])


def test_bitcheck_identical_and_float_jitter(tmp_path):
    ref = {"summary": {"median_d": 0.00625, "mde_80": 0.041}, "per_doc": [{"d": 0.005,
                                                                           "maxdH_all": 74.86734771728516}]}
    new = json.loads(json.dumps(ref))
    new["per_doc"][0]["maxdH_all"] = 74.86750030517578   # ~2e-6 rel: φ-поля бит-идентичны, сырые — нет
    p = _doc(tmp_path, "ref.json", ref)
    bc = P.bitcheck(p, new, ("summary.median_d", "per_doc[*].d"))
    assert bc["required_identical"] is True              # приёмка по полям дизайна пройдена
    assert bc["full_diff_changed_n"] == 1                # а расхождение сырого максимума опубликовано
    assert 1e-7 < bc["full_diff_worst_rel"] < 1e-5


def test_bitcheck_unresolved_field_blocks_acceptance(tmp_path):
    ref = {"summary": {"median_d": 0.00625}, "per_doc": [0.005]}
    p = _doc(tmp_path, "ref.json", ref)
    bc = P.bitcheck(p, {"summary": {"median_d": 0.00625}, "per_doc": [0.005]},
                    ("summary.median_d", "per_doc[*].d"))
    assert bc["unresolved_fields"] == ["per_doc[*].d"]
    assert bc["required_identical"] is False


def test_bitcheck_absent_ref_is_not_pass(tmp_path):
    bc = P.bitcheck(os.path.join(str(tmp_path), "нет.json"), {}, ("summary.median_d",))
    assert bc["ran"] is False and bc["required_identical"] is None


def test_runlog_freeze_md5_matches_frozen_prefix(tmp_path):
    log = P.RunLog(os.path.join(str(tmp_path), "x.log"))
    print("прогресс 1", flush=True)
    md5 = log.freeze()
    log.post("ARTIFACT ...\n")
    log.post("PROBE_DONE\n")
    raw = open(os.path.join(str(tmp_path), "x.log"), "rb").read()
    cut_line = raw.index(P.FREEZE_PREFIX.encode())
    cut = raw.index(b"\n", cut_line) + 1
    assert md5 == hashlib.md5(raw[:cut]).hexdigest()
    # маркер обязан физически лежать в логе, но уже за границей хэша
    assert raw[cut:] == b"ARTIFACT ...\nPROBE_DONE\n"


def test_provenance_has_required_fields(tmp_path):
    script = os.path.join(str(tmp_path), "probe.py")
    open(script, "w").write("pass\n")
    log = P.RunLog(os.path.join(str(tmp_path), "p.log"))
    log.freeze()
    prov = P.build_provenance(script, log, 1.0, 20261130, "rng", 8, "gpt2", "cpu")
    for k in ("script_sha256", "git_head", "started_at", "finished_at", "wall_s", "log", "log_md5",
              "device", "model", "seed", "n_docs"):
        assert k in prov, k
    assert prov["log_md5"] == log.frozen_md5
    assert prov["device"] == "cpu" and prov["model"] == "gpt2" and prov["n_docs"] == 8
    assert len(prov["script_sha256"]) == 64
