#!/usr/bin/env python3
"""Тесты обвязки `sb6_track` (G7-совместимость, атомарность, инертность trackio).

Гонять: `.venv/bin/python -m pytest experiments/e16/test_sb6_track.py -q`
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sb6_track as T  # noqa: E402


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_provenance_matches_file_on_disk_and_carries_head():
    p = provenance_of_this_file()
    assert p["script_sha"] == _sha(os.path.abspath(__file__))
    assert len(p["git_commit"]) == 40
    assert p["script"].endswith("test_sb6_track.py")
    assert isinstance(p["git_dirty_at_launch"], bool)


def provenance_of_this_file():
    return T.provenance(os.path.abspath(__file__))


def test_check_reconstructible_rejects_missing_and_bogus(tmp_path):
    script = tmp_path / "x.py"
    script.write_text("print(1)\n", encoding="utf-8")
    good = {"script_sha": _sha(str(script)), "script": str(script), "git_commit": "a" * 40}
    T.check_reconstructible(good)                      # не бросает
    with pytest.raises(RuntimeError, match="P1"):
        T.check_reconstructible({**good, "script_sha": "abc"})
    with pytest.raises(RuntimeError, match="P1"):
        T.check_reconstructible({k: v for k, v in good.items() if k != "script"})
    with pytest.raises(RuntimeError, match="P1"):
        T.check_reconstructible({k: v for k, v in good.items() if k != "git_commit"})
    with pytest.raises(RuntimeError, match="P2"):
        T.check_reconstructible({**good, "script_sha": "f" * 64})


def test_write_artifact_embeds_meta_and_is_json_clean(tmp_path):
    script = tmp_path / "x.py"
    script.write_text("print(1)\n", encoding="utf-8")
    meta = {"script_sha": _sha(str(script)), "script": str(script), "git_commit": "b" * 40}
    out = tmp_path / "results" / "e" / "a.json"
    rel = T.write_artifact({"metrics": {"x": 1}}, str(out), meta=meta)
    d = json.load(open(out, encoding="utf-8"))
    assert d["metrics"] == {"x": 1}
    assert d["meta"]["script_sha"] == meta["script_sha"]
    assert rel.endswith("a.json")


def test_write_artifact_refuses_unreconstructible_and_keeps_target_clean(tmp_path):
    """Неразрешимый sha — это отказ записи, а не «запишем, разберёмся в доках»."""
    script = tmp_path / "x.py"
    script.write_text("print(1)\n", encoding="utf-8")
    out = tmp_path / "results" / "e" / "a.json"
    meta = {"script_sha": "c" * 64, "script": str(script), "git_commit": "d" * 40}
    with pytest.raises(RuntimeError, match="P2"):
        T.write_artifact({"metrics": {}}, str(out), meta=meta)
    assert not out.exists()


def test_trackio_disabled_is_inert():
    tk = T.Trackio("exp_test_inert", {"device": "cpu"}, on=False)
    tk.stage("a")
    tk.point({"x": 1})
    tk.finish({"ok": True})
    tk.finish({"ok": True})          # повторный finish не должен стрелять
    assert tk.done and tk.tr is None


def test_write_artifact_ignores_stale_provenance_from_object(tmp_path):
    """R3CODE/F2: `{**meta, **obj["meta"]}` позволял объекту принести чужой sha: проверялся
    аргумент `meta`, а писался `obj.meta` — ровно механика r5. Теперь главенствует проверенный,
    и артефакт перечитывается с диска."""
    script = tmp_path / "x.py"
    script.write_text("print(2)\n", encoding="utf-8")
    good = {"script_sha": _sha(str(script)), "script": str(script), "git_commit": "e" * 40}
    out = tmp_path / "results" / "e" / "stale.json"
    T.write_artifact({"meta": {"script_sha": "a" * 64, "script": str(script),
                               "git_commit": "f" * 40}, "metrics": {"y": 2}},
                     str(out), meta=good)
    d = json.load(open(out, encoding="utf-8"))
    assert d["meta"]["script_sha"] == good["script_sha"], "в файл лёг непроверенный sha"
    assert d["meta"]["git_commit"] == good["git_commit"]
    assert d["metrics"] == {"y": 2}


def test_write_artifact_rereads_and_rechecks(tmp_path, monkeypatch):
    """Если записанный файл отличается от запрошенного — это падение, а не «проверили до»."""
    script = tmp_path / "x.py"
    script.write_text("print(3)\n", encoding="utf-8")
    meta = {"script_sha": _sha(str(script)), "script": str(script), "git_commit": "1" * 40}
    out = tmp_path / "results" / "e" / "tamper.json"
    real = T.check_reconstructible
    calls = {"n": 0}

    def counting(m):
        calls["n"] += 1
        return real(m)

    monkeypatch.setattr(T, "check_reconstructible", counting)
    T.write_artifact({"metrics": {}}, str(out), meta=meta)
    assert calls["n"] >= 2, "проверка после записи не выполняется (только до — не аргумент)"
