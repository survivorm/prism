"""Дизайн-тесты гейтов: каждый гейт обязан ПАДАТЬ на своём дефекте и проходить после allowlist.

Почему так, а не «проверим, что скрипт запускается»: гейт без исполняемого негативного теста —
это тавтология (класс дефектов E-39j из аудита). Здесь на каждый гейт есть designed-сценарий:
вход с точно известным дефектом → RC=1 и имя файла в выводе; тот же вход в allowlist → RC=0.

Гейты читают REPO из модульной глобали, поэтому tmp-каталог подставляется monkeypatch'ем:
сканируется только tmp, репозиторий не трогается. Вложенный pytest запускается с
`-p no:cacheprovider` (внутри `gate_collect.collect_one`) и с cwd=tmp — рекурсии нет.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gate_artifacts  # noqa: E402
import gate_collect  # noqa: E402
import gate_paths  # noqa: E402
import gate_provenance  # noqa: E402
from artifact_io import dump_json_atomic  # noqa: E402


# ---------------------------------------------------------------- G1: тест-файл без тестов
def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_g1_fails_on_collection_error_and_empty_test_file(tmp_path, monkeypatch, capsys):
    _write(tmp_path / "test_good.py", "def test_ok():\n    assert True\n")
    _write(tmp_path / "test_broken.py", "import definitely_no_such_module_xyz\n\n\ndef test_x():\n    pass\n")
    _write(tmp_path / "script_tests.py", "def main():\n    return 0\n\n\nif __name__ == '__main__':\n    main()\n")

    monkeypatch.setattr(gate_collect, "REPO", str(tmp_path))
    monkeypatch.setattr(gate_collect, "AREAS", (".",))
    rc = gate_collect.main()
    out = capsys.readouterr().out

    assert rc == 1, out
    assert "DEAD_TEST test_broken.py" in out      # RC=2: collection error
    assert "DEAD_TEST script_tests.py" in out     # RC=5: no tests collected
    assert "DEAD_TEST test_good.py" not in out    # рабочий тест не тронут

    # тот же вход, оба дефекта в allowlist -> RC=0
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G1\ttest_broken.py\tизвестный дефект (дизайн-тест)\n"
        "G1\tscript_tests.py\tизвестный дефект (дизайн-тест)\n",
        encoding="utf-8",
    )
    rc2 = gate_collect.main()
    assert rc2 == 0, capsys.readouterr().out


# ---------------------------------------------------------------- G2: путь от __file__
def _probe_body(n_dirname, extra=""):
    """Файл, который строит путь от __file__ c ровно n_dirname вызовами dirname."""
    expr = "os.path.abspath(__file__)"
    for _ in range(n_dirname):
        expr = f"os.path.dirname({expr})"
    return f"import os\n\nOUT = os.path.join({expr}, 'results'{extra})\n"


def test_g2_number_of_dirname_is_counted_exactly(tmp_path, monkeypatch, capsys):
    """Глубина файла фиксирована, меняется ЧИСЛО dirname; каждый кейс — в своём корне."""
    cases = {}
    for n in (1, 2, 3):
        root = tmp_path / f"k{n}"
        f = _write(root / "a" / "b" / "gate_probe.py", _probe_body(n))
        cases[n] = (root, f)

    # кейс 2 -> <root>/a/results: цель создана заранее -> ссылка не считается битой (OK)
    (cases[2][0] / "a" / "results").mkdir(parents=True)

    seen_targets = set()
    for n, (root, f) in cases.items():
        monkeypatch.setattr(gate_paths, "REPO", str(root))
        refs = gate_paths.scan_file(str(f))
        if n == 2:
            assert refs == [], refs               # цель существует -> не дефект
            continue
        assert len(refs) == 1, (n, refs)
        seen_targets.add(refs[0]["resolved"])
        # родитель существует (a/b и k3) -> класс FILE_MISSING, RC не меняется
        assert refs[0]["kind"] == "file_missing", (n, refs)
    assert len(seen_targets) == 2, seen_targets   # 1 и 3 dirname дают РАЗНЫЕ цели


def test_g2_dir_missing_blocks_and_allowlist_releases(tmp_path, monkeypatch, capsys):
    body = ("import os\n\nHERE = os.path.dirname(os.path.abspath(__file__))\n"
            "OUT = os.path.join(HERE, 'nope', 'results')\n")
    f = _write(tmp_path / "a" / "b" / "gate_probe.py", body)
    monkeypatch.setattr(gate_paths, "REPO", str(tmp_path))
    monkeypatch.setattr(gate_paths, "AREAS", (".",))
    refs = gate_paths.scan_file(str(f))
    assert [r["kind"] for r in refs] == ["dir_missing"], refs

    rc = gate_paths.main()
    assert rc == 1
    assert "DIR_MISSING a/b/gate_probe.py" in capsys.readouterr().out

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G2\ta/b/gate_probe.py\tlinks=1\tдизайн-тест: известный дефект\n", encoding="utf-8")
    assert gate_paths.main() == 0, capsys.readouterr().out

    # links не совпало -> STALE и RC=1 (запись не легализует будущие поломки)
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G2\ta/b/gate_probe.py\tlinks=7\tдизайн-тест: устаревшее links\n", encoding="utf-8")
    assert gate_paths.main() == 1, capsys.readouterr().out


def test_g2_alias_form_is_visible(tmp_path, monkeypatch):
    """Регрессия на слепоту r1: путь через алиас-переменную обязан быть виден."""
    body = ("import os\n\n"
            "_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n"
            "ART = os.path.join(_ROOT, 'results', 'x.json')\n")
    f = _write(tmp_path / "alias_root" / "a" / "b" / "gate_probe.py", body)
    monkeypatch.setattr(gate_paths, "REPO", str(tmp_path))
    refs = gate_paths.scan_file(str(f))
    assert len(refs) == 1, refs
    # dirname(dirname(file)) для <root>/alias_root/a/b/gate_probe.py = <root>/alias_root/a
    assert refs[0]["resolved"] == os.path.join("alias_root", "a", "results", "x.json")


# ---------------------------------------------------------------- G6: артефакт о себе
def test_g6_three_reasons_and_gzip(tmp_path, monkeypatch, capsys):
    import gzip
    import json

    _write(tmp_path / "results" / "ok.json", json.dumps({"a": 1}))
    _write(tmp_path / "results" / "nan.json", '{"a": NaN}')
    _write(tmp_path / "results" / "nrows.json", json.dumps({"meta": {"n_rows": 2}, "rows": [1]}))
    _write(tmp_path / "results" / "broken.json", '{"a": 1')
    with gzip.open(tmp_path / "results" / "nan_gz.json.gz", "wt", encoding="utf-8") as fh:
        fh.write('{"a": NaN}')

    monkeypatch.setattr(gate_artifacts, "REPO", str(tmp_path))
    rc = gate_artifacts.main()
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "INVALID results/broken.json" in out
    assert "NONFINITE results/nan.json" in out
    assert "NONFINITE results/nan_gz.json.gz" in out     # gzip распакован, а не «битый»
    assert "NROWS results/nrows.json" in out

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G6\tresults/broken.json\tдизайн-тест\n"
        "G6\tresults/nan.json\tдизайн-тест\n"
        "G6\tresults/nan_gz.json.gz\tдизайн-тест\n",
        encoding="utf-8")
    # nrows не легализуется allowlist'ом — он всегда блокирующий
    assert gate_artifacts.main() == 1


def test_g6_store_excluded_from_canon(tmp_path, monkeypatch):
    import json
    _write(tmp_path / "results" / "AT0" / "store" / "blob.json", json.dumps({"a": 1}))
    _write(tmp_path / "results" / "AT0" / "keep.json", json.dumps({"a": 1}))
    monkeypatch.setattr(gate_artifacts, "REPO", str(tmp_path))
    files = [os.path.relpath(f, str(tmp_path)) for f in gate_artifacts.canon()]
    assert files == [os.path.join("results", "AT0", "keep.json")], files


# ---------------------------------------------------------------- artifact_io
def test_dump_json_atomic_rejects_nan_and_keeps_target_untouched(tmp_path):
    target = tmp_path / "art.json"
    dump_json_atomic({"a": 1}, str(target))
    assert target.exists()
    before = target.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        dump_json_atomic({"a": float("nan")}, str(target))
    assert target.read_text(encoding="utf-8") == before
    assert [p.name for p in tmp_path.iterdir()] == ["art.json"]     # tmp-файл убран


# ------------------------------------------------ дыры покрытия, найденные ревью r1 (N-3, C-1)
def test_g2_file_missing_is_info_and_rc0_through_main(tmp_path, monkeypatch, capsys):
    """`file_missing` — INFO и RC=0 сквозняком через main(), а не только через scan_file."""
    body = ("import os\n\nHERE = os.path.dirname(os.path.abspath(__file__))\n"
            "OUT = os.path.join(HERE, 'results', 'missing.json')\n")
    _write(tmp_path / "a" / "gate_probe.py", body)
    (tmp_path / "a" / "results").mkdir()          # каталог есть, файла нет -> file_missing
    monkeypatch.setattr(gate_paths, "REPO", str(tmp_path))
    monkeypatch.setattr(gate_paths, "AREAS", (".",))
    rc = gate_paths.main()
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "INFO FILE_MISSING a/gate_probe.py" in out, out


def test_g2_allowlist_entry_without_links_is_malformed(tmp_path, monkeypatch):
    """Запись G2 без links=K легализовала бы любое число дефектов — это ошибка, не снятие."""
    body = ("import os\n\nHERE = os.path.dirname(os.path.abspath(__file__))\n"
            "OUT = os.path.join(HERE, 'nope', 'results')\n")
    _write(tmp_path / "a" / "gate_probe.py", body)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G2\ta/gate_probe.py\tпричина без links\n", encoding="utf-8")
    monkeypatch.setattr(gate_paths, "REPO", str(tmp_path))
    monkeypatch.setattr(gate_paths, "AREAS", (".",))
    with pytest.raises(SystemExit) as exc:
        gate_paths.main()
    assert "ALLOWLIST_MALFORMED" in str(exc.value)


def test_g1_allowlist_unused_is_reported(tmp_path, monkeypatch, capsys):
    """`ALLOWLIST_UNUSED` — печатная ветка, которая не должна молча исчезнуть: запись на живой
    файл без дефекта обязана быть видна (иначе allowlist тихо превращается в свалку)."""
    _write(tmp_path / "test_ok.py", "def test_ok():\n    assert True\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G1\ttest_ok.py\tпричина: файл на самом деле живой\n", encoding="utf-8")
    monkeypatch.setattr(gate_collect, "REPO", str(tmp_path))
    monkeypatch.setattr(gate_collect, "AREAS", (".",))
    assert gate_collect.main() == 0
    out = capsys.readouterr().out
    assert "ALLOWLIST_UNUSED test_ok.py" in out, out


# ---------------------------------------------------------------- G7: провенанс
# (TZ `docs/TZ_methodology_gates.md`, итерация 2; прецедент — E16s SB5-r5: `meta.script_sha`
# есть, но ни одна ревизия кода ему не принадлежит, а trackio хранит два sha под одним именем)
G7_PAST = "2000-01-01T00:00:00"


def _g7_repo(tmp_path, sha=None, extra=None, script="experiments/e1/x.py",
             commit="0" * 40, name="a.json"):
    """Дерево-фикстура: скрипт + артефакт с метаданными провенанса. Возвращает путь артефакта."""
    _write(tmp_path / script, "print(1)\n")
    if sha is None:
        import hashlib
        sha = hashlib.sha256((tmp_path / script).read_bytes()).hexdigest()
    meta = {"script_sha": sha, "script": script, "git_commit": commit}
    if extra:
        meta.update(extra)
    art = tmp_path / "results" / "E9" / name
    _write(art, __import__("json").dumps({"meta": meta, "value": 1}))
    return art


def test_g7_passes_when_sha_is_the_file_on_disk(tmp_path):
    art = _g7_repo(tmp_path)
    fails, checked, exempt, _st = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)
    assert (fails, checked, exempt) == ([], 1, 0), (fails, checked, exempt)
    assert art.is_file()


def test_g7_fails_when_sha_belongs_to_nothing(tmp_path):
    """Собственно случай SB5-r5: поле заполнено, но владелицы у него нет."""
    _g7_repo(tmp_path, sha="f" * 64)
    fails, checked, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert checked == 1
    assert [c for c, _, _ in fails] == ["P2_SHA_NOT_RECONSTRUCTIBLE"], fails


def test_g7_accepts_git_blob_when_disk_file_moved_on(tmp_path, monkeypatch):
    """Диск уехал вперёд (обычная жизнь) — блоб на записанном коммите всё ещё владелица."""
    import hashlib
    _g7_repo(tmp_path, sha="a" * 64)
    monkeypatch.setattr(gate_provenance, "_git_blob_sha",
                        lambda repo, commit, rel: "a" * 64)
    fails, checked, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert fails == [] and checked == 1


def test_g7_string_None_sha_is_missing_not_valid(tmp_path):
    """`script_sha: "None"` (AT8_7) — не 64 hex; молча «есть поле» недостаточно."""
    _g7_repo(tmp_path, sha="None")
    fails, _, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert [c for c, _, _ in fails] == ["P1_SHA_MISSING"], fails


def test_g7_sha_without_script_path_is_missing(tmp_path):
    """`sb5_restore_r5.json`: sha записан, путь к коду — нет. Восстанавливать не от чего."""
    art = tmp_path / "results" / "E16s" / "sb5_restore_r5.json"
    _write(art, __import__("json").dumps({"meta": {"script_sha": "b" * 64}}))
    fails, checked, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert [c for c, _, _ in fails] == ["P1_SCRIPT_MISSING"], fails


def test_g7_grandfathers_artifacts_older_than_epoch(tmp_path):
    """Старое не делает историю красной — но экземпт обязан быть посчитан, а не проглочен."""
    import os
    art = _g7_repo(tmp_path, sha="c" * 64)
    os.utime(art, (0, 0))
    fails, checked, exempt = gate_provenance.check_artifacts(
        str(tmp_path), "2026-12-07T12:00:00")[:3]
    assert (fails, checked, exempt) == ([], 0, 1), (fails, checked, exempt)


def _g7_db(tmp_path, rows):
    import sqlite3
    db = tmp_path / ".trackio" / "prism.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db))
    con.execute("create table configs (run_name text, config text, created_at text)")
    con.executemany("insert into configs values (?,?,?)", rows)
    con.commit()
    con.close()
    return db


def test_g7_trackio_dup_sha_under_one_run_name(tmp_path):
    """Ловушка trackio 0.45.1: повторный init с тем же именем → два sha, «какой код давал
    числа» превращается в вопрос веры."""
    import hashlib
    from datetime import datetime
    script = "experiments/e1/x.py"
    _write(tmp_path / script, "print(1)\n")
    good = hashlib.sha256((tmp_path / script).read_bytes()).hexdigest()
    now = datetime.now().isoformat()
    cmd = "python3 %s --analyze" % script
    _g7_db(tmp_path, [
        ("exp1_x", __import__("json").dumps({"script_sha": good, "_Command": cmd}), now),
        ("exp1_x", __import__("json").dumps({"script_sha": "d" * 64, "_Command": cmd}), now),
        ("exp2_y", __import__("json").dumps({"script_sha": None, "_Command": cmd}), now),
    ])
    fails, checked, _note = gate_provenance.check_trackio(str(tmp_path), G7_PAST)
    codes = sorted(c for c, _, _ in fails)
    assert checked == 3
    assert "P3_TK_DUP_SHA" in codes and "P3_TK_SHA_MISSING" in codes, fails
    assert "P3_TK_SHA_NOT_RECONSTRUCTIBLE" in codes, fails


def test_g7_trackio_absent_is_not_a_failure(tmp_path):
    assert gate_provenance.check_trackio(str(tmp_path), G7_PAST) == ([], 0, "absent")


# ───────────────── тесты на замечания внешнего ревью SB6-R3CODE (м9) ─────────────────
def _g7_write(art, obj):
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text(__import__("json").dumps(obj), encoding="utf-8")


def _g7_disk_sha(tmp_path, script="experiments/e1/x.py"):
    import hashlib
    return hashlib.sha256((tmp_path / script).read_bytes()).hexdigest()


def test_g7_nested_machine_sha_garbage_is_caught(tmp_path):
    """F1: sha машины, реально считавшей числа, лежит ВНИЗУ артефакта. Подделка обязана краснеть."""
    art = _g7_repo(tmp_path)                        # валидный верхний уровень
    good = _g7_disk_sha(tmp_path)
    _g7_write(art, {"meta": {"script_sha": good, "script": "experiments/e1/x.py",
                             "git_commit": "0" * 40,
                             "data_machine": {"script": "experiments/e1/x.py",
                                              "script_sha": "f" * 64}},
                    "result": {"inputs": {"boot_ci_cluster_sha": "e" * 64}}})
    fails, checked, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    codes = [c for c, _, _ in fails]
    assert checked == 1
    assert "P4_NESTED_SHA_NOT_RECONSTRUCTIBLE" in codes, fails
    assert "P4_SHA_UNBOUND" not in codes            # unbound — печатается, не валит прогон


def test_g7_nested_data_sha_mismatch_is_caught(tmp_path):
    """Данные тоже обязаны быть опознаны: {path, sha256} с чужим sha = красный гейт."""
    _g7_repo(tmp_path)
    data = tmp_path / "assets" / "blob.json"          # вне results/: это данные, не артефакт
    _g7_write(data, {"x": 1})
    art = tmp_path / "results" / "E9" / "art.json"
    _g7_write(art, {"meta": {"script_sha": _g7_disk_sha(tmp_path), "script": "experiments/e1/x.py",
                             "git_commit": "0" * 40,
                             "data_checkpoint": {"path": "assets/blob.json",
                                                 "sha256": "a" * 64}}})
    fails, _, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert [c for c, _, _ in fails] == ["P4_DATA_SHA_MISMATCH"], fails


def test_g7_cut_does_not_depend_on_timezone(tmp_path):
    """F3: раньше `TZ=UTC` делал гейт зелёным ценой `checked=0`. Теперь вырезка UTC-fixed."""
    import subprocess
    import sys
    assert gate_provenance._to_utc_ts("2026-12-07T12:00:00") == \
        gate_provenance._to_utc_ts("2026-12-07T12:00:00+00:00")
    art = _g7_repo(tmp_path)
    _g7_write(art, {"meta": {"script_sha": "9" * 64, "script": "experiments/e9/x.py",
                             "git_commit": "1234567"}})
    outs = []
    for tz in ("UTC", "Europe/Moscow"):
        import os
        env = dict(os.environ, TZ=tz)
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "gate_provenance.py"), str(tmp_path), G7_PAST],
                           capture_output=True, text=True, env=env)
        outs.append((p.returncode, p.stdout.strip().splitlines()[-1]))
    assert outs[0][0] == outs[1][0] == 1, outs
    assert "checked=1" in outs[0][1] and "checked=1" in outs[1][1], outs


def test_g7_bogus_commit_fails_when_git_present(tmp_path):
    """M3: git_commit достаточно было написать правдоподобно. Теперь он верифицируется."""
    import hashlib
    import subprocess
    (tmp_path / "experiments" / "e9").mkdir(parents=True)
    (tmp_path / "experiments" / "e9" / "x.py").write_text("print(1)\n", encoding="utf-8")
    for args in (["init", "-q"], ["-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"],
                 ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", "-C", str(tmp_path)] + args, capture_output=True, check=True)
    _g7_write(tmp_path / "results" / "E9" / "art.json",
              {"meta": {"script_sha": hashlib.sha256(
                  (tmp_path / "experiments" / "e9" / "x.py").read_bytes()).hexdigest(),
                  "script": "experiments/e9/x.py", "git_commit": "0" * 40}})
    fails, checked, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert [c for c, _, _ in fails] == ["P2_COMMIT_UNKNOWN"], fails


def test_g7_script_outside_repo_is_caught(tmp_path):
    """M3: `script=/tmp/oneoff.py` проходил как «восстановимый прогон»."""
    _g7_repo(tmp_path)
    art = tmp_path / "results" / "E9" / "art.json"
    _g7_write(art, {"meta": {"script_sha": "a" * 64, "script": "/tmp/oneoff_sb6.py",
                             "git_commit": "1234567"}})
    fails, _, _ = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)[:3]
    assert [c for c, _, _ in fails] == ["P2_SCRIPT_OUTSIDE_REPO"], fails


def test_g7_skips_are_counted_not_silent(tmp_path):
    """M2: пропуски >8 МБ и нерекордов перестали исчезать из итога."""
    _g7_repo(tmp_path)
    big = tmp_path / "results" / "E9" / "big.json"
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_text(__import__("json").dumps({"pad": "x" * (9 * 1024 * 1024)}), encoding="utf-8")
    _g7_write(tmp_path / "results" / "E9" / "list.json", [1, 2, 3])
    *_, st = gate_provenance.check_artifacts(str(tmp_path), G7_PAST)
    assert st["big_unchecked"] == 1 and st["nonrecord"] == 1, st
    assert st["n_json"] >= 3, st


def test_g7_trackio_unreadable_db_fails_loud(tmp_path):
    """m6: битая/переименованная таблица давала ([], 0) и RC=0 — проверка, которая не ломается."""
    db = tmp_path / ".trackio" / "prism.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    db.write_text("это не sqlite", encoding="utf-8")
    fails, checked, note = gate_provenance.check_trackio(str(tmp_path), G7_PAST)
    assert [c for c, _, _ in fails] == ["TK_DB_UNREADABLE"], fails
    assert note == "error" and checked == 0


def test_g7_nothing_checked_is_a_failure(tmp_path):
    """F3-страховка: непустой results/ и ноль проверенных = красный, а не «зелёно, ок»."""
    import subprocess
    import sys
    import os
    (tmp_path / "results" / "E9").mkdir(parents=True)
    (tmp_path / "results" / "E9" / "broken.json").write_text("{", encoding="utf-8")
    p = subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "gate_provenance.py"), str(tmp_path), G7_PAST],
                       capture_output=True, text=True)
    assert p.returncode == 1, p.stdout


# ---------------------------------------------------------------- G10: mixed-script staged-скан
import gate_mixedscript  # noqa: E402


def _git_init(repo):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)


def test_g10_fails_on_staged_mixedscript_and_allowlist_releases(tmp_path, capsys):
    """Дизайн-сценарий: staged-док с латиницей НАПРЯМУЮ у кириллицы => RC=1;
    тот же вход в allowlist (links = число хитов) => RC=0."""
    import gate_mixedscript
    _git_init(tmp_path)
    doc = tmp_path / "docs" / "bad_doc.md"
    doc.parent.mkdir()
    doc.write_text("это sensitivity и Massа\n", encoding="utf-8")  # 1 хит на строке
    import subprocess
    subprocess.run(["git", "add", "docs/bad_doc.md"], cwd=tmp_path, check=True)

    rc = gate_mixedscript.run_gate(str(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "VIOLATION docs/bad_doc.md" in out, out

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G10\tdocs/bad_doc.md\tlinks=1\tдизайн-тест\n", encoding="utf-8")
    rc2 = gate_mixedscript.run_gate(str(tmp_path))
    out2 = capsys.readouterr().out
    assert rc2 == 0, out2

    # allowlist обязан уменьшаться: хитов стало 0 => UNUSED, RC=1
    doc.write_text("чистая кириллица и english\n", encoding="utf-8")
    rc3 = gate_mixedscript.run_gate(str(tmp_path))
    out3 = capsys.readouterr().out
    assert rc3 == 1 and "ALLOWLIST_UNUSED" in out3, out3


def test_g10_masks_separate_cjk_and_adjacency(tmp_path):
    """Маски M1/M2 различают классы: CJK-символ — M1; adjacency — M2; разделители спасают."""
    cjk_hits = gate_mixedscript.scan_text("масса практически均匀\n")
    adj_hits = gate_mixedscript.scan_text("defectв кириллическом\n")
    good_hits = gate_mixedscript.scan_text("эксп'ы и pre-рег и TZ §14.5\n")
    assert [m for _, m, _ in cjk_hits] == ["M1_CJK"]
    assert [m for _, m, _ in adj_hits] == ["M2_ADJ"]
    assert good_hits == []


# ---------------------------------------------------------------- G11: целостность ревью-файлов
import gate_review  # noqa: E402


def test_g11_review_without_verdict_fails_and_verdict_releases(tmp_path, capsys):
    """Дизайн-сценарий (прецедент 07.12: 111 байт вместо ревью): файл-ревью без
    VERDICT => нарушение; добавленная строка VERDICT => чисто. PROMPT_* и RULES_*
    вне скоупа."""
    import gate_review
    dyn = tmp_path / "docs" / "dynamic"
    dyn.mkdir(parents=True)
    (dyn / "X_REVIEW_R1.md").write_text("# Ревью\nVERDICT: PASS_WITH_MINORS\n",
                                        encoding="utf-8")
    (dyn / "Y_REVIEW_R1.md").write_text("# Ревью\n111 байт вместо ревью.\n",
                                        encoding="utf-8")
    (dyn / "PROMPT_Z_REVIEW_R1.md").write_text("# Промпт\n", encoding="utf-8")

    violations, checked, exempt = gate_review.check(str(tmp_path), "1970-01-01T00:00:00Z")
    assert checked == 2, f"PROMPT_* обязан быть вне скоупа: checked={checked}"
    assert violations == ["docs/dynamic/Y_REVIEW_R1.md"], violations

    (dyn / "Y_REVIEW_R1.md").write_text("# Ревью\nVERDICT: REVISE\n", encoding="utf-8")
    violations, checked, exempt = gate_review.check(str(tmp_path), "1970-01-01T00:00:00Z")
    assert violations == [] and checked == 2


# ---------------------------------------------------------------- G12: антипаттерны
import gate_antipatterns  # noqa: E402


def test_g12_ap1_ap2_detect_and_allowlist_releases(tmp_path, monkeypatch, capsys):
    """Дизайн-сценарий: max(., 1e-) => AP1; enumerate+[li, => AP2; half (одна часть)
    => 0; allowlist links=K снимает красный."""
    import datetime as _dt
    import gate_antipatterns
    monkeypatch.setattr(gate_antipatterns, "ADOPT_DATE", _dt.date(2026, 12, 16))
    _git_init(tmp_path)
    exp = tmp_path / "experiments"
    exp.mkdir()
    (exp / "ap1.py").write_text("gain = x / max(d, 1e-30)\n", encoding="utf-8")
    (exp / "ap2.py").write_text(
        "for li, L in enumerate(lay_use):\n    out[li, k] = stat(store[li])\n",
        encoding="utf-8")
    (exp / "half.py").write_text(
        "for li, L in enumerate(lay_use):\n    out[L, k] = stat(store[L])\n",
        encoding="utf-8")

    rc = gate_antipatterns.run_gate(str(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "VIOLATION experiments/ap1.py: AP1" in out, out
    assert "VIOLATION experiments/ap2.py: AP2" in out, out
    assert "experiments/half.py" not in out, "одна часть шаблона не хит"

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G12\texperiments/ap1.py\tlinks=1\tдизайн-тест\n"
        "G12\texperiments/ap2.py\tlinks=1\tдизайн-тест\n", encoding="utf-8")
    rc2 = gate_antipatterns.run_gate(str(tmp_path))
    assert rc2 == 0, capsys.readouterr().out


def test_g12_spec_is_extensible_without_code_change(tmp_path, monkeypatch):
    """Дополняемый список (Запрос 24): новая запись в spec = новый паттерн,
    без правки кода гейта."""
    import json
    import gate_antipatterns
    spec_path = tmp_path / "spec.json"
    spec = {"patterns": [
        {"id": "APX", "name": "тестовый", "regex": "FORBIDDEN_TOKEN", "active": True}]}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    pats = gate_antipatterns.load_spec(str(spec_path))
    assert gate_antipatterns.file_hits("x = FORBIDDEN_TOKEN\n", pats) == ["APX"]
    assert gate_antipatterns.file_hits("x = 1\n", pats) == []


# ---------------------------------------------------------------- G13: поля новых артефактов
import gate_artifact_fields  # noqa: E402


def test_g13_missing_field_fails_and_data_store_does_not(tmp_path):
    """Дизайн-сценарий: claim без meta.finished_at и с чужим status => RC=1;
    data-store (без claim-ключей) не краснеет; deferred-поля не валят."""
    import gate_artifact_fields
    import json
    res = tmp_path / "results"
    res.mkdir()
    good = {"kind": "claim", "machine": "m-r1", "status": "ok",
            "meta": {"started_at": "2026-12-17T09:00:00Z",
                     "finished_at": "2026-12-17T09:30:00Z"}}
    (res / "good.json").write_text(json.dumps(good), encoding="utf-8")
    bad = dict(good)
    bad["status"] = "mystery"
    del bad["meta"]["finished_at"]
    (res / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    (res / "data.json").write_text(json.dumps({"values": [1, 2, 3]}), encoding="utf-8")

    spec = gate_artifact_fields.load_spec()
    spec["epoch"] = "1970-01-01T00:00:00Z"
    violations, checked, exempt, data_skipped, smoke_skipped, deferred = \
        gate_artifact_fields.check(str(tmp_path), spec)
    assert checked == 2 and data_skipped == 1, (checked, data_skipped)
    bad_entry = [v for v in violations if v[0].endswith("bad.json")]
    assert bad_entry, f"bad.json не пойман: {violations}"
    assert any("F2" in m for m in bad_entry[0][1]), bad_entry
    assert any("F4" in m for m in bad_entry[0][1]), bad_entry
    assert len(deferred) == 6, "6 deferred-полей в spec (D1-D6)"


def test_g13_unknown_rule_fails_closed(tmp_path):
    """Неизвестное rule в spec = SystemExit (fail-closed), а не молчаливый PASS."""
    import json
    import gate_artifact_fields
    spec = gate_artifact_fields.load_spec()
    spec["fields"][0] = {"id": "FX", "field": "machine", "rule": "quantum", "active": True}
    obj = {"machine": "m", "status": "ok",
           "meta": {"started_at": "x", "finished_at": "x"}}
    try:
        gate_artifact_fields.check_field(obj, spec["fields"][0])
        raise AssertionError("ожидался SystemExit на неизвестном rule")
    except SystemExit as e:
        assert "quantum" in str(e)


# ---------------------------------------------------------------- G15: trackio в новых скриптах
import gate_trackio  # noqa: E402


def test_g15_new_script_without_trackio_fails_and_allowlist_releases(tmp_path, monkeypatch, capsys):
    """Дизайн-сценарий: новый скрипт без trackio-вызова => RC=1; упоминание в
    комментарии НЕ проходит (маска ловит вызов); allowlist (Kaggle) => RC=0;
    файл, начавший использовать trackio => ALLOWLIST_UNUSED."""
    import datetime as _dt
    import gate_trackio
    monkeypatch.setattr(gate_trackio, "ADOPT_DATE", _dt.date(2026, 12, 16))
    _git_init(tmp_path)
    exp = tmp_path / "experiments"
    exp.mkdir()
    (exp / "kaggle_only.py").write_text(
        "# Kaggle-прогон: trackio на kernel не пишут\nprint('hello')\n",
        encoding="utf-8")

    rc = gate_trackio.run_gate(str(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "VIOLATION experiments/kaggle_only.py" in out, out

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gate_allowlist.txt").write_text(
        "G15\texperiments/kaggle_only.py\tlinks=0\tKaggle-прогон (дизайн-тест)\n",
        encoding="utf-8")
    rc2 = gate_trackio.run_gate(str(tmp_path))
    assert rc2 == 0, capsys.readouterr().out

    (exp / "kaggle_only.py").write_text(
        "import trackio\ntrackio.init(project='prism')\n", encoding="utf-8")
    rc3 = gate_trackio.run_gate(str(tmp_path))
    out3 = capsys.readouterr().out
    assert rc3 == 1 and "ALLOWLIST_UNUSED" in out3, out3


# ------------------------------------------------- run_one preflight (Запрос 25)
def test_run_one_preflight_blocks_new_script_without_trackio_or_prism(tmp_path, capsys):
    """Дизайн-сценарий (Запрос 25): скрипт, НАПИСАННЫЙ ПОСЛЕ ADOPT_DATE и
    запущенный через run_one.sh, обязан быть остановлен ДО лонча:
    без trackio-вызова => G15, без prism-импорта => G9; legacy (mtime до
    ADOPT) проходит со скоуп-пометкой — хук не расширяет скоуп коммит-гейтов."""
    import datetime as _dt
    import run_one_preflight
    new_ts = _dt.datetime(2026, 12, 20).timestamp()
    old_ts = _dt.datetime(2026, 10, 1).timestamp()

    no_trackio = tmp_path / "no_trackio.py"
    no_trackio.write_text("from prism.explog import ExpLog\nprint('нет trackio')\n",
                          encoding="utf-8")
    os.utime(no_trackio, (new_ts, new_ts))
    no_prism = tmp_path / "no_prism.py"
    no_prism.write_text("import trackio\ntrackio.init(project='prism')\n", encoding="utf-8")
    os.utime(no_prism, (new_ts, new_ts))
    good = tmp_path / "good.py"
    good.write_text("from prism.explog import ExpLog\nimport trackio\n", encoding="utf-8")
    os.utime(good, (new_ts, new_ts))
    legacy = tmp_path / "legacy.py"
    legacy.write_text("print('legacy без prism и trackio')\n", encoding="utf-8")
    os.utime(legacy, (old_ts, old_ts))

    rc = run_one_preflight.main([str(no_trackio)])
    out = capsys.readouterr().out
    assert rc == 1 and "G15" in out and "VIOLATION" in out, out

    rc = run_one_preflight.main([str(no_prism)])
    out = capsys.readouterr().out
    assert rc == 1 and "G9" in out and "VIOLATION" in out, out

    assert run_one_preflight.main([str(good)]) == 0, capsys.readouterr().out

    rc = run_one_preflight.main([str(legacy)])
    out = capsys.readouterr().out
    assert rc == 0 and "legacy" in out, out


def test_run_one_preflight_selftest_green(tmp_path):
    """Само-тест модуля (маски + скоуп + RC-семантика) обязан проходить."""
    import run_one_preflight
    assert run_one_preflight.selftest() == 0


# ------------------------------------------------- G14 refexp-status (Запрос 26)
import gate_refexp_status  # noqa: E402


def _g14_repo(tmp_path, head_text):
    """tmp-git-репо с docs/ref-exp.md == head_text (закоммичено)."""
    import subprocess
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "ref-exp.md").write_text(head_text, encoding="utf-8")
    _git_init(tmp_path)
    subprocess.run(["git", "add", "docs/ref-exp.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=tmp_path, check=True)


def test_g14_status_lost_regression_fails(tmp_path, capsys):
    """C1: карточка, имевшая **Status:** в HEAD, потеряла его в рабочем
    дереве => RC=1."""
    base = ("## AT99 — Тестовая линия (CPU)\n\n"
            "**Status:** `ANSWER_YES` (selftest) — всё хорошо.\n")
    _g14_repo(tmp_path, base)
    (tmp_path / "docs" / "ref-exp.md").write_text(
        "## AT99 — Тестовая линия (CPU)\n\nТеперь без статуса.\n", encoding="utf-8")
    rc = gate_refexp_status.run_gate(str(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1 and "C1 STATUS_LOST" in out, out


def test_g14_new_card_without_status_fails_and_noncard_passes(tmp_path, capsys):
    """C2: НОВАЯ карточка (заголовок с идентификатором эксперимента) без
    **Status:** => RC=1; новый раздел без идентификатора => RC=0."""
    base = "## AT99 — Тестовая линия (CPU)\n\n**Status:** `ANSWER_YES` (selftest).\n"
    _g14_repo(tmp_path, base)

    (tmp_path / "docs" / "ref-exp.md").write_text(
        base + "\n## AT98 — Новая карточка (CPU)\n\nТело без статуса.\n", encoding="utf-8")
    rc = gate_refexp_status.run_gate(str(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1 and "C2 NEW_CARD_NO_STATUS" in out, out

    (tmp_path / "docs" / "ref-exp.md").write_text(
        base + "\n## 7. Новый раздел\n\nТело без статуса.\n", encoding="utf-8")
    assert gate_refexp_status.run_gate(str(tmp_path)) == 0, capsys.readouterr().out


def test_g14_debt_status_without_nextstep_budget_fails(tmp_path, capsys):
    """C3: долг (NOT_RESOLVED) без next_step/budget => RC=1; с ними => RC=0
    (Q-CLOSURE §4)."""
    _g14_repo(tmp_path, "## AT99 — Тестовая линия (CPU)\n")
    (tmp_path / "docs" / "ref-exp.md").write_text(
        "## AT99 — Тестовая линия (CPU)\n\n**Status:** `NOT_RESOLVED` — ждём прогонов.\n",
        encoding="utf-8")
    rc = gate_refexp_status.run_gate(str(tmp_path))
    out = capsys.readouterr().out
    assert rc == 1 and "C3 DEBT_MISSING" in out, out

    (tmp_path / "docs" / "ref-exp.md").write_text(
        "## AT99 — Тестовая линия (CPU)\n\n**Status:** `NOT_RESOLVED` (машина r2) — "
        "next_step: P1-перепуск; budget: один CPU-прогон.\n", encoding="utf-8")
    assert gate_refexp_status.run_gate(str(tmp_path)) == 0, capsys.readouterr().out


def test_g14_selftest_green():
    """Само-тест модуля (C1/C2/C3 падают на своих дефектах) обязан проходить."""
    assert gate_refexp_status.selftest() == 0
