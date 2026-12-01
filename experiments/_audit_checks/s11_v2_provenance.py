"""Общий провенанс для S11 v2 зондов (s11_v2_premise_probe.py, s11_v2_uniform_null_probe.py).

Зачем (ревью архитектора S11 v2, 02.12): числа дизайна `docs/dynamic/S11_INSTRUMENT_V2_DESIGN.md`
§2/§4 опирались на прогоны, писавшие в `/tmp`, — `/tmp` volatile, артефакта в репозитории нет,
числа невоспроизводимы. Оба зонда переведены на штатный путь `results/local_probe/` и обязаны
писать ОДИН и тот же набор полей провенанса, поэтому он вынесен сюда (иначе два зонда
разъезжаются схемой — класс «разная статистика на двух сторонах» из AGENTS.md п.1).

Блок `provenance` в артефакте: `script`, `script_sha256`, `git_head`, `git_script_dirty`,
`started_at`, `finished_at`, `wall_s`, `log`, `log_md5`, `log_md5_scope`, `device`, `model`,
`seed`, `n_docs`, `threads`, `libs`.

ЛОГ и его md5. Лог пишет сам скрипт (stdout+stderr транслируются в файл), а `log_md5` считается
по ЗАМОРОЖЕННОМУ снимку: скрипт печатает строку, начинающуюся с `LOG_MD5_FROZEN`, закрывает файл,
хаэширует все байты лога включительно по эту строку, и только потом пишет артефакт. Строки,
написанные после заморозки через `post()` (`ARTIFACT ...`, `*_PROBE_DONE`), дописываются в конец
лога, но в хэш не входят — иначе поле `log_md5` не могло бы быть записано в файл, который оно
хэширует (тот же компромисс, что `md5_snapshot` в at0_14/at0_15). Проверка снаружи:

    python3 - <<'PY'
    import hashlib, json
    log = "logs/S11/s11_v2_uniform_null.log"
    art = "results/local_probe/s11_v2_uniform_null.json"
    raw = open(log, "rb").read()
    cut = raw.index(b"LOG_MD5_FROZEN")
    cut = raw.index(b"\n", cut) + 1
    rec = json.load(open(art))["provenance"]["log_md5"]
    got = hashlib.md5(raw[:cut]).hexdigest()
    print("LOG_MD5_OK" if got == rec else f"LOG_MD5_MISMATCH {got} != {rec}")
    PY

ВОСПРОИЗВОДИМОСТЬ (замер 02.12, а не предположение — AGENTS.md п.11). Два процесса одного и того
же неизменённого скрипта (gpt2, CPU/fp32, 8 доков) дают: внутрипроцессный повтор плеча — ровно
0.0 (`identity_zero`); между процессами значения, из которых состоит `phi` (сетка 0.0025),
совпали побитово, а СЫРЫЕ максимумы `maxdH_all` / `maxdH_mid1` / `maxdH_meas` разошлись на
~1e-6 относительно. Причина расхождения сырых максимумов не установлена; зафиксировано как факт
гейтом `bitcheck`: приёмка считается по полям, на которые ссылается дизайн, а полный diff
публикуется, чтобы класс «что не воспроизводится» был виден, а не скрыт.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FREEZE_PREFIX = "LOG_MD5_FROZEN"
PROBE_DIR = "results/local_probe"
LOG_DIR = "logs/S11"


def abspath(rel):
    return rel if os.path.isabs(rel) else os.path.join(REPO, rel)


def disp(path):
    """Путь для лога/артефакта: внутри репо — относительный, снаружи — абсолютный как есть
    (иначе ad-hoc прогон в /tmp плохал в лог `../../../tmp/...` вместо читаемого пути)."""
    p = abspath(path)
    return os.path.relpath(p, REPO) if p.startswith(REPO + os.sep) else p


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _git(*args):
    try:
        r = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, timeout=30)
        return (r.stdout or "").strip() or None
    except Exception:                                     # noqa: BLE001 — провенанс не должен ронять прогон
        return None


def git_head():
    return _git("rev-parse", "HEAD")


def git_dirty(rel_path):
    """True, если файл изменён/не отслеживается (числа артефакта тогда не привязаны к коммиту)."""
    out = _git("status", "--porcelain", "--", rel_path)
    return None if out is None and _git("rev-parse", "HEAD") is None else bool(out)


class RunLog:
    """stdout+stderr → терминал И в файл лога; `freeze()` возвращает md5 снимка."""

    def __init__(self, rel_path):
        self.rel = disp(rel_path)
        self.path = abspath(rel_path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")
        self._out, self._err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = self, self
        self.frozen_md5 = None

    def write(self, s):
        for st in (self._out, self.f):
            try:
                st.write(s)
                st.flush()
            except Exception:                             # noqa: BLE001 — лог не роняет прогон
                pass
        return len(s)

    def flush(self):
        for st in (self._out, self.f):
            try:
                st.flush()
            except Exception:                             # noqa: BLE001
                pass

    def isatty(self):
        try:
            return bool(self._err.isatty())
        except Exception:                                 # noqa: BLE001
            return False

    def freeze(self):
        """Печатает маркер заморозки, закрывает лог, возвращает md5 снимка (включая строку маркера)."""
        self.write(f"{FREEZE_PREFIX}: md5 ниже считается по байтам лога включительно по эту строку; "
                   f"строки после неё (ARTIFACT/*_DONE, пишутся через post()) в хэш не входят\n")
        self.flush()
        self.f.close()
        sys.stdout, sys.stderr = self._out, self._err
        self.frozen_md5 = md5_file(self.path)
        return self.frozen_md5

    def post(self, s):
        """Строка ПОСЛЕ freeze(): в терминал и в КОНЕЦ лога, но уже не под записанный md5.

        Нужна ровно для того, чтобы маркер выполнения (`*_PROBE_DONE`) физически лежал в файле
        лога: print() после freeze() идёт только в терминал (файл закрыт и восстановлен stdout),
        а записать маркер до freeze() нельзя было бы честно — артефакт ещё не написан.
        """
        try:
            self._out.write(s)
            self._out.flush()
        except Exception:                                 # noqa: BLE001
            pass
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(s)
            f.flush()
            os.fsync(f.fileno())


def build_provenance(script_file, log, started_wall, seed, seed_note, n_docs, model, device,
                     extra=None):
    rel_script = os.path.relpath(abspath(script_file), REPO)
    prov = {
        "script": rel_script,
        "script_sha256": sha256_file(abspath(script_file)),
        "git_head": git_head(),
        "git_script_dirty": git_dirty(rel_script),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started_wall)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wall_s": round(time.time() - started_wall, 3),
        "log": log.rel,
        "log_md5": log.frozen_md5,
        "log_md5_scope": (f"байты лога включительно по строку, начинающемуся с {FREEZE_PREFIX}; "
                          "строки после неё (ARTIFACT, *_DONE) в хэш не входят"),
        "device": device,
        "model": model,
        "seed": seed,
        "seed_note": seed_note,
        "n_docs": int(n_docs),
    }
    try:
        import torch
        prov["threads"] = {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                           "torch_get_num_threads": torch.get_num_threads(),
                           "torch_get_num_interop_threads": torch.get_num_interop_threads()}
        prov["libs"] = {"torch": torch.__version__}
    except Exception:                                     # noqa: BLE001
        prov["threads"] = {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
        prov["libs"] = {}
    try:
        import numpy as np
        prov["libs"]["numpy"] = np.__version__
    except Exception:                                     # noqa: BLE001
        pass
    if extra:
        prov.update(extra)
    return prov


# --- сверка с прежним артефактом (приёмка «бит-в-бит», допуск 0) ------------------------------

ABSENT = "<absent>"
UNRESOLVED = "<UNRESOLVED>"


def get_path(obj, path):
    """Значения по dotted-пути с `[*]` по спискам: 'per_doc[*].d' -> [d_0, d_1, ...].

    Не-словарь на пути и отсутствующий ключ возвращаются специальными маркерами: молча
    подставить заглушку значит получить ложное «identical=True» на сравнении двух заглушек
    (ловушка найдена на само-аудите: 'per_doc[*].d' из-за replace'а '[*]' → '.[*].' не раскрывался
    и давал ['<non-dict>'] с обеих сторон). Поэтому не-разрешённый путь помечается UNRESOLVED и
    bitcheck считает приёмку НЕ пройденной.
    """
    cur = [obj]
    for part in path.replace("[*]", ".*.").strip(".").split("."):
        if not part:
            continue
        nxt = []
        for c in cur:
            if part == "*":
                if isinstance(c, list):
                    nxt.extend(c)
                else:
                    nxt.append(UNRESOLVED)
            elif isinstance(c, dict):
                nxt.append(c[part] if part in c else ABSENT)
            else:
                nxt.append(UNRESOLVED)
        cur = nxt
    return cur


def deep_diff(a, b, path="", acc=None):
    """Полный diff по repr (бит-в-бит для float): [(путь, repr_a, repr_b), ...]."""
    if acc is None:
        acc = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                acc.append((f"{path}/{k}", "<absent>" if k not in a else repr(a[k]),
                            "<absent>" if k not in b else repr(b[k])))
            else:
                deep_diff(a[k], b[k], f"{path}/{k}", acc)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            acc.append((f"{path}/len", repr(len(a)), repr(len(b))))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                deep_diff(x, y, f"{path}[{i}]", acc)
    else:
        if repr(a) != repr(b):
            acc.append((path, repr(a), repr(b)))
    return acc


def rel_delta(x, y):
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if x == y:
        return 0.0
    den = max(abs(x), abs(y))
    return abs(x - y) / den if den else None


def bitcheck(ref_path, new_obj, required, skip_prefixes=("/provenance", "/bitcheck")):
    """Два уровня: (A) обязательные поля — допуск 0; (B) полный diff — публикуется как факт.

    `skip_prefixes` — служебные блоки нового артефакта, которых нет в ref (провенанс, сама сверка):
    их отсутствие в ref не является расхождением чисел.
    """
    out = {"ref": disp(ref_path) if ref_path else None,
           "required_fields": list(required)}
    if not ref_path or not os.path.exists(abspath(ref_path)):
        out.update({"ran": False, "reason": "ref-артефакт не задан или отсутствует",
                    "required_identical": None})
        return out
    ref = json.load(open(abspath(ref_path), encoding="utf-8"))
    out["ref_sha256"] = sha256_file(abspath(ref_path))
    fields = {}
    ok = True
    unresolved = []
    for p in required:
        a, b = get_path(ref, p), get_path(new_obj, p)
        if any(UNRESOLVED in repr(v) for v in a + b):
            unresolved.append(p)
        same = repr(a) == repr(b) and p not in unresolved
        ok = ok and same
        fields[p] = {"identical": same, "ref": repr(a), "new": repr(b)}
    full = [d for d in deep_diff(ref, new_obj) if not any(d[0].startswith(s) for s in skip_prefixes)]
    added = [p for p, x, _ in full if x == "<absent>"]          # в r2 добавилось схемой
    removed = [p for p, _, y in full if y == "<absent>"]        # в r2 пропало
    changed = [d for d in full if d[1] != "<absent>" and d[2] != "<absent>"]
    rels = [r for r in (rel_delta(x, y) for _, x, y in changed) if r is not None]
    out.update({"ran": True, "required_identical": bool(ok), "fields": fields,
                "unresolved_fields": unresolved,
                "full_diff_n": len(full),
                "full_diff_changed_n": len(changed),
                "full_diff_added_n": len(added),
                "full_diff_removed_n": len(removed),
                "full_diff_worst_rel": max(rels) if rels else None,
                "full_diff_changed_paths": [d[0] for d in changed][:40],
                "full_diff_added_paths": added[:40],
                "full_diff_removed_paths": removed[:40],
                "note": ("required_identical — приёмка (допуск 0) по полям, на которые ссылается "
                         "дизайн; full_diff_changed — поля, которые НЕ воспроизводимы бит-в-бит "
                         "(публикуются); added/removed — различия схемы r1→r2, не чисел.")})
    return out


def print_bitcheck(bc):
    print(f"BITCHECK ref={bc.get('ref')} sha256={str(bc.get('ref_sha256'))[:16]} "
          f"fields={','.join(bc.get('required_fields') or [])}", flush=True)
    for p, f in (bc.get("fields") or {}).items():
        print(f"BITCHECK_FIELD {p} identical={f['identical']} ref={f['ref']} new={f['new']}", flush=True)
    print(f"BITCHECK_RESULT required_identical={bc.get('required_identical')} "
          f"changed={bc.get('full_diff_changed_n')} added={bc.get('full_diff_added_n')} "
          f"removed={bc.get('full_diff_removed_n')} "
          f"unresolved={bc.get('unresolved_fields')} "
          f"full_diff_worst_rel={bc.get('full_diff_worst_rel')}", flush=True)
    for p in (bc.get("full_diff_changed_paths") or []):
        print(f"BITCHECK_DIFF {p}", flush=True)
    for p in (bc.get("full_diff_removed_paths") or []):
        print(f"BITCHECK_REMOVED {p}", flush=True)


def load_ref_env(default=None):
    """REF-артефакт для сверки: env S11_PROBE_REF (пустая строка = сверку не делать)."""
    v = os.environ.get("S11_PROBE_REF", default or "")
    return v or None
