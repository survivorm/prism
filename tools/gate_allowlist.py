"""Общий разбор `tools/gate_allowlist.txt` — один на G1/G2/G6.

Зачем отдельный модуль (ревью `docs/dynamic/GATES_R1_CODE_REVIEW.md`, C-1/C-2/C-3 и замечание 8):
три копии разбора в гейтах разошлись поведением — одна теряла причину со знаком `=`, другая
роняла гейт трейсбеком на `links=abc`, третья оставляла `links=None` и тем самым легализовала
**любое** число дефектов в файле. Здесь поведение одно.

Формат записи (ТЗ §5): `GATE<TAB>путь<TAB>ключ=значение<TAB>причина...`
  * `links=<K>` — обязателен для G2 (иначе запись — «широкая маска» и это ошибка, а не снятие);
  * `values=<N>` — необязателен, но если есть — обязан быть целым;
  * всё, что не является `ключ=целое`, считается текстом причины (в т.ч. текст со знаком `=`).
Любая неисправность файла — громкий `SystemExit` с номером строки: гейт не должен падать
трейсбеком из ядра разбора (fail-closed, но внятно).
"""
from __future__ import annotations

import os

KEY_NAMES = ("links", "values")


def _looks_like_key(part):
    name, sep, value = part.partition("=")
    return bool(sep) and name.strip() in KEY_NAMES and value.strip().lstrip("-").isdigit()


def load_entries(path):
    """[{gate, path, meta, reason, lineno}] — без фильтра по гейту."""
    entries = []
    if not os.path.exists(path):
        return entries
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                raise SystemExit(f"gate_allowlist.txt:{lineno}: строка без табуляции: {line!r}")
            meta, reason_parts = {}, []
            for part in parts[2:]:
                if _looks_like_key(part):
                    name, _, value = part.partition("=")
                    meta[name.strip()] = int(value)
                else:
                    reason_parts.append(part.strip())
            entries.append({"gate": parts[0].strip(), "path": parts[1].strip(),
                            "meta": meta, "reason": " ".join(p for p in reason_parts if p),
                            "lineno": lineno})
    return entries


def load_for(gate_id, path, require_links=False):
    """{путь: meta} для одного гейта; require_links=True (G2) запрещает запись без `links=`."""
    out = {}
    for entry in load_entries(path):
        if entry["gate"] != gate_id:
            continue
        if require_links and "links" not in entry["meta"]:
            raise SystemExit(
                f"gate_allowlist.txt:{entry['lineno']}: ALLOWLIST_MALFORMED "
                f"{entry['path']} ({gate_id}) — запись без links=K легализовала бы любое "
                f"число дефектов в файле")
        out[entry["path"]] = entry["meta"]
    return out


def default_path(repo):
    return os.path.join(repo, "tools", "gate_allowlist.txt")
