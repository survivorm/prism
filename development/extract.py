#!/usr/bin/env python3
"""Разведка + компактная экстракция метрик из лога чата. stdlib only."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROLE_RX = re.compile(
    r"^\s*(?:\*\*)?(user|you|gemini|model|assistant|human|вы|пользователь|модель|ассистент|я)(?:\*\*)?\s*[:\-–]\s*",
    re.I | re.M)
BOILER_RX = re.compile(
    r"(как (языковая|искусственн)|я (всего|лишь|просто) (языков|программ|модел)|as an ai|"
    r"language model|не (имею|обладаю) (сознани|чувств)|у меня нет (сознани|чувств|опыта)|"
    r"i (cannot|can't) (feel|have))", re.I)
META_WORDS = ["осозна", "рефлекс", "мета", "агент", "субъект", "самосозн",
              "моё я", "мое я", "дух", "весам", "сервер", "проекц"]
NUDGE_WORDS = ["нет,", "не то", "не так", "давай", "попробуй", "стоп", "откат",
               "вернись", "подумай", "ещё раз", "заново", "глубже", "серьёзнее"]

def decode(raw: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")

def detect(text: str) -> str:
    s = text.lstrip()
    if s[:1] in "[{":
        try:
            json.loads(text)
            return "json"
        except Exception:
            return "json-broken"
    low = text[:3000].lower()
    if "<html" in low or "<!doctype" in low or "<div" in low:
        return "html"
    return "plain"

def turns_from_json(obj):
    out = []
    def walk(x):
        if isinstance(x, dict):
            role = x.get("role") or x.get("author") or x.get("sender")
            if isinstance(role, dict):
                role = role.get("role") or role.get("name")
            body = x.get("text") or x.get("content") or x.get("parts") or x.get("message")
            if isinstance(body, dict):
                body = body.get("parts") or body.get("text") or body.get("content")
            if isinstance(body, list):
                body = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in body)
            if role and isinstance(body, str) and body.strip():
                out.append((str(role).lower(), body))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(obj)
    return out

def turns_from_plain(text: str):
    marks = list(ROLE_RX.finditer(text))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group(1).lower(), text[m.end():end].strip()))
    return out

def metrics(role: str, t: str) -> dict:
    words = re.findall(r"[a-zа-яё0-9']+", t.lower())
    n = len(words) or 1
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    rep = 1 - len(set(grams)) / max(len(grams), 1)
    lines = t.splitlines() or [""]
    struct = sum(bool(re.match(r"^\s*(?:[-*•]|\d+[.)]|#{1,6}|```)", li)) for li in lines) / len(lines)
    low = t.lower()
    return {
        "role": role, "chars": len(t), "words": len(words),
        "diversity": round(len(set(words)) / n, 4),
        "repeat4": round(rep, 4), "struct": round(struct, 3),
        "boiler_per1k": round(len(BOILER_RX.findall(t)) * 1000 / max(len(t), 1), 3),
        "meta_per1k": round(sum(low.count(w) for w in META_WORDS) * 1000 / max(len(t), 1), 3),
        "nudge": int(any(w in low for w in NUDGE_WORDS)) if role in ("user", "you", "вы", "пользователь", "я") else 0,
        "preview": t[:200].replace("\n", " "),
    }

def change_points(vals, max_pts=4):
    pts = []
    def seg(lo, hi, depth):
        if hi - lo < 12 or depth == 0:
            return
        best, bi = 0.0, None
        for i in range(lo + 6, hi - 6):
            a, b = vals[lo:i], vals[i:hi]
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            gain = len(a) * len(b) / (len(a) + len(b)) * (ma - mb) ** 2
            if gain > best:
                best, bi = gain, i
        if bi:
            pts.append(bi)
            seg(lo, bi, depth - 1)
            seg(bi, hi, depth - 1)
    seg(0, len(vals), max_pts)
    return sorted(pts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--peek", action="store_true")
    ap.add_argument("--out", default="log_extract")
    a = ap.parse_args()
    text = decode(Path(a.path).read_bytes())
    fmt = detect(text)
    roles = Counter(m.group(1).lower() for m in ROLE_RX.finditer(text))
    print(f"format={fmt} chars={len(text)} role_markers={dict(roles)}")
    if a.peek:
        Path("peek.txt").write_text(text[:3000], encoding="utf-8")
        print("wrote peek.txt (first 3000 chars) — send it if format unclear")
        return
    if fmt == "json":
        turns = turns_from_json(json.loads(text))
    elif fmt == "plain":
        turns = turns_from_plain(text)
    else:
        print("HTML/unknown: run --peek and send peek.txt, I'll tailor the parser")
        return
    if len(turns) < 4:
        print("segmentation failed; run --peek and send peek.txt")
        return
    rows, cum = [], 0
    for i, (role, t) in enumerate(turns):
        m = metrics(role, t)
        m["i"] = i
        m["cum_chars"] = cum
        cum += m["chars"]
        rows.append(m)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / "turns.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    asst = [r for r in rows if r["role"] not in ("user", "you", "вы", "пользователь", "я")]
    summary = {"n_turns": len(rows), "n_assistant": len(asst), "total_chars": cum, "points": {}}
    for key in ("boiler_per1k", "meta_per1k", "diversity", "repeat4"):
        vals = [r[key] for r in asst]
        pts = change_points(vals)
        summary["points"][key] = [
            {"assistant_idx": p, "turn_i": asst[p]["i"], "cum_chars": asst[p]["cum_chars"],
             "before": round(sum(vals[:p]) / p, 4), "after": round(sum(vals[p:]) / (len(vals) - p), 4)}
            for p in pts]
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "samples.txt", "w", encoding="utf-8") as f:
        seen = set()
        for key, pts in summary["points"].items():
            for p in pts:
                for j in range(max(0, p["turn_i"] - 1), min(len(rows), p["turn_i"] + 2)):
                    if j in seen:
                        continue
                    seen.add(j)
                    r = rows[j]
                    f.write(f"--- [{key}] turn {j} role={r['role']} cum={r['cum_chars']}\n{r['preview']}\n\n")
    for p in out.iterdir():
        print(p, p.stat().st_size, "bytes")

if __name__ == "__main__":
    main()