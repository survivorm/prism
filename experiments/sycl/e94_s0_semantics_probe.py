#!/usr/bin/env python3
"""S0 semantics probe — three questions that decide what E94's corpus actually measured.

Q1 FLAT-PENALTY: E94's shared request template (experiments/exp94_sycl_common.py:22
  NEUTRAL) sent dry_multiplier=1.0, dry_base=1.0, repeat_last_n=0 for EVERY request of
  Q1/Q2/Q3 -- i.e. DRY was NOT off, it was on with multiplier 1.0. In apply_impl the
  penalty is multiplier * base^log2(len) (:3545), so base=1.0 makes it a FLAT
  `multiplier` logit penalty for any token that restarts a match of length >=
  dry_allowed_length(2). If true, every "rep8"-style finding in E94 is one constant
  -1.0 logit bias, identical on both sides of every comparison -- and any E94 contrast
  against a NON-E94 engine was measured under an undisclosed active penalty.
  Probe: same prompt with dry_multiplier 0 vs 1 (base 1) -> the per-position logprob
  difference IS the penalty the server applied.

Q2 PROMPT-IN-WINDOW: does a request's own prompt enter ctx->last_tokens at the first
  generated position? TZ §3 said yes (server re-prefills prompt+generated through
  sampler accept, n_keep=0); the TZ reviewer said no (accept only after sampling).
  Probe: echo=true+logprobs reports every position; a difference at a PROMPT position
  proves the prompt is in the window.

Q3 BREAKERS: does the request-level dry_sequence_breakers array reach the sampler, or is
  it silently the CLI default? (Already partly answered: [] -> HTTP 400, so the field is
  read; this confirms a non-default value changes behaviour.)

CPU-only, gemma-2b, port 8099. Does not touch the iGPU.
"""
import json
import sys
import urllib.request
import urllib.error

URL = "http://127.0.0.1:8099/v1/completions"
# 'one two three four five' x3 then 'one two three' -> the tail repeat restarts a match
P = ("One two three four five one two three four five one two three four five "
     "one two three four five one two")


def raw(extra, timeout=240):
    b = {"model": "x", "prompt": P, "max_tokens": 1, "temperature": 0,
         "echo": True, "logprobs": 5, "seed": 42}
    b.update(extra)
    r = urllib.request.Request(URL, data=json.dumps(b).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e:
        return {"HTTP_ERROR": e.code, "body": e.read().decode()[:200]}
    except Exception as e:
        return {"ERR": repr(e)[:200]}


def grid(d):
    """position -> {token_id: logprob} (new server schema: content[] with bytes/id)"""
    if "choices" not in d:
        return None
    lp = d["choices"][0].get("logprobs") or {}
    out = []
    for pos in lp.get("content") or []:
        tops = pos.get("top_logprobs") or []
        out.append({t["id"]: t["logprob"] for t in tops if "id" in t})
    return out


def diffs(A, B):
    ga, gb = grid(A), grid(B)
    if not ga or not gb:
        return None, None, (A.get("HTTP_ERROR") or A.get("ERR") or A.get("error"))
    n = min(len(ga), len(gb))
    out = []
    for i in range(n):
        common = set(ga[i]) & set(gb[i])
        out.append(max((ga[i][t] - gb[i][t] for t in common), default=None))
    return out, len(ga), None


E94 = {"dry_multiplier": 1.0, "dry_base": 1.0, "repeat_penalty": 1.0,
       "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_last_n": 0,
       "xtc_probability": 0.0, "mirostat": 0}
BR = ["\n", ":", "\"", "*"]


def main():
    print("prompt words:", len(P.split()))
    base = raw({"dry_multiplier": 0.0})

    for name, extra in (
        ("E94-AS-SENT (mult 1.0, base 1.0, no last_n, no breakers)",
         dict(E94)),
        ("mult 1.0 base 1.0 + default breakers", dict(E94, dry_sequence_breakers=BR)),
        ("mult 2.0 base 1.0 (flatness test: expect 2.0 if flat)",
         dict(E94, dry_multiplier=2.0)),
        ("mult 1.8 base 1.75 (upstream default)",
         {"dry_multiplier": 1.8, "dry_base": 1.75, "dry_sequence_breakers": BR}),
    ):
        d = raw(extra)
        dd, npos, err = diffs(d, base)
        if dd is None:
            print(f"[{name}] ERR {err} {json.dumps(d)[:150]}")
            continue
        nz = [(i, v) for i, v in enumerate(dd) if v is not None and abs(v) > 1e-4]
        last = len(dd) - 1
        pr = [v for i, v in nz if i != last]
        gen = [v for i, v in nz if i == last]
        print(f"[{name}]")
        print(f"   positions={npos} nonzero-diff={len(nz)} (prompt-side {len(pr)}, gen-side {len(gen)})")
        if nz:
            vals = sorted({round(v, 3) for _, v in nz})
            print(f"   distinct penalty values: {vals}")
            print(f"   first nonzero pos: {nz[0][0]}  last: {nz[-1][0]}  (gen pos = {last})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
