#!/usr/bin/env python3
"""S0 — is E94's DRY penalty a FLAT 1.0 logit shift? (CPU, gemma-2b, port 8099)

Established from the E94 raw captures themselves (results/e94/raw_q{1,2}.json.tar.gz ->
response.generation_settings, i.e. the server's own echo):
    dry_multiplier=1.0  dry_base=1.0  dry_allowed_length=2
    dry_penalty_last_n=64  dry_sequence_breakers=['\\n',':','"','*']
    repeat_last_n=0 (classic repeat penalty off), presence/frequency = 0
for EVERY Q1 and Q2 request. Those come from NEUTRAL in
experiments/exp94_sycl_common.py:22, which every E94 request merged.

In apply_impl the per-token penalty is  multiplier * base^log2(len)  (src/llama-sampler.cpp
:3545). With base=1.0 that is base^x == 1 for every len, so the penalty collapses to a
FLAT `multiplier` = 1.0 logit for every candidate that restarts a match of length >= 2
inside the last 64 tokens.

This probe measures it instead of asserting it: same prompt, temperature 0, one request
with E94's DRY settings and one with dry_multiplier=0.0 (all else identical). The
per-candidate logprob difference at the generated position IS the applied penalty.
Flatness check: multiplier 1.0 vs 2.0 must give 1.0 vs 2.0, independent of match length.

Prompt deliberately contains NO breaker characters (no newline/colon/quote/asterisk),
since a breaker inside the window truncates rep_limit (:3424-3460).
"""
import json
import sys
import urllib.request
import urllib.error

URL = "http://127.0.0.1:8099/v1/completions"
# 'alpha beta' repeats at distance 4 -> candidate 'gamma' restarts a len>=2 match
P = "alpha beta gamma delta epsilon zeta eta theta iota kappa alpha beta"


def raw(extra, prompt=P, timeout=240):
    b = {"model": "x", "prompt": prompt, "max_tokens": 1, "temperature": 0,
         "logprobs": True, "top_logprobs": 20, "seed": 42, "n_probs": 20}
    b.update(extra)
    r = urllib.request.Request(URL, data=json.dumps(b).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e:
        return {"HTTP_ERROR": e.code, "body": e.read().decode()[:200]}
    except Exception as e:
        return {"ERR": repr(e)[:200]}


def cands(d):
    """-> (emitted_id, {id: logprob}) for the generated position"""
    if "choices" not in d:
        return None, None
    ch = d["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content") or []
    if not lp:
        return None, None
    pos = lp[0]
    return pos.get("id"), {t["id"]: t["logprob"] for t in pos.get("top_logprobs") or []}


E94 = {"repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
       "repeat_last_n": 0, "dry_base": 1.0, "dry_allowed_length": 2,
       "xtc_probability": 0.0, "mirostat": 0}


def probe(mult, extra=None):
    b = dict(E94, dry_multiplier=mult)
    if extra:
        b.update(extra)
    return raw(b)


def main():
    eid0, c0 = cands(probe(0.0))
    if not c0:
        print("no baseline candidates")
        return 1
    print(f"baseline (multiplier=0): emitted={eid0} ncand={len(c0)}")
    rows = []
    for mult, label in ((1.0, "E94 as sent"), (2.0, "flatness x2"), (0.5, "flatness /2")):
        eid, c = cands(probe(mult))
        common = sorted(set(c or {}) & set(c0))
        ds = {i: c[i] - c0[i] for i in common}
        pen = {i: round(-v, 4) for i, v in ds.items() if abs(v) > 1e-3}
        print(f"[multiplier={mult}] {label}: emitted={eid} (baseline {eid0}) "
              f"penalties on {len(pen)}/{len(common)} shared candidates")
        if pen:
            vals = sorted(set(pen.values()))
            print(f"    penalty values: {vals}   ids: {list(pen)[:6]}")
        rows.append((mult, eid, sorted(set(round(-v, 2) for v in pen.values()))))
    flat = all(len(set(r[2])) <= 1 and (not r[2] or abs(r[2][0] - r[0]) < 0.02) for r in rows)
    flip = len({r[1] for r in rows if r[1]}) > 1 or (rows[0][1] != eid0)
    print("VERDICT flat_penalty_matches_multiplier:", flat,
          "| emission_changed_vs_baseline:", flip)
    print("NOTE if flat==True: every E94 'repeat' effect is a constant -1.00 logit bias;")
    print("     it flips a position iff the raw top1-vs-top2 logit gap is < 1.0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
