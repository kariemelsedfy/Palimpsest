#!/usr/bin/env python3
"""Measure an author's rhythm, and score rewrites against it. No GPU or packages needed.

  profile  learn the author's normal range from chunks.jsonl (leave val and test books out)
  check    does the score separate real author text from bland text? also compares two sets
  pick     choose the best candidate for each passage

Anything inside the author's normal range (10th to 90th percentile) scores 0. Only values
outside it are penalised, so picking does not push every passage towards the average.
"""
import argparse, json, random, re, statistics as st, sys

ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|vs|cf|ca|c|v|vv|ch|chs|p|pp|no|vol|ed|eds|"
                  r"e\.g|i\.e|etc|al|[A-Z])\.$")


def sentences(par):
    out, start = [], 0
    for m in re.finditer(r"[.!?]+[\"'”’)\]]*(?=\s+[\"'“‘(\[]*[A-Z0-9])", par):
        piece = par[start:m.end()].strip()
        if m.group() == "." and ABBR.search(piece):
            continue
        out.append(piece)
        start = m.end()
    out.append(par[start:].strip())
    return [s for s in out if re.search(r"\w", s)]


def features(text):
    pars = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    sents = [s for p in pars for s in sentences(p)]
    n = [len(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", s)) for s in sents]
    n = [x for x in n if x]
    if len(n) < 4:
        return None
    w, k, mean = sum(n), len(n), st.mean(n)

    def per100(rx):
        return 100 * len(re.findall(rx, text)) / w

    return {
        "sentence length": mean,
        "length spread": st.pstdev(n) / mean,
        "jump between neighbours": st.mean(abs(a - b) for a, b in zip(n, n[1:])) / mean,
        "short sentences": sum(x <= 8 for x in n) / k,
        "long sentences": sum(x >= 35 for x in n) / k,
        "questions": sum("?" in s[-3:] for s in sents) / k,
        "starts with But/And/So/Or": sum(bool(re.match(r"\W*(But|And|So|Or|Yet)\b", s)) for s in sents) / k,
        "commas": per100(r","),
        "semicolons and colons": per100(r"[;:](?!\d)"),
        "dashes": per100(r"—|--|\s–\s"),
        "brackets": per100(r"\("),
        "contractions": per100(r"\b\w+(?:n['’]t|['’](?:re|ve|ll|d|m))\b"),
        "I, we, you": per100(r"\b(?:I|[Ww]e|[Uu]s|[Oo]ur|[Yy]ou|[Yy]our|[Mm]y|me)\b"),
    }


BURST = ("length spread", "jump between neighbours", "short sentences", "long sentences")


def pct(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def penalty(feats, prof):
    """0 = fully inside the author's normal range. Burstiness features count double."""
    tot = weight = 0
    for name, p in prof["features"].items():
        v = feats[name]
        gap = max(p["low"] - v, v - p["high"], 0) / p["scale"]
        k = 2 if name in BURST else 1
        tot += k * min(gap, 3)
        weight += k
    return tot / weight


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def clean(t):
    return re.sub(r"</?(?:bland|rewrite)>", "", t).strip()


def load(spec):
    """file.jsonl:field"""
    path, _, field = spec.rpartition(":")
    if not path:
        sys.exit(f"Write {spec!r} as file.jsonl:field")
    data = [r for r in rows(path) if r.get("variant") != "identity"]
    return [f for f in (features(t) for t in dict.fromkeys(clean(r[field]) for r in data)) if f]


def cmd_profile(a):
    data = [r for r in rows(a.chunks) if r["book"] not in a.exclude_books]
    fs = [f for f in (features(r["text"]) for r in data) if f]
    if len(fs) < 30:
        sys.exit(f"Only {len(fs)} usable passages. Use at least 30, ideally hundreds.")
    prof = {"passages": len(fs), "features": {}}
    for name in fs[0]:
        x = [f[name] for f in fs]
        prof["features"][name] = {"low": pct(x, .1), "median": pct(x, .5), "high": pct(x, .9),
                                  "mean": st.mean(x), "scale": st.pstdev(x) or 1.0}
    with open(a.out, "w") as f:
        json.dump(prof, f, indent=1)
    print(f"{len(fs)} passages -> {a.out}\n{'':28}{'low':>8}{'median':>8}{'high':>8}")
    for name, p in prof["features"].items():
        print(f"{name:28}{p['low']:8.2f}{p['median']:8.2f}{p['high']:8.2f}")


def auc(real, other):
    """Chance that a random real passage scores better than a random other one."""
    return sum((r < o) + .5 * (r == o) for r in real for o in other) / (len(real) * len(other))


def cmd_check(a):
    prof = json.load(open(a.profile))
    real, other = load(a.real), load(a.other)
    if not real or not other:
        sys.exit("No usable passages in one of the files.")
    rng = random.Random(0)
    real, other = (rng.sample(x, min(1000, len(x))) for x in (real, other))
    print(f"{'average per passage':28}{'real':>8}{'other':>8}")
    for name in prof["features"]:
        x, y = st.mean(f[name] for f in real), st.mean(f[name] for f in other)
        gap = abs(x - y) / prof["features"][name]["scale"]
        print(f"{name:28}{x:8.2f}{y:8.2f}{'   <- off' if gap > .5 else ''}")
    s = auc([penalty(f, prof) for f in real], [penalty(f, prof) for f in other])
    print(f"\nThe score prefers the real passage {100 * s:.0f}% of the time (50% = can't tell).")


def cmd_pick(a):
    prof = json.load(open(a.profile))
    rng = random.Random(0)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows(a.candidates):
            scored = []
            for c in r["candidates"]:
                ft = features(clean(c))
                scored.append((round(penalty(ft, prof), 3) if ft else 9.0, rng.random(), c))
            if not scored:
                continue
            best = min(scored)
            f.write(json.dumps({**{k: v for k, v in r.items() if k != "candidates"},
                                "text": clean(best[2]), "rhythm_penalty": best[0]},
                               ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} passages -> {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("profile")
    c.add_argument("--chunks", default="chunks.jsonl")
    c.add_argument("--exclude-books", nargs="*", default=[])
    c.add_argument("--out", default="profile.json")
    c.set_defaults(fn=cmd_profile)
    c = s.add_parser("check")
    c.add_argument("--profile", default="profile.json")
    c.add_argument("--real", default="data/test.jsonl:target")
    c.add_argument("--other", default="data/test.jsonl:input")
    c.set_defaults(fn=cmd_check)
    c = s.add_parser("pick")
    c.add_argument("--profile", default="profile.json")
    c.add_argument("--candidates", required=True, help='jsonl rows: {"id": ..., "candidates": [...]}')
    c.add_argument("--out", default="picked.jsonl")
    c.set_defaults(fn=cmd_pick)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
