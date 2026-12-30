#!/usr/bin/env python3
"""Step 7 evaluation.  Systems compared on each test set:
  input      the untouched bland text
  prompted   an ordinary instruct LLM asked to rewrite in the author's style (baseline.py prompted)
  single     one sample from the fine-tuned model, no checks            (rewrite.py --single)
  best8      8 samples -> reject bad ones -> pick by rhythm              (rewrite.py)

  python evaluate.py prep-heldout --data data_run2 --out heldout.jsonl    # one bland version per held-out chunk
  python evaluate.py score --set heldout=heldout:prompted.jsonl,single.jsonl,best8.jsonl  [--set fresh=...]
  python evaluate.py sheet --set ... --n 30 --out sheet   # blind shuffled sheet + key for human readers

Metrics (all measured, nothing assumed):
  facts kept     share of passages where no number/name was lost or added (make_pairs.problem, both directions,
                 overlap test off) AND embedding similarity to the input >= 0.75; plus mean similarity
  rhythm penalty mean rhythm.penalty vs the author profile (0 = inside the author's normal range; lower is better)
  copied text    share of passages containing >= 1 run of 8 words from the training books that was not in the input
  fallback       share of best8 passages where all 8 candidates failed and the original was returned
"""
import argparse, csv, html, json, os, random, re, statistics as st
from types import SimpleNamespace

import make_pairs as mp
import rhythm
from rewrite import COPY_N, train_ngrams

SYSTEMS = ["input", "prompted", "single", "best8"]


def load(path):
    return {r["id"]: r for r in mp.read_jsonl(path)}


def sets_from_args(specs):
    """--set name=input.jsonl:prompted.jsonl,single.jsonl,best8.jsonl  (input.jsonl before the colon)"""
    out = {}
    for s in specs:
        name, rest = s.split("=", 1)
        inp, files = rest.split(":", 1)
        out[name] = {"input": inp, **dict(zip(SYSTEMS[1:], files.split(",")))}
    return out


def cmd_prep(a):
    rows = mp.read_jsonl(os.path.join(a.data, "test.jsonl"))
    by = {}
    for r in rows:
        if r["variant"] == "identity":
            continue
        by.setdefault(r["id"], []).append(r)
    rng = random.Random(0)
    out = []
    for cid in sorted(by):
        r = rng.choice(by[cid])
        src = re.sub(r"^<bland>\n|\n</bland>\n<rewrite>\n$", "", r["input"])
        out.append({"id": cid, "variant": r["variant"], "text": src,
                    "original": r["target"].replace("\n</rewrite>", "")})
    mp.write_jsonl(a.out, out)
    print(len(out), "held-out passages ->", a.out)


def cmd_score(a):
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(a.sim_model)
    prof = json.load(open(a.profile))
    grams = train_ngrams(a.chunks, set(a.exclude_books))
    args = SimpleNamespace(min_ratio=0.7, max_ratio=1.5, min_names=0.9, max_overlap=1.0)
    report = {}
    for name, files in sets_from_args(a.set).items():
        inp = load(files["input"])
        res = {}
        for sysname in SYSTEMS:
            outs = inp if sysname == "input" else load(files[sysname])
            ids = [i for i in inp if i in outs]
            ok, sims, pens, copied, fb = [], [], [], [], 0
            for i in ids:
                src, out = inp[i]["text"], outs[i]["text"]
                if outs[i].get("status") == "original":
                    fb += 1
                x = emb.encode([src, out], normalize_embeddings=True)
                sim = float(x[0] @ x[1]); sims.append(sim)
                why = mp.problem(src, out, args) or mp.problem(out, src, args)
                ok.append(why is None and sim >= 0.75)
                ft = rhythm.features(out)
                pens.append(rhythm.penalty(ft, prof) if ft else 9.0)
                copied.append(len((mp.ngrams(out, COPY_N) & grams) - mp.ngrams(src, COPY_N)))
            n = len(ids)
            res[sysname] = {"n": n, "facts_kept": sum(ok) / n, "mean_similarity": st.mean(sims),
                            "rhythm_penalty": st.mean(pens), "copied_any": sum(c > 0 for c in copied) / n,
                            "copied_8grams_mean": st.mean(copied), "fallback_to_original": fb / n if sysname == "best8" else None}
        if "original" in next(iter(inp.values())):          # held-out book: the real author text as a reference point
            pens = [rhythm.penalty(rhythm.features(r["original"]), prof) for r in inp.values() if rhythm.features(r["original"])]
            res["(real author text, reference)"] = {"n": len(pens), "rhythm_penalty": st.mean(pens)}
        report[name] = res
        print(f"\n=== {name}  (n={res['input']['n']})")
        print(f"{'system':32}{'facts kept':>11}{'similarity':>11}{'rhythm pen.':>12}{'copied':>8}{'fallback':>9}")
        for s, m in res.items():
            f = lambda k, p=True: ("" if m.get(k) is None else (f"{100 * m[k]:.0f}%" if p else f"{m[k]:.2f}"))
            print(f"{s:32}{f('facts_kept'):>11}{f('mean_similarity', False):>11}{m['rhythm_penalty']:>12.3f}"
                  f"{f('copied_any'):>8}{f('fallback_to_original'):>9}")
    json.dump(report, open(a.report, "w"), indent=1)
    print("\nwritten", a.report)


def cmd_sheet(a):
    rng = random.Random(a.seed)
    key, cards, csvrows = {}, [], []
    for name, files in sets_from_args(a.set).items():
        inp = load(files["input"])
        outs = {s: load(files[s]) for s in SYSTEMS[1:]}
        ids = [i for i in inp if all(i in o for o in outs.values())]
        for i in rng.sample(ids, min(a.n, len(ids))):
            versions = [("input", inp[i]["text"])] + [(s, outs[s][i]["text"]) for s in SYSTEMS[1:]]
            rng.shuffle(versions)
            key[f"{name}/{i}"] = {chr(65 + k): s for k, (s, _) in enumerate(versions)}
            cards.append((f"{name}/{i}", [(chr(65 + k), t) for k, (_, t) in enumerate(versions)]))
    rng.shuffle(cards)
    os.makedirs(a.out, exist_ok=True)
    body = ["<meta charset=utf-8><style>body{font:15px/1.5 Georgia,serif;max-width:900px;margin:30px auto}"
            ".v{border:1px solid #bbb;padding:10px;margin:8px 0;border-radius:6px}b{font-family:system-ui}"
            "h3{margin-top:40px;border-top:2px solid #333;padding-top:10px}</style>"
            "<h1>Reading sheet</h1><p>For each item, four versions of the same passage. For each: rate 1-5 for "
            "(a) how natural/human it reads, (b) how much it sounds like one distinct author, and note the one "
            "you like best. Versions are shuffled and unlabelled; some may be untouched computer text.</p>"]
    for n, (cid, vs) in enumerate(cards, 1):
        body.append(f"<h3>Item {n}</h3>")
        for lab, t in vs:
            body.append(f"<div class=v><b>{lab}</b><p>{html.escape(t).replace(chr(10) * 2, '</p><p>')}</p></div>")
        for lab, _ in vs:
            csvrows.append({"item": n, "version": lab, "natural_1_5": "", "distinct_author_1_5": "", "favourite_x": ""})
    open(os.path.join(a.out, "sheet.html"), "w", encoding="utf-8").write("".join(body))
    with open(os.path.join(a.out, "ratings_template.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)
    json.dump({n: key[cid] for n, (cid, _) in enumerate(cards, 1) for cid in [cid]}, open(os.path.join(a.out, "KEY_do_not_share.json"), "w"), indent=1)
    print(len(cards), "items ->", a.out, "(keep KEY_do_not_share.json away from the readers)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("prep-heldout"); c.add_argument("--data", default="data_run2"); c.add_argument("--out", default="heldout.jsonl"); c.set_defaults(fn=cmd_prep)
    for nm, fn in (("score", cmd_score), ("sheet", cmd_sheet)):
        c = s.add_parser(nm); c.add_argument("--set", action="append", required=True)
        c.add_argument("--chunks", default="chunks.jsonl"); c.add_argument("--profile", default="profile.json")
        c.add_argument("--exclude-books", nargs="*", default=["davinci", "judas"])
        c.add_argument("--sim-model", default="sentence-transformers/all-mpnet-base-v2")
        c.add_argument("--report", default="eval_report.json"); c.add_argument("--n", type=int, default=30)
        c.add_argument("--out", default="sheet"); c.add_argument("--seed", type=int, default=0); c.set_defaults(fn=fn)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
