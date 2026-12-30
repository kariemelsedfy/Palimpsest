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


SHEET_HTML = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Reading sheet</title><style>
body{font:16px/1.55 Georgia,serif;max-width:860px;margin:0 auto;padding:20px 16px 90px;color:#222}
h1{font-size:24px}h2{margin:44px 0 6px;border-top:2px solid #333;padding-top:12px;font-size:19px}
.v{border:1px solid #bbb;border-radius:8px;padding:12px 14px;margin:12px 0}.v.fav{border-color:#2a6;box-shadow:0 0 0 2px #2a6 inset}
.v>b{font:600 14px system-ui}.v p{margin:.5em 0}
.r{font:14px system-ui;display:flex;gap:10px;align-items:center;margin:6px 0;flex-wrap:wrap}.r span.l{min-width:230px}
.r button{width:34px;height:34px;border:1px solid #999;background:#fff;border-radius:6px;font:15px system-ui;cursor:pointer}
.r button.on{background:#235;color:#fff;border-color:#235}
.favbtn{font:14px system-ui;padding:6px 12px;border:1px solid #2a6;background:#fff;color:#164;border-radius:6px;cursor:pointer;margin-top:6px}
.favbtn.on{background:#2a6;color:#fff}
#bar{position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:1px solid #aaa;padding:10px 16px;font:15px system-ui;display:flex;gap:14px;align-items:center;justify-content:center}
#bar button{padding:8px 18px;font:600 15px system-ui;border-radius:6px;border:0;background:#235;color:#fff;cursor:pointer}
#bar button:disabled{background:#999;cursor:not-allowed}
.note{background:#f4f4f0;padding:10px 14px;border-radius:8px;font:14px/1.5 system-ui}
</style>
<h1>Reading sheet</h1>
<div class=note>Each item has four versions of one passage, in shuffled order. Some may be untouched computer text. For every version click a number from 1 (low) to 5 (high) for:
<b>Natural</b> (reads like a person wrote it) and <b>One author</b> (sounds like a distinct writer, not generic). Then press <b>Favourite</b> on the one you like best in that item.
Your answers save in this browser as you go. At the end press <b>Submit</b>: it downloads a file, <code>ratings.csv</code>, which you send back.<br>
Your initials (optional): <input id=who size=6></div>
<div id=items></div>
<div id=bar><span id=prog></span><button id=sub disabled>Submit</button></div>
<script>
const ITEMS=__ITEMS__, KEY="sheet_ratings_v1";
let S=JSON.parse(localStorage.getItem(KEY)||"{}");   // S["3|B|nat"]=4 ; S["3|fav"]="B"
const save=()=>{localStorage.setItem(KEY,JSON.stringify(S));prog()};
function scale(it,v,f,label){const d=document.createElement("div");d.className="r";d.innerHTML='<span class=l>'+label+'</span>';
 for(let k=1;k<=5;k++){const b=document.createElement("button");b.textContent=k;b.className=S[it+"|"+v+"|"+f]==k?"on":"";
  b.onclick=()=>{S[it+"|"+v+"|"+f]=k;[...d.querySelectorAll("button")].forEach(x=>x.className=x.textContent==k?"on":"");save()};d.appendChild(b)}return d}
const root=document.getElementById("items");
for(const it of ITEMS){const h=document.createElement("h2");h.textContent="Item "+it.n;root.appendChild(h);const cards=[];
 for(const ver of it.versions){const c=document.createElement("div");c.className="v";c.innerHTML="<b>Version "+ver.v+"</b>"+ver.paras.map(p=>"<p></p>").join("");
  c.querySelectorAll("p").forEach((e,i)=>e.textContent=ver.paras[i]);
  c.appendChild(scale(it.n,ver.v,"nat","Natural (1 = clearly machine, 5 = clearly human)"));
  c.appendChild(scale(it.n,ver.v,"dist","One author (1 = generic, 5 = distinct writer)"));
  const fb=document.createElement("button");fb.className="favbtn";fb.textContent="Favourite of this item";
  fb.onclick=()=>{S[it.n+"|fav"]=ver.v;cards.forEach(x=>x.c.className=x.v==ver.v?"v fav":"v");cards.forEach(x=>x.b.className=x.v==ver.v?"favbtn on":"favbtn");save()};
  c.appendChild(fb);root.appendChild(c);cards.push({v:ver.v,c,b:fb});
  if(S[it.n+"|fav"]==ver.v){c.className="v fav";fb.className="favbtn on"}}}
function missing(){let m=0;for(const it of ITEMS){if(!S[it.n+"|fav"])m++;for(const v of it.versions)for(const f of["nat","dist"])if(!S[it.n+"|"+v.v+"|"+f])m++}return m}
function prog(){const m=missing();document.getElementById("prog").textContent=m?m+" answers left":"All answered";document.getElementById("sub").disabled=!!m}
document.getElementById("sub").onclick=()=>{const who=document.getElementById("who").value.trim();
 let out="reader,item,version,natural_1_5,distinct_author_1_5,favourite_x\\n";
 for(const it of ITEMS)for(const v of it.versions)out+=[who,it.n,v.v,S[it.n+"|"+v.v+"|nat"],S[it.n+"|"+v.v+"|dist"],S[it.n+"|fav"]==v.v?"x":""].join(",")+"\\n";
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([out],{type:"text/csv"}));a.download="ratings"+(who?"_"+who:"")+".csv";a.click();
 document.getElementById("prog").textContent="Downloaded "+a.download+". Thank you."};
prog();
</script>"""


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
    for n, (cid, vs) in enumerate(cards, 1):
        for lab, _ in vs:
            csvrows.append({"item": n, "version": lab, "natural_1_5": "", "distinct_author_1_5": "", "favourite_x": ""})
    items = [{"n": n, "versions": [{"v": lab, "paras": [p for p in t.split("\n\n") if p.strip()]} for lab, t in vs]}
             for n, (cid, vs) in enumerate(cards, 1)]
    page = SHEET_HTML.replace("__ITEMS__", json.dumps(items).replace("</", "<\\/"))
    open(os.path.join(a.out, "sheet.html"), "w", encoding="utf-8").write(page)
    with open(os.path.join(a.out, "ratings_template.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)
    json.dump({n: key[cid] for n, (cid, _) in enumerate(cards, 1) for cid in [cid]}, open(os.path.join(a.out, "KEY_do_not_share.json"), "w"), indent=1)
    print(len(cards), "items ->", a.out, "(keep KEY_do_not_share.json away from the readers)")


def cmd_tally(a):
    """Unblind ratings.csv files from readers using the key; prints mean scores per system."""
    key = json.load(open(a.key))
    tot = {}
    for path in a.ratings:
        for r in csv.DictReader(open(path)):
            sysname = key[str(r["item"])][r["version"]]
            t = tot.setdefault(sysname, {"nat": [], "dist": [], "fav": 0, "n": 0})
            t["n"] += 1
            t["nat"].append(int(r["natural_1_5"])); t["dist"].append(int(r["distinct_author_1_5"]))
            t["fav"] += r["favourite_x"].strip().lower() == "x"
    print(f"{'system':10} {'natural':>8} {'one author':>11} {'favourite':>10}  (n rated versions)")
    for k, t in sorted(tot.items()):
        print(f"{k:10} {st.mean(t['nat']):8.2f} {st.mean(t['dist']):11.2f} {t['fav']:10d}  ({t['n']})")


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
    c = s.add_parser("tally"); c.add_argument("--key", required=True); c.add_argument("ratings", nargs="+"); c.set_defaults(fn=cmd_tally)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
