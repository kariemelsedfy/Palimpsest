#!/usr/bin/env python3
"""Build (bland source -> original target) pairs for a style rewriter.

  chunk     books/*.txt            -> chunks.jsonl   (paragraphs separated by blank lines)
  generate  chunks.jsonl           -> raw_<i>.jsonl  (run once per writer model, one GPU each)
  filter    chunks + raw_*.jsonl   -> train/val/test.jsonl, rejected.jsonl, review.txt

Every chunk gets four bland versions, spread over the writer models:
  notes_a, notes_b  text -> notes -> fresh prose, by two different models
  rewrite           ordinary "improve this" rewrite
  flat              plain paraphrase with even sentence lengths
The filter step also adds unchanged copies for some chunks (identity).
"""
import argparse, glob, hashlib, json, os, random, re, sys
from collections import Counter

VARIANTS = ["notes_a", "notes_b", "rewrite", "flat"]

KEEP = ("Keep every fact, name, date, number, citation and quotation. Write numbers the way the "
        "text writes them. Do not add facts, examples or opinions that are not in the text. "
        "Keep the same grammatical person (I, we, you). ")
ONLY = ("Reply with the result only, as plain text: no introduction, no headings, no comments, "
        "no markdown or asterisks.")
# Some writers (Mistral) come in at ~65% of the length they are asked for, so they get a higher target.
LEN_RANGE = {"mistral": (1.15, 1.5)}
LENGTH = ("The result must be between {lo} and {hi} words long. Do not shorten or summarise it, and do not "
          "add anything that is not in the text. ")
NUMS = "Keep numbers written as words (such as twelve or sixty-three) as words, and digits as digits. "

NOTES = ("Turn the text below into detailed notes.\n"
         "- One bullet per claim, in logical order.\n"
         "- Include every name, date, number, citation, example, question asked and step of the argument.\n"
         "- Start with one bullet 'Voice: ...' naming the grammatical person the text ACTUALLY uses: first person (I/we) only if "
         "the text itself says I or we; second person (you) only if it addresses the reader; otherwise 'third person, no I/we/you'. "
         "Do not add a personal voice the text does not have.\n"
         "- Use neutral wording. Do not copy phrases from the text, except direct quotations.\n"
         "Reply with the bullets only.\n\nTEXT:\n{text}")
EXPAND = ("Write a clear passage of between {lo} and {hi} words, in ordinary paragraphs, from the notes below. "
          "Do not add anything that is not in the notes. "
          "Use everything in the notes. Write in the voice named in the first bullet and no other: if it says third person, do not use I, we or you; "
          "never call the author 'the speaker'. Do not add personal remarks, greetings or framing. " + NUMS + KEEP + ONLY + "\n\nNOTES:\n{text}")
REWRITE = [
    "Improve the writing of the text below so it is clear and professional. ",
    "Rewrite the text below in polished, neutral prose. ",
    "Edit the text below for clarity and flow, rephrasing it throughout. ",
]
# Without this, some models hand back the original almost word for word.
REPHRASE = ("Change the wording and sentence structure of every sentence: use different vocabulary, start "
            "sentences differently from the text, and do not reuse any run of four or more words from the text, "
            "except names, titles and quotations. ")
FLAT = ("Paraphrase the text below in plain, neutral prose. Make the sentences similar in length, "
        "about 15 to 22 words each. Merge very short sentences and split long ones. Turn rhetorical "
        "questions, asides and jokes into plain statements. ")


def h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def words(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.lower())


def ngrams(text, n):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


# ---------------------------------------------------------------- chunk
def cmd_chunk(a):
    rows = []
    for path in sorted(glob.glob(os.path.join(a.books, "*.txt"))):
        book = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", f.read())]
        chunks, cur, n = [], [], 0
        for p in filter(None, paras):
            k = len(p.split())
            if cur and n + k > a.max_words:
                chunks.append((cur, n))
                cur, n = [], 0
            cur.append(p)
            n += k
            if n >= a.target_words:
                chunks.append((cur, n))
                cur, n = [], 0
        if cur:
            chunks.append((cur, n))
        kept = [c for c, k in chunks if a.min_words <= k <= a.max_words]
        print(f"{book}: {len(kept)} chunks kept, {len(chunks) - len(kept)} dropped for length")
        rows += [{"id": f"{book}-{i:05d}", "book": book, "text": "\n\n".join(c)}
                 for i, c in enumerate(kept)]
    if not rows:
        sys.exit("No chunks made. Check the folder, and that paragraphs are separated by blank lines.")
    write_jsonl(a.out, rows)
    print(f"{len(rows)} chunks -> {a.out}")


# ---------------------------------------------------------------- generate
def writer_for(cid, variant, n):
    """Which writer model makes this version. notes_a and notes_b always differ if n > 1."""
    return (h(cid, "writer") + VARIANTS.index(variant)) % n


class VLLM:
    def __init__(self, model, max_len):
        from vllm import LLM
        self.llm = LLM(model=model, max_model_len=max_len, gpu_memory_utilization=0.9)

    def __call__(self, prompts, temperature):
        from vllm import SamplingParams
        out = self.llm.chat([[{"role": "user", "content": p}] for p in prompts],
                            SamplingParams(temperature=temperature, top_p=0.95, max_tokens=2048),
                            chat_template_kwargs={"enable_thinking": False})
        return [(o.outputs[0].text, o.outputs[0].finish_reason == "stop") for o in out]


class Mock:
    """Echoes the text back. For testing the pipeline without a GPU."""
    def __call__(self, prompts, temperature):
        return [(re.split(r"\n\n(?:TEXT|NOTES):\n", p, maxsplit=1)[1], True) for p in prompts]


def length_range(model):
    for k, v in LEN_RANGE.items():
        if k in model.lower():
            return v
    return (0.9, 1.1)


def tidy(text):
    return re.sub(r"(?s)^.*?</think>", "", text).strip()


def cmd_generate(a):
    chunks = read_jsonl(a.chunks)
    if a.limit:
        chunks = chunks[::max(1, len(chunks) // a.limit)][:a.limit]   # spread over all books
    out = os.path.join(a.out_dir, f"raw_{a.writer}.jsonl")
    os.makedirs(a.out_dir, exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {(r["id"], r["variant"]) for r in read_jsonl(out)}
    jobs = [(c, v) for c in chunks for v in VARIANTS
            if writer_for(c["id"], v, a.num_writers) == a.writer and (c["id"], v) not in done]
    print(f"writer {a.writer} ({a.model}): {len(jobs)} to do, {len(done)} already done")
    if not jobs:
        return
    run = Mock() if a.model == "mock" else VLLM(a.model, a.max_len)
    with open(out, "a", encoding="utf-8") as f:
        for s in range(0, len(jobs), a.batch):
            batch = jobs[s:s + a.batch]
            prompts = []
            for c, v in batch:
                if v.startswith("notes"):
                    prompts.append(NOTES.format(text=c["text"]))
                else:
                    head = FLAT if v == "flat" else REWRITE[h(c["id"], "prompt") % len(REWRITE)]
                    n = len(c["text"].split())
                    rng = length_range(a.model)
                    extra = REPHRASE if v == "rewrite" else ""
                    prompts.append(head + extra + LENGTH.format(lo=int(n * rng[0]), hi=int(n * rng[1])) + NUMS + KEEP + ONLY
                                   + "\n\nTEXT:\n" + c["text"])
            res = [(tidy(t), ok) for t, ok in run(prompts, 0.7)]
            notes = [None] * len(batch)
            idx = [i for i, (_, v) in enumerate(batch) if v.startswith("notes")]
            if idx:
                second = run([EXPAND.format(lo=int(len(batch[i][0]["text"].split()) * length_range(a.model)[0]),
                                          hi=int(len(batch[i][0]["text"].split()) * length_range(a.model)[1]), text=res[i][0])
                              for i in idx], 0.8)
                for i, (t, ok) in zip(idx, second):
                    notes[i] = res[i][0]
                    res[i] = (tidy(t), ok and res[i][1])
            for (c, v), (t, ok), nt in zip(batch, res, notes):
                f.write(json.dumps({"id": c["id"], "variant": v, "model": a.model, "complete": ok,
                                    "source": t, "notes": nt}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(s + a.batch, len(jobs))}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- filter
def numbers(text):
    return {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*", text)}


def names(text):
    """Capitalised words that are not at the start of a sentence."""
    found = set()
    for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", text):
        before = text[:m.start()].rstrip(" \"'“‘([—-\t")
        if before and before[-1] not in ".!?:\n”’\"'":
            found.add(m.group())
    return found


META = re.compile(r"^\s*(here(?:'s| is| are)|sure\b|certainly\b|below is|i can(?:'|’)?t|i cannot|"
                  r"(?:\*\*)?(?:rewritten|revised|improved))", re.I)


def problem(src, tgt, a):
    if not src:
        return "empty"
    first = src.split("\n", 1)[0]
    if META.match(first) and not META.match(tgt):
        return "chat preamble or refusal"
    if re.search(r"(?m)^\s*(?:[-*•]|#{1,4})\s", src):
        return "bullets or headings"
    ratio = len(src.split()) / max(1, len(tgt.split()))
    if not a.min_ratio <= ratio <= a.max_ratio:
        return "length"
    if numbers(tgt) - numbers(src):
        return "lost a number"
    if numbers(src) - numbers(tgt):
        return "added a number"
    want = names(tgt)
    low = src.lower()
    if want and sum(n.lower() in low for n in want) / len(want) < a.min_names:
        return "lost names"
    g = ngrams(tgt, 5)
    if g and len(g & ngrams(src, 5)) / len(g) > a.max_overlap:
        return "too close to original"
    return None


def cmd_filter(a):
    chunks = {c["id"]: c for c in read_jsonl(a.chunks)}
    books = {c["book"] for c in chunks.values()}
    for b in a.val_books + a.test_books:
        if b not in books:
            sys.exit(f"Unknown book {b!r}. Books: {sorted(books)}")
    if set(a.val_books) & set(a.test_books):
        sys.exit("A book can't be in both val and test.")
    if not books - set(a.val_books) - set(a.test_books):
        sys.exit("No books left for training.")
    split = {i: "test" if c["book"] in a.test_books else "val" if c["book"] in a.val_books else "train"
             for i, c in chunks.items()}

    # Authors reuse passages between books: remove those from the earlier split.
    dropped = Counter()
    for later, earlier in (("test", ("train", "val")), ("val", ("train",))):
        held = set()
        for i, c in chunks.items():
            if split[i] == later:
                held |= ngrams(c["text"], 12)
        for i, c in chunks.items():
            if split[i] in earlier and held & ngrams(c["text"], 12):
                split[i] = "leak"
                dropped[later] += 1

    raw = [r for p in sorted(glob.glob(os.path.join(a.raw_dir, "raw_*.jsonl"))) for r in read_jsonl(p)]
    if not raw:
        sys.exit(f"No raw_*.jsonl files in {a.raw_dir}")
    good, bad, stats = [], [], Counter()
    for r in raw:
        if r["id"] not in chunks or split[r["id"]] == "leak":
            continue
        tgt = chunks[r["id"]]["text"]
        why = problem(r["source"], tgt, a) if r["complete"] else "cut off"
        stats[(r["variant"], why or "kept")] += 1
        row = {"id": r["id"], "variant": r["variant"], "model": r["model"],
               "source": r["source"], "target": tgt}
        if why:
            bad.append({"why": why, **row})
        else:
            good.append(row)

    if a.min_sim > 0 and good:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(a.sim_model)
        x = m.encode([r["source"] for r in good], normalize_embeddings=True)
        y = m.encode([r["target"] for r in good], normalize_embeddings=True)
        kept = []
        for r, s in zip(good, (x * y).sum(1)):
            if s >= a.min_sim:
                kept.append(r)
            else:
                bad.append({"why": "meaning drift", "similarity": round(float(s), 3), **r})
                stats[(r["variant"], "kept")] -= 1
                stats[(r["variant"], "meaning drift")] += 1
        good = kept

    for i, c in chunks.items():
        if split[i] == "train" and h(i, "identity") % 1000 < a.identity * 1000:
            good.append({"id": i, "variant": "identity", "model": "none",
                         "source": c["text"], "target": c["text"]})
            stats[("identity", "kept")] += 1

    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(0)
    for name in ("train", "val", "test"):
        rows = [{"input": f"<bland>\n{r['source']}\n</bland>\n<rewrite>\n",
                 "target": f"{r['target']}\n</rewrite>",
                 "id": r["id"], "variant": r["variant"], "model": r["model"]}
                for r in good if split[r["id"]] == name]
        rng.shuffle(rows)
        write_jsonl(os.path.join(a.out_dir, f"{name}.jsonl"), rows)
        print(f"{name}: {len(rows)} pairs")
    write_jsonl(os.path.join(a.out_dir, "rejected.jsonl"), bad)

    sample = [r for r in good if r["variant"] != "identity"]
    sample = rng.sample(sample, min(50, len(sample)))
    with open(os.path.join(a.out_dir, "review.txt"), "w", encoding="utf-8") as f:
        for r in sample:
            f.write(f"===== {r['id']} | {r['variant']} | {r['model']}\n--- BLAND\n{r['source']}\n"
                    f"--- ORIGINAL\n{r['target']}\n\n")
    print(f"\nChunks removed because they repeat test text: {dropped['test']}, val text: {dropped['val']}")
    for (v, why), n in sorted(stats.items()):
        if n:
            print(f"  {v:9} {why:26} {n}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)

    c = s.add_parser("chunk")
    c.add_argument("--books", default="books")
    c.add_argument("--out", default="chunks.jsonl")
    c.add_argument("--min-words", type=int, default=100)
    c.add_argument("--target-words", type=int, default=220)
    c.add_argument("--max-words", type=int, default=400)
    c.set_defaults(fn=cmd_chunk)

    g = s.add_parser("generate")
    g.add_argument("--chunks", default="chunks.jsonl")
    g.add_argument("--out-dir", default="raw")
    g.add_argument("--model", required=True, help='model path or name, or "mock" for a dry run')
    g.add_argument("--writer", type=int, required=True, help="index of this writer model, from 0")
    g.add_argument("--num-writers", type=int, required=True, help="use the same number in every run")
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--max-len", type=int, default=8192)
    g.add_argument("--limit", type=int, default=0, help="only use about this many chunks (for a test run)")
    g.set_defaults(fn=cmd_generate)

    f = s.add_parser("filter")
    f.add_argument("--chunks", default="chunks.jsonl")
    f.add_argument("--raw-dir", default="raw")
    f.add_argument("--out-dir", default="data")
    f.add_argument("--val-books", nargs="+", required=True)
    f.add_argument("--test-books", nargs="+", required=True)
    f.add_argument("--min-ratio", type=float, default=0.7)
    f.add_argument("--max-ratio", type=float, default=1.5)
    f.add_argument("--min-names", type=float, default=0.9)
    f.add_argument("--max-overlap", type=float, default=0.5)
    f.add_argument("--identity", type=float, default=0.4, help="share of training chunks also kept unchanged")
    f.add_argument("--min-sim", type=float, default=0.75, help="0 turns the meaning check off")
    f.add_argument("--sim-model", default="sentence-transformers/all-mpnet-base-v2")
    f.set_defaults(fn=cmd_filter)

    a = p.parse_args()
    if a.cmd == "generate" and not 0 <= a.writer < a.num_writers:
        p.error("--writer must be between 0 and num-writers - 1")
    a.fn(a)


if __name__ == "__main__":
    main()
