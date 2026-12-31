#!/usr/bin/env python3
"""Rewrite bland passages in the author's style: sample N candidates, reject bad ones, pick the best.

  python rewrite.py --base Qwen/Qwen3-8B-Base --adapter ckpt/qwen3-8b-base/best \\
      --input passages.jsonl --out rewritten.jsonl

input rows:  {"id": ..., "text": ...}
output rows: {"id", "input", "text", "status", "n_valid", "rhythm_penalty", ...}
  status = "rewritten"  a candidate survived all checks and was picked by rhythm penalty
           "original"   all candidates failed; the ORIGINAL text is returned (and counted)
           "single"     (--single) first sample, no checks, for comparison

Per passage: 8 candidates at temperature 0.9, top-p 0.95, stopping at </rewrite>.
Rejected if the candidate loses/adds numbers or names or drifts in meaning (make_pairs.problem with the
overlap test off, run in both directions, plus the sentence-embedding check), or if it shares >= 8 consecutive
words with the training books that were not already in the input.
"""
import argparse, hashlib, json, os, random, re, sys
from types import SimpleNamespace

import make_pairs as mp
import rhythm

COPY_N = 8


def gram_hash(g):
    """8-byte hash of an n-gram. Stored instead of the words, so the list cannot be read back as text."""
    return int.from_bytes(hashlib.blake2b(" ".join(g).encode(), digest_size=8).digest(), "big")


def hashed_ngrams(text, n=COPY_N):
    return {gram_hash(g) for g in mp.ngrams(text, n)}


def train_ngrams(chunks_path, exclude_books, n=COPY_N):
    grams = set()
    for r in mp.read_jsonl(chunks_path):
        if r["book"] not in exclude_books:
            grams |= hashed_ngrams(r["text"], n)
    return grams


def load_grams(a):
    """Use the hashed list if it exists, otherwise build it from the chunks (and save it if asked)."""
    if os.path.exists(a.grams):
        with open(a.grams) as f:
            return {int(x, 16) for x in f.read().split()}
    grams = train_ngrams(a.chunks, set(a.exclude_books))
    if a.save_grams:
        with open(a.grams, "w") as f:
            f.write("\n".join(f"{h:x}" for h in sorted(grams)))
    return grams


def check(inp, cand, a, train_grams, embed=None):
    """Return None if the candidate is acceptable, else the reason it was rejected."""
    cand = cand.strip()
    if not cand:
        return "empty"
    if "<bland>" in cand or "<rewrite>" in cand:
        return "format"
    # problem(src, tgt): numbers/names are compared both ways, so call it in both directions.
    # max_overlap=1.0 turns the "too close to original" test off (here, staying close is fine).
    why = mp.problem(inp, cand, a) or mp.problem(cand, inp, a)
    if why:
        return why
    new = (hashed_ngrams(cand) & train_grams) - hashed_ngrams(inp)
    if new:
        return "copied from training books"
    if embed is not None:
        x = embed.encode([inp, cand], normalize_embeddings=True)
        if float(x[0] @ x[1]) < a.min_sim:
            return "meaning drift"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", default=None, help="LoRA adapter dir; omit to use the base model as is")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chunks", default="chunks.jsonl")
    p.add_argument("--grams", default="copy_grams.txt", help="hashed 8-gram list; used instead of --chunks when it exists")
    p.add_argument("--save-grams", action="store_true", help="write the hashed list from --chunks to --grams, then continue")
    p.add_argument("--exclude-books", nargs="*", default=["davinci", "judas"],
                   help="books NOT used for training (their text is allowed)")
    p.add_argument("--profile", default="profile.json")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--single", action="store_true", help="one sample, no checks (for comparison)")
    p.add_argument("--out-single", default=None,
                   help="also write the FIRST of the N samples, unchecked, as the 'single rewrite' comparison")
    p.add_argument("--min-sim", type=float, default=0.75)
    p.add_argument("--sim-model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rows = mp.read_jsonl(a.input)
    # thresholds as in make_pairs.py, with the overlap test off
    args = SimpleNamespace(min_ratio=0.7, max_ratio=1.5, min_names=0.9, max_overlap=1.0)
    args.min_sim = a.min_sim
    prof = json.load(open(a.profile))
    grams = load_grams(a)
    print(f"{len(rows)} passages; {len(grams)} training {COPY_N}-grams for the copy check", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=a.base, max_model_len=a.max_len, gpu_memory_utilization=0.9, enable_lora=bool(a.adapter),
              max_lora_rank=16, seed=a.seed)
    lora = LoRARequest("style", 1, a.adapter) if a.adapter else None
    n = 1 if a.single else a.n
    sp = SamplingParams(n=n, temperature=a.temperature, top_p=a.top_p, stop=["</rewrite>"],
                        max_tokens=min(a.max_len - 1200, 1800), seed=a.seed)
    prompts = [f"<bland>\n{r['text']}\n</bland>\n<rewrite>\n" for r in rows]
    outs = llm.generate(prompts, sp, lora_request=lora)

    embed = None
    if not a.single and a.min_sim > 0:
        from sentence_transformers import SentenceTransformer
        embed = SentenceTransformer(a.sim_model)

    rng = random.Random(a.seed)
    stats = {"rewritten": 0, "original": 0, "single": 0}
    reasons = {}
    fs = open(a.out_single, "w", encoding="utf-8") if a.out_single else None
    with open(a.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            cands = [c.text.strip() for c in o.outputs]
            rec = {"id": r["id"], "input": r["text"], "n_candidates": len(cands)}
            if a.single:
                rec.update(text=cands[0], status="single")
            else:
                scored, rejected = [], []
                for c in cands:
                    why = check(r["text"], c, args, grams, embed)
                    if why:
                        rejected.append(why); reasons[why] = reasons.get(why, 0) + 1
                        continue
                    ft = rhythm.features(c)
                    scored.append((rhythm.penalty(ft, prof) if ft else 9.0, rng.random(), c))
                rec["rejected"] = rejected
                rec["n_valid"] = len(scored)
                if scored:
                    best = min(scored)
                    rec.update(text=best[2], status="rewritten", rhythm_penalty=round(best[0], 3))
                else:
                    rec.update(text=r["text"], status="original")      # all candidates failed: return the original
            stats[rec["status"]] += 1
            if fs:
                fs.write(json.dumps({"id": r["id"], "input": r["text"], "text": cands[0], "status": "single"},
                                    ensure_ascii=False) + "\n")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if fs:
        fs.close()
    print("status:", stats)
    if reasons:
        print("candidate rejections:", dict(sorted(reasons.items(), key=lambda kv: -kv[1])))
    if stats["original"]:
        print(f"NOTE: {stats['original']} passage(s) had all {a.n} candidates rejected; the ORIGINAL text was returned for them.")


if __name__ == "__main__":
    main()
