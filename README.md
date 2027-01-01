# Palimpsest

Fine-tune a small model that rewrites bland LLM text in one author's style (target: Bart Ehrman) while keeping the facts.
Private, non-commercial research project. Output is never to be presented as written by the author.

## Layout
- `make_pairs.py` – chunk books, generate bland versions, filter into train/val/test pairs
- `rhythm.py` – author rhythm profile, check, and candidate picking
- `generate.slurm` – Slurm array job for the bland-text writers
- Private data (books, raw, data, weights) lives in `~/style-rewriter/`, **outside** this OneDrive-synced repo, and is git-ignored.

## Pipeline status / change log
- [x] Step 1: project set up, user's three files added, `.gitignore` covers books/raw/data/jsonl/weights
- [x] Step 2/3 (book check + clean text): `extract_books.py`
  - 22 PDFs in the source folder; all have a text layer, so **no OCR was needed**.
  - **Used (5 popular single-author books, all excerpts, ~165k words total):** `jesus` (Jesus: Apocalyptic Prophet), `lostchr` (Lost Christianities), `ppm` (Peter, Paul and Mary Magdalene), `judas` (Lost Gospel of Judas Iscariot), `davinci` (Truth and Fiction in the Da Vinci Code).
  - **Left out:** Lost Scriptures / Apocryphal Gospels / Other Gospels (translated ancient texts), Forgery and Counterforgery + Orthodox Corruption (academic voice), the two Brill volumes (multi-author/academic, duplicated files), *Can We Trust the Bible on the Historical Jesus?* (two-author dialogue with Craig Evans; needs speaker separation, possible later add of Ehrman's own sections).
  - Cleaning: drops running heads, page numbers, e-book stamps, headings, indented block quotes, small-type notes, endnote markers; rejoins hyphenated words and paragraphs across pages; restores small-caps chapter openers and drop caps.
  - Caveat: the PDFs carry a "Created from bowdoin-ebooks / ProQuest Ebook Central" stamp, i.e. they are library e-book downloads rather than purchased copies. Check ProQuest/Bowdoin terms (text-mining, copying to the cluster) before Step 4.
- [x] Chunking + rhythm profile (local): 597 chunks (~220 words). Split: **val = `davinci` (70 chunks), test = `judas` (103)**, train = `jesus`, `lostchr`, `ppm` (424 chunks). Profile built from those 424 passages only.
  - Only ~424 training chunks → expect ~1.5k bland/original pairs. Small; results should be read with that in mind.

## Data policy
- Private, non-commercial, personal experiment. Book text, pairs, and weights never go to GitHub (git-ignored) or OneDrive (kept in `~/style-rewriter/`).
- **All experiment files on the HPC (books, chunks, raw output, data, checkpoints, model caches we created) must be deleted right after the experiment finishes.** Ask before deleting.
- [x] Step 4 prep (cluster discovery, read-only; details from the sibling `video-persona-gen` project's docs):
  - Submit host `moosehead.bowdoin.edu` (login node, cannot run programs). Partition `gpu` (also `mixed`), GPU request `--gres=gpu:pro6000:1`; Pro 6000s on `moose68` (3 GPUs) and `moose69` (4 GPUs). GPUs are Exclusive_Process.
  - Home dir is over quota → everything under **`/mnt/hpc/tmp/kelsedfy/palimpsest/`** (single cleanup root). No vllm or LLM weights were preinstalled; nodes can reach PyPI/HuggingFace (weights and packages only; book text never leaves).
  - Writers (three families, ungated, ≤30B): `Qwen/Qwen3-14B`, `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `microsoft/phi-4`. Existence checked on the HF API; vllm support still to be confirmed by the test run.
  - Added `setup_env.slurm` (venv + vllm), filled `generate.slurm`, added `--limit` to `make_pairs.py generate` for the 20-chunk test.
- [x] Step 4a: cluster set-up and 20-chunk prompt tests (jobs 110940s–110990)
  - Env: `/mnt/hpc/tmp/kelsedfy/palimpsest/venv` (vllm 0.36.0, torch 2.14+cu130, transformers 5.27.1, peft 0.22.0). Weights downloaded to `.../hf` (Qwen3-14B 28 GB, Mistral-Small-3.2 45 GB, phi-4 28 GB). Directory is chmod 700 (uploads were world-readable by default).
  - **Cluster limits found:** per-user max **2 Pro 6000 GPUs at once** (not 5); `gpu` partition also caps total CPUs at 4 and RAM at 40G, so jobs use the `mixed` partition (same moose68/69 nodes, no preemption). Array throttled `%2`.
  - Home dir is over quota → `generate.slurm` sets `HOME`, XDG, vllm, torch, triton caches to scratch (vllm and flashinfer crashed writing to `~`).
  - **Extractor bug found and fixed by the test:** endnote-marker stripping removed `000` from `100,000` (8 lines in 4 books). Re-extracted, re-chunked, re-profiled.
  - **Prompt iterations** (20 chunks × 4 variants = 80 bland versions, filter run with the embedding check off):

    | prompt version | kept | main failures |
    |---|---|---|
    | v1 original | 35/80 (44%) | 19 sources 30–50% too short; Qwen "rewrite" copies the original (8/19); Qwen notes say "the speaker"; markdown `*` |
    | v2 "at least N words" | 39/80 (49%) | some runaway outputs 2–3× too long, with added facts (e.g. an invented Gospel of Philip discussion) |
    | v3 "between 0.9N and 1.1N words, add nothing" | 43/80 (54%) | 11/12 length failures are Mistral writing ~60–70% of the length; names/number checks 15 |

    Still above the ~30% rejection rule of thumb. "The speaker" wording is gone (7 → 0) and bullets/headings are zero, but stray markdown asterisks only dropped from 9 to 6 of 80 (to be stripped in post-processing). Some "lost names" rejections look like plural/singular false positives of the filter (e.g. Christian vs Christians).
- [x] Step 4b: full generation + filter + rhythm check (jobs 110993 generate, 111004 filter). **STOPPED for review: both rule-of-thumb gates failed.**
  - Generated 2,388 bland versions (597 chunks × 4 variants, 3 writers, ~12 min wall). Filter evaluated 2,308 (80 dropped as chunks repeating val/test text).
  - **Kept 1,185 / rejected 1,123 = 49% rejected** (gate: ~30%). By variant, rejected: flat 57%, notes_a 50%, notes_b 51%, rewrite 37%.
  - Reasons: length 356, lost names 305, lost a number 239, too close to original 134, added a number 45, chat preamble 24, meaning drift 20 (embedding check, threshold 0.75). Not yet verified how many name/number rejections are heuristic false positives.
  - Pairs: train 982 (incl. 146 identity), val 151, test 198.
  - **Rhythm check (held-out `judas`, real vs bland input): score prefers the real passage 64% of the time** (gate: ~70%). Biggest gaps: long sentences (0.18 vs 0.06), sentences starting But/And/So (0.10 vs 0.01), length spread, dashes, contractions.
  - Spot check of review sample (50 pairs): notes_b bland text sometimes injects first-person "I"/personal framing the original lacks (3/13 notes_b, 3/50 overall) — probably the "Voice: first person singular (I)" example in my notes prompt being copied.
- [x] Step 4c: run 2 with prompts v4 (jobs 111020 generate → `raw_run2`, 111031 filter → `data_run2`). Run 1 kept as `raw_run1`/`data_run1`. (Resubmissions 111013/111016 wrote nothing: compute nodes saw a stale cached `raw/` directory name after I renamed it; use a fresh directory name per run.)
  - Changes vs run 1: removed the "Voice: first person (I)" example from the notes prompt, told writers to use only the grammatical person the text uses, Mistral length target 1.15–1.5×, stronger rephrase instruction.
  - **Rejected 1,058 / 2,308 = 45.8%** (run 1: 48.7%). Kept 1,250. Pairs: train 1,028 (882 bland + 146 identity), val 153, test 215. Gate was ~30%: **not met.**
  - Rejected by variant: flat 56%, notes_a 48%, notes_b 46%, rewrite 33%. **By writer: Mistral 60% (473/790), Qwen3-14B 38% (305/795), phi-4 35% (280/803).**
  - Reasons: length 339, lost names 309, lost a number 243, too close to original 101, added a number 43, chat preamble 12, meaning drift 10, cut off 1.
  - What the changes did: "I"-injection fixed (0/50 vs 3/50 in review samples). **Mistral length fix did not work:** 225 of its outputs are still <70% of the original length. Qwen's "flat" copies the original (83 "too close"). Sampled name/number rejections look mostly like real losses (Matthew/Luke/Mark, "New Testament", years like 1265, verse numbers), not filter false positives.
  - **Rhythm check: score prefers real text 62%** (run 1: 64%; gate ~70%: **not met**).
- [x] Step 5: `train.py` + `train.slurm` (LoRA r16/α32/dropout .05 on all linear layers, bf16 no quantisation, lr 1e-4 cosine, ≤3 epochs, effective batch 16, loss on target tokens only, val ≈4×/epoch, keep best adapter, early stop after 6 evals without improvement).
  - Data: `data_run2` (1,028 train / 153 val). Masking assertion passed (labelled tokens decode to exactly target + `</rewrite>` + `<|endoftext|>`); token lengths 314–1026 (median 634), nothing cut off at max_len 2048.
  - Bases: `Qwen/Qwen3-8B-Base`, `Qwen/Qwen3-8B` (instruct, trained on the same plain `<bland>…<rewrite>` format, no chat template), and **`Qwen/Qwen2.5-32B`** as the ~30B base (no Qwen3-32B-Base exists; Qwen3-30B-A3B-Base is MoE, so "LoRA on all linear layers" would skip the experts). Caveat: the 32B is an older generation than the 8Bs, so size and generation are confounded.
  - Results (best validation loss per target token; val loss at step 0 in brackets):
    | model | best val loss | best at | note |
    |---|---|---|---|
    | Qwen3-8B-Base | 1.1019 (1.2548) | ≈ epoch 1 | overfits afterwards (1.20 by epoch 2.5); stopped early; 692 s |
    | Qwen3-8B (instruct) | 1.1463 (1.5846) | ≈ epoch 1.5 | 824 s |
    | Qwen2.5-32B | 1.0300 (1.1812) | ≈ epoch 1 | overfits after (1.22 by epoch 2.5); stopped early; 1,878 s |
    Val loss isn't comparable across tokenizers/models as a quality measure beyond "did it learn"; quality is judged in Step 7.
- [x] Step 6 code: `rewrite.py` (8 candidates at T=0.9, top-p 0.95, stop at `</rewrite>`; `make_pairs.problem()` both directions with overlap test off + embedding drift check + 8-gram copy check against the training books unless already in the input; pick with `rhythm.penalty`; if all 8 fail the ORIGINAL is returned and counted). Unit-tested the filter checks locally; not yet run on a model.
  - All three adapters saved on the cluster under `ckpt/<name>/best` (~130-540 MB each, not in git). Best val loss is reached after ≈1-1.5 epochs in every run, then rises: with ~880 bland pairs the models memorise quickly, so more epochs would not help.
- [x] Steps 6–7: rewrite + evaluation (jobs 111412 prep, 111414/111415/111639 rewrites, 111640 scoring; 111413 failed with a transient `Stale file handle` on the shared filesystem and was rerun as 111639). Test sets: **held-out book `judas`, 92 passages** (one random bland variant per chunk) and **50 fresh bland Qwen3-14B passages** on topics the author never covered (vaccines, interest rates, bicycles…). Systems: untouched input; *prompted* (Qwen3-14B told to rewrite in the author's style, no fine-tuning); *single* (first of 8 samples, no checks); *best8* (8 samples → reject bad → pick by rhythm penalty; original returned if all 8 fail). All single-seed.

  | held-out (n=92) | facts kept | similarity | rhythm penalty ↓ | copied ≥8 words | fallback to original |
  |---|---|---|---|---|---|
  | input (bland) | 100% | 1.00 | 0.128 | 0% | |
  | prompted LLM | 70% | 0.90 | 0.235 | 2% | |
  | single, 8B-Base / 8B-Instruct / 32B | 64% / 75% / 64% | 0.90 / 0.91 / 0.90 | 0.115 / 0.081 / 0.078 | 4% / 4% / 8% | |
  | best of 8, 8B-Base / 8B-Instruct / 32B | 100% / 100% / 100% | 0.92 / 0.92 / 0.92 | 0.035 / 0.028 / 0.044 | 0% | 7% / 2% / 5% |
  | (real author text, reference) | | | 0.095 | | |

  | fresh (n=50) | facts kept | similarity | rhythm penalty ↓ | copied ≥8 words | fallback |
  |---|---|---|---|---|---|
  | input (bland) | 100% | 1.00 | 0.196 | 0% | |
  | prompted LLM | 82% | 0.89 | 0.252 | 0% | |
  | single, 8B-Base / 8B-Instruct / 32B | 58% / 76% / 56% | 0.89 / 0.93 / 0.89 | 0.113 / 0.136 / 0.115 | 0% | |
  | best of 8, 8B-Base / 8B-Instruct / 32B | 100% / 100% / 100% | 0.93 / 0.93 / 0.91 | 0.036 / 0.043 / 0.057 | 0% | 2% / 2% / 6% |

  **How to read this honestly**
  - "Facts kept" and "copied" for *best8* are **100% / 0% by construction**: candidates were selected using the same checks. They are not evidence of quality. The informative comparisons are *single* vs *prompted* (both unfiltered) and the fallback rate.
  - Unfiltered, the fine-tuned models do **not** keep facts better than the prompted LLM (single 56–76% vs prompted 70–82%). Fidelity comes from the filter, not the fine-tune.
  - **Rhythm penalty is being optimised, not just measured**: best8 scores 0.03–0.06, *below the real author's text (0.095)*. That means the picker over-fits the metric, not that the output sounds more like the author. The metric itself separates real vs bland text only weakly (62–64% in Step 4). Prompting the LLM "in the style of …" made rhythm *worse* than the bland input (0.235 vs 0.128).
  - Copying from training books: 4–8% of unfiltered *single* held-out rewrites contain an ≥8-word run from the training books not in the input (some memorisation); the best8 filter removes these.
  - Reading samples by eye (8B-Instruct, fresh passages): best8 output is a **light paraphrase** of the input, slightly more casual, not strongly stylised, with occasional small slips (a garbled clause; an invented detail "cobbled roads" that the number/name checker cannot catch). The prompted baseline is more theatrical ("picture this…") but invents colour.
  - 32B (older Qwen2.5 generation) was not better than the 8B models; size and generation are confounded and data is small (≈880 pairs).
  - **No claim about "sounding like Ehrman" is supported yet.** That needs the human sheet below. Output must never be presented as written by the author.
  - Blind sheet (8B-Instruct, 15 held-out + 15 fresh items, 4 shuffled versions each) is local-only at `~/style-rewriter/sheet/` (`sheet.html`, `ratings_template.csv`, `KEY_do_not_share.json`).

## Blind reading sheet: now interactive
`sheet.html` is clickable. Readers press 1-5 for "natural" and "one author" on each version and a Favourite button per item. Answers autosave in the browser and Submit (enabled once everything is answered) downloads `ratings.csv`. `python evaluate.py tally --key KEY_do_not_share.json ratings*.csv` unblinds the files and prints mean scores per system. The tally was tested only on random fake ratings, so it has produced no real result yet.

## Cleanup (Dec 31 2026 - Jan 1 2027)
Chosen model: **Qwen3-8B (instruct) + LoRA adapter**. The other two adapters (Qwen3-8B-Base, Qwen2.5-32B) were deleted, not kept.

- **Kept on the cluster** (`/mnt/hpc/tmp/kelsedfy/palimpsest/`, about 26 GB): `ckpt/qwen3-8b-instruct/best`, the Qwen3-8B weights, the `all-mpnet-base-v2` embedding model, `venv`, `profile.json` (numeric rhythm ranges, no text), `copy_grams.txt`, and `rewrite.py`, `rhythm.py`, `make_pairs.py`. **Correction:** the cluster's `rewrite.py` was still the old version (it needs the deleted book chunks); only `copy_grams.txt` had been uploaded. The paste-and-rewrite app below uploads the current scripts before every job.
- **Deleted from the cluster:** the books' text, chunks, all raw bland versions and train/val/test pairs, the eval outputs, the three writer models, the other two base models and adapters, and all caches and logs.
- **Kept on this Mac** (outside OneDrive and git): the adapter at `~/style-rewriter/ckpt/qwen3-8b-instruct/best/`. Its sha256 matches the cluster copy (`bd21618d...`).
- **Copy check:** `rewrite.py` now reads a hashed list of the training books' 8-word sequences (`copy_grams.txt`) instead of the book text. The hashes cannot be read back as words. The new code path was tested locally on the real chunks, but has not been run on the cluster after the cleanup.
- **Not verified after cleanup:** I have not run a cluster generation job since deleting, so "the rewriter still runs there" is untested.
- **Local Ehrman files** in `~/style-rewriter/` (books, chunks, pairs, raw outputs, eval, sheet) were left untouched, because that's your decision.

## Paste-and-rewrite page (`app/`)
`python3 app/server.py` opens a local page (127.0.0.1 only). Paste LLM text, press **Rewrite**, press **Copy**.

- Long text is split into passages of about 220 words (what the model was trained on), at most 20 passages / 6,000 words per paste. Markdown marks (`#`, `**`, bullets) are stripped first.
- Each paste becomes one Slurm job on the cluster (`app/rewrite_job.slurm`, 1 GPU, 30 min limit) that runs `rewrite.py` with the Qwen3-8B (instruct) adapter: 8 candidates per passage, fact/copy/meaning checks, closest-to-author-rhythm pick. Passages where all 8 fail are returned unchanged and highlighted.
- Needs the VPN. The page uses the password helper from the sibling `video-persona-gen` repo; nothing is stored here. The job folder on the cluster (with your text) is deleted as soon as the result is fetched.
- `PALIMPSEST_MOCK=1 python3 app/server.py` runs the page against a fake cluster.
- **Tested so far:** passage splitting (word counts preserved, markdown stripped, abbreviations and quotes handled) and the whole page flow against the fake cluster. **Not yet tested against the real cluster.**
