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
