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
