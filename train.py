#!/usr/bin/env python3
"""LoRA fine-tune a causal LM to rewrite bland text in the author's style.

Example text:  <bland>\\n...\\n</bland>\\n<rewrite>\\n  +  target  +  </rewrite>  +  <|endoftext|>
Loss is computed on the target tokens only (input tokens are masked with -100).

  python train.py --model Qwen/Qwen3-8B-Base --data data_run2 --out ckpt/qwen3-8b-base            # train
  python train.py --model Qwen/Qwen3-8B-Base --data data_run2 --dry-run                           # tokenise + checks only

LoRA: bf16 (no quantisation), r=16, alpha=32, dropout=0.05, all linear layers.
AdamW lr 1e-4, cosine schedule with 3% warm-up, up to 3 epochs, effective batch 16.
Validation several times per epoch; only the best adapter (lowest val loss) is kept.
"""
import argparse, json, math, os, random, sys, time

import torch

EOT = "<|endoftext|>"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode(tok, row, max_len):
    """-> input_ids, labels. Target tokens (plus end-of-text) are labelled, the prompt is -100."""
    prompt = tok(row["input"], add_special_tokens=False)["input_ids"]
    target = tok(row["target"] + EOT, add_special_tokens=False)["input_ids"]
    ids = prompt + target
    if len(ids) > max_len:
        raise ValueError(f"{row.get('id')}: {len(ids)} tokens > max_len {max_len} (would be cut off)")
    return ids, [-100] * len(prompt) + target


def check_masking(tok, ids, labels, row):
    """Assert the loss covers exactly the target text + end-of-text token and nothing else."""
    labelled = [t for t, l in zip(ids, labels) if l != -100]
    assert labelled == [l for l in labels if l != -100]
    assert all(l == -100 for l in labels[: len(tok(row["input"], add_special_tokens=False)["input_ids"])]), \
        "prompt tokens must be masked"
    text = tok.decode(labelled)
    assert text == row["target"] + EOT, f"labelled text != target + EOT:\n{text!r}\n{row['target']!r}"
    assert tok.convert_ids_to_tokens(labelled[-1]) == EOT, "last labelled token must be end-of-text"
    assert "</rewrite>" in text and text.rstrip().endswith("</rewrite>" + EOT)
    print("masking check passed on", row.get("id"), f"({sum(l != -100 for l in labels)} labelled of {len(ids)} tokens)")


def batches(examples, size, pad_id, shuffle, rng):
    idx = list(range(len(examples)))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), size):
        chunk = [examples[i] for i in idx[s:s + size]]
        n = max(len(c[0]) for c in chunk)
        ids = torch.full((len(chunk), n), pad_id)
        lab = torch.full((len(chunk), n), -100)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, (a, b) in enumerate(chunk):
            ids[j, :len(a)] = torch.tensor(a); lab[j, :len(b)] = torch.tensor(b); att[j, :len(a)] = 1
        yield ids, lab, att


def token_loss(model, ids, lab, att):
    """Sum of per-token loss over labelled tokens, and the number of labelled tokens."""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                             ignore_index=-100, reduction="sum")
    return loss, (tgt != -100).sum()


@torch.no_grad()
def evaluate(model, val, micro, pad_id, dev):
    model.eval()
    tot, n = 0.0, 0
    for ids, lab, att in batches(val, micro, pad_id, False, None):
        l, k = token_loss(model, ids.to(dev), lab.to(dev), att.to(dev))
        tot += l.item(); n += k.item()
    model.train()
    return tot / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="ckpt/run")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=16, help="effective batch size")
    p.add_argument("--micro", type=int, default=4, help="examples per forward pass (batch/micro = accumulation)")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--evals-per-epoch", type=int, default=4)
    p.add_argument("--patience", type=int, default=6, help="stop after this many evals without improvement")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="tokenise, check masking and lengths, then exit")
    a = p.parse_args()
    assert a.batch % a.micro == 0
    random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    assert EOT in tok.get_vocab(), f"{EOT} not in the vocabulary of {a.model}"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids(EOT)

    train_rows, val_rows = read_jsonl(f"{a.data}/train.jsonl"), read_jsonl(f"{a.data}/val.jsonl")
    train = [encode(tok, r, a.max_len) for r in train_rows]
    val = [encode(tok, r, a.max_len) for r in val_rows]
    check_masking(tok, *train[0], train_rows[0])
    check_masking(tok, *val[0], val_rows[0])
    for name, ex in (("train", train), ("val", val)):
        L = sorted(len(i) for i, _ in ex)
        print(f"{name}: {len(ex)} examples, tokens min/median/max = {L[0]}/{L[len(L) // 2]}/{L[-1]} "
              f"(max_len {a.max_len}; none cut off)")
    if a.dry_run:
        return

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()

    accum = a.batch // a.micro
    steps_per_epoch = math.ceil(len(train) / a.batch)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * total)), total)
    eval_every = max(1, steps_per_epoch // a.evals_per_epoch)
    os.makedirs(a.out, exist_ok=True)
    log = []
    best, bad, step, t0 = float("inf"), 0, 0, time.time()
    v = evaluate(model, val, a.micro, pad_id, dev)
    print(f"step 0  val_loss {v:.4f}", flush=True)
    log.append({"step": 0, "epoch": 0, "val_loss": v})

    done = False
    for epoch in range(a.epochs):
        order = list(range(len(train))); rng.shuffle(order)
        for s in range(0, len(order), a.batch):
            group = [train[i] for i in order[s:s + a.batch]]
            ntok = sum(sum(l != -100 for l in lab[1:]) for _, lab in group)   # mean over target tokens of the batch
            run = 0.0
            for ids, lab, att in batches(group, a.micro, pad_id, False, None):
                l, _ = token_loss(model, ids.to(dev), lab.to(dev), att.to(dev))
                (l / ntok).backward(); run += l.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 5 == 0:
                print(f"step {step}/{total} epoch {step / steps_per_epoch:.2f} "
                      f"train_loss {run / ntok:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if step % eval_every == 0 or step == total:
                v = evaluate(model, val, a.micro, pad_id, dev)
                log.append({"step": step, "epoch": step / steps_per_epoch, "train_loss": run / ntok, "val_loss": v})
                mark = ""
                if v < best:
                    best, bad = v, 0
                    model.save_pretrained(os.path.join(a.out, "best"))
                    mark = "  <- best, saved"
                else:
                    bad += 1
                print(f"step {step}  epoch {step / steps_per_epoch:.2f}  val_loss {v:.4f}{mark}", flush=True)
                json.dump({"model": a.model, "best_val_loss": best, "log": log, "args": vars(a)},
                          open(os.path.join(a.out, "log.json"), "w"), indent=1)
                if bad >= a.patience:
                    print("early stop: no improvement for", bad, "evals"); done = True; break
        if done:
            break
    print(f"done. best val_loss {best:.4f}; adapter in {a.out}/best; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
