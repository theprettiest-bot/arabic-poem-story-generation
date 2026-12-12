"""LoRA fine-tuning of the base model on the DEV splits (poems + stories).

Training data  : data/processed/*_dev.csv   (never evaluated on)
Evaluation data: data/processed/*_test.csv  (held out, used by evaluate_dataset.py)

Colab usage:
    !python finetune_lora.py --max-steps 5                         # 1-2 min smoke test
    !python finetune_lora.py --out adapters/qwen3b_lora            # real run
    !python finetune_lora.py --out /content/drive/MyDrive/P9_adapter   # save straight to Drive
Then evaluate:
    !python evaluate_dataset.py --models qwen3b --adapter adapters/qwen3b_lora --n 5 --style strict --out results/qwen3b_lora_strict.csv
"""
import argparse
import glob
import json
import os
import random

import pandas as pd

import config
from prompts import SYSTEM_PROMPT

POEM_DEV = f"{config.PROCESSED_DIR}/poetry_generation_dev.csv"
STORY_DEV = {
    "msa": f"{config.PROCESSED_DIR}/stories_*MSA*_dev.csv",
    "egyptian": f"{config.PROCESSED_DIR}/stories_*Egyptian*_dev.csv",
    "moroccan": f"{config.PROCESSED_DIR}/stories_*Moroccan*_dev.csv",
}


def load_examples(stories_per_variety: int, poem_repeat: int, seed: int) -> list[dict]:
    """Returns [{'kind', 'prompt', 'response'}, ...] built from the dev splits only."""
    rng = random.Random(seed)
    ex = []
    if os.path.exists(POEM_DEV):
        poems = pd.read_csv(POEM_DEV)
        for _ in range(poem_repeat):                      # tiny poetry set -> repeat it
            for _, r in poems.iterrows():
                ex.append({"kind": "poem", "prompt": r["input"], "response": r["output"]})
    else:
        print(f"[warn] {POEM_DEV} missing")
    for variety, pattern in STORY_DEV.items():
        files = glob.glob(pattern)
        if not files:
            print(f"[warn] no dev file for {variety}")
            continue
        df = pd.read_csv(files[0]).sample(frac=1.0, random_state=seed).head(stories_per_variety)
        for _, r in df.iterrows():
            ex.append({"kind": "story", "prompt": r["Prompt"], "response": r["Story"]})
    rng.shuffle(ex)
    return ex


def encode(tok, prompt: str, response: str, max_len: int) -> dict:
    """Chat-template encoding; loss only on the response tokens (prompt tokens = -100).
    If too long, whole trailing lines of the response are dropped so it still ends cleanly with EOS."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    prompt_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    lines = str(response).split("\n")
    while True:
        r_ids = tok("\n".join(lines), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(p_ids) + len(r_ids) <= max_len or len(lines) <= 2:
            break
        lines.pop()
    ids = (p_ids + r_ids)[:max_len]
    labels = ([-100] * len(p_ids) + r_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id: int):
    import torch
    m = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), m), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), m), -100, dtype=torch.long)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.DEFAULT_MODEL)
    ap.add_argument("--out", default="adapters/qwen3b_lora")
    ap.add_argument("--stories-per-variety", type=int, default=200)
    ap.add_argument("--poem-repeat", type=int, default=3)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="use 5 for a quick smoke test")
    ap.add_argument("--q4", action="store_true", help="4-bit base model (QLoRA) if fp16 runs out of memory")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    import functools
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    model_id = config.MODELS.get(args.model, args.model)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    raw = load_examples(args.stories_per_variety, args.poem_repeat, args.seed)
    data = [encode(tok, e["prompt"], e["response"], args.max_len) for e in raw]
    lens = [len(d["input_ids"]) for d in data]
    n_poem = sum(e["kind"] == "poem" for e in raw)
    print(f"Training examples: {len(data)} ({n_poem} poems incl. repeats, {len(data) - n_poem} stories)")
    print(f"Tokens per example: mean {sum(lens) / len(lens):.0f}, max {max(lens)}; total {sum(lens)}")

    class DS(Dataset):
        def __len__(self): return len(data)
        def __getitem__(self, i): return data[i]

    kwargs = {"device_map": {"": 0}}
    if args.q4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    else:
        kwargs["dtype"] = torch.float16
    print(f"Loading {model_id} ({'4-bit' if args.q4 else 'fp16'}) ...")
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, **kwargs)
    if args.q4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir="/tmp/lora_ckpt", per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=10, fp16=True,
        logging_steps=10, save_strategy="no", report_to="none", remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", seed=args.seed)
    trainer = Trainer(model=model, args=targs, train_dataset=DS(),
                      data_collator=functools.partial(collate, pad_id=tok.pad_token_id))
    trainer.train()

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump({"args": vars(args), "log_history": trainer.state.log_history}, f, indent=1)
    print(f"\nAdapter saved to {args.out}")


if __name__ == "__main__":
    main()
