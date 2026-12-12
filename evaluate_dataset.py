"""Evaluate models on the REAL dataset prompts (Arabic Poetry IFT + AraStories test splits).

Run after data_prep.py. Example (Colab):
    !python evaluate_dataset.py --models qwen3b --n 5

Outputs results/dataset_evaluation.csv with automatic metrics and empty rating columns (1-5).
"""
import argparse
import ast
import glob
import os
import re

import pandas as pd

import config
from metrics import arabic_ratio, rhyme_letter_match, repetition_rate, words
from prompts import SYSTEM_PROMPT

POEM_FILE = f"{config.PROCESSED_DIR}/poetry_generation_test.csv"
STORY_PATTERNS = {
    "msa": f"{config.PROCESSED_DIR}/stories_*MSA*_test.csv",
    "egyptian": f"{config.PROCESSED_DIR}/stories_*Egyptian*_test.csv",
    "moroccan": f"{config.PROCESSED_DIR}/stories_*Moroccan*_test.csv",
}
MAX_TOKENS = {"poem": 400, "story": 700}

# "strict" prompt style: extra instruction appended to poem prompts (prompt-engineering experiment)
STRICT_POEM_SUFFIX = (
    "\n\nتعليمات إضافية: اكتب القصيدة مباشرة دون أي مقدمة أو شرح أو اعتذار أو تعليق بعدها. "
    "اكتب كل بيت في سطر مستقل، والتزم بالقافية أو حرف الروي المطلوب في نهاية كل بيت."
)


def make_prompt(job: dict, style: str) -> str:
    if style == "strict" and job["task"] == "poem":
        return job["prompt"] + STRICT_POEM_SUFFIX
    return job["prompt"]


def requested_rhyme(fields) -> str:
    try:
        return str(ast.literal_eval(fields).get("rhyme", ""))
    except Exception:
        return ""


def build_jobs(n: int) -> list[dict]:
    jobs = []
    if os.path.exists(POEM_FILE):
        df = pd.read_csv(POEM_FILE)
        df["_rhyme"] = df["template_input_fields"].map(requested_rhyme)
        # prompts that request a rhyme letter first, so rhyme_letter_match has data
        df = df.sort_values("_rhyme", key=lambda col: col.eq(""), kind="stable").head(n)
        for _, r in df.iterrows():
            jobs.append({"task": "poem", "variety": r.get("dialect", ""), "prompt": r["input"],
                         "reference": r["output"], "rhyme": r["_rhyme"]})
    else:
        print(f"[warn] {POEM_FILE} not found; run data_prep.py first")
    for variety, pattern in STORY_PATTERNS.items():
        files = glob.glob(pattern)
        if not files:
            print(f"[warn] no story file for {variety}")
            continue
        df = pd.read_csv(files[0]).head(n)
        for _, r in df.iterrows():
            jobs.append({"task": "story", "variety": variety, "prompt": r["Prompt"],
                         "reference": r["Story"], "rhyme": ""})
    return jobs


def score(job: dict, text: str) -> dict:
    m = {"n_words": len(words(text)), "arabic_ratio": round(arabic_ratio(text), 3),
         "foreign_letters": len(re.findall(r"[A-Za-z\u4e00-\u9fff]", text)),
         "repetition": repetition_rate(text), "ref_words": len(words(job["reference"]))}
    m["length_ratio"] = round(m["n_words"] / m["ref_words"], 2) if m["ref_words"] else None
    if job["task"] == "poem":
        m["n_lines"] = len([l for l in text.split("\n") if l.strip()])
        m["rhyme_letter_match"] = rhyme_letter_match(text, job["rhyme"]) if job["rhyme"] else None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[config.DEFAULT_MODEL])
    ap.add_argument("--n", type=int, default=5, help="examples per group (poems, and each story variety)")
    ap.add_argument("--temperature", type=float, default=config.DEFAULT_PARAMS["temperature"])
    ap.add_argument("--top_p", type=float, default=config.DEFAULT_PARAMS["top_p"])
    ap.add_argument("--repetition_penalty", type=float, default=config.DEFAULT_PARAMS["repetition_penalty"])
    ap.add_argument("--out", default=f"{config.RESULTS_DIR}/dataset_evaluation.csv",
                    help="output CSV (use a different name per model / setting)")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter from finetune_lora.py")
    ap.add_argument("--style", choices=["raw", "strict"], default="raw",
                    help="raw = dataset prompt as is; strict = add 'poem only, keep the rhyme' instruction to poems")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed, for reproducible runs")
    args = ap.parse_args()

    import torch
    from generator import ArabicGenerator, postprocess       # imported here so --help works without torch

    jobs = build_jobs(args.n)
    print(f"{len(jobs)} prompts x {len(args.models)} model(s)")
    rows = []
    for model_key in args.models:
        gen = ArabicGenerator(model_key, adapter=args.adapter)
        torch.manual_seed(args.seed)
        for i, job in enumerate(jobs, 1):
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": make_prompt(job, args.style)}]
            raw = gen.generate_raw(messages, temperature=args.temperature, top_p=args.top_p,
                                   repetition_penalty=args.repetition_penalty,
                                   max_new_tokens=MAX_TOKENS[job["task"]])
            text = postprocess(raw, job["task"])
            rows.append({"model": model_key + ("+lora" if args.adapter else ""), "style": args.style, "temperature": args.temperature, "top_p": args.top_p,
                         "repetition_penalty": args.repetition_penalty,
                         "task": job["task"], "variety": job["variety"], "prompt": job["prompt"],
                         "output": text, "reference": job["reference"], **score(job, text),
                         "rate_relevance": "", "rate_fluency": "", "rate_coherence": "",
                         "rate_creativity": "", "rate_structure": ""})
            print(f"[{model_key}] {i}/{len(jobs)} {job['task']}/{job['variety']}: {rows[-1]['n_words']} words")
        gen.unload()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = args.out
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} rows -> {out}\n")
    num = ["n_words", "arabic_ratio", "foreign_letters", "repetition", "length_ratio", "rhyme_letter_match"]
    summary = df.groupby(["model", "task", "variety"])[[c for c in num if c in df]].mean().round(2)
    print(summary.to_string())


if __name__ == "__main__":
    main()
