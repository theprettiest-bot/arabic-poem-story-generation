"""Run the same test prompts over candidate models/parameters and save outputs +
automatic metrics to CSV, with empty columns for the manual rating rubric (1-5).

Usage:
    python evaluate.py --models qwen3b allam --grid
"""
import argparse
import os

import pandas as pd

import config
from generator import ArabicGenerator
from metrics import compute_metrics

TEST_PROMPTS = [
    {"content_type": "poem",  "topic": "الصداقة",  "tone": "hopeful",   "length": "short",  "language": "msa"},
    {"content_type": "poem",  "topic": "الوطن",    "tone": "emotional", "length": "medium", "language": "msa"},
    {"content_type": "poem",  "topic": "الطبيعة",  "tone": "simple",    "length": "short",  "language": "msa"},
    {"content_type": "story", "topic": "رحلة إلى الصحراء", "tone": "simple", "length": "short",  "language": "msa"},
    {"content_type": "story", "topic": "طفل يجد كنزاً",    "tone": "funny",  "length": "medium", "language": "msa"},
    {"content_type": "story", "topic": "الصداقة",          "tone": "emotional", "length": "short", "language": "egyptian"},
    {"content_type": "story", "topic": "العائلة",          "tone": "hopeful",   "length": "short", "language": "moroccan"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[config.DEFAULT_MODEL])
    ap.add_argument("--grid", action="store_true", help="test every setting in PARAM_GRID")
    args = ap.parse_args()

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    grids = config.PARAM_GRID if args.grid else [{}]
    rows = []

    for model_key in args.models:
        gen = ArabicGenerator(model_key)
        for params in grids:
            for p in TEST_PROMPTS:
                text = gen.generate(**p, **params)
                row = {"model": model_key, **p,
                       **{f"param_{k}": v for k, v in params.items()},
                       "output": text, **compute_metrics(text, p["topic"], p["content_type"])}
                # manual rubric, to be filled by the team (1-5)
                row.update({"rate_relevance": "", "rate_fluency": "",
                            "rate_coherence": "", "rate_creativity": "", "rate_structure": ""})
                rows.append(row)
                print(f"[{model_key}] {p['content_type']}/{p['topic']} -> {row['n_words']} words")
        gen.unload()

    out = f"{config.RESULTS_DIR}/evaluation.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig: Excel-safe Arabic
    print(f"Saved {len(rows)} results to {out}")


if __name__ == "__main__":
    main()
