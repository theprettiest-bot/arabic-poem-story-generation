"""Dataset download, inspection, cleaning and splitting.

Poetry repo (mbzuai-nlp/instructpoet-ar): mostly paper evaluation results, so only the
instruction files listed in config.POETRY_FILES are processed.
Stories repo (UBC-NLP/arastories): all data files found are processed.

Usage (Colab):
    !python data_prep.py --clone     # git clone both repos into data/raw/
    !python data_prep.py --list      # show target poetry files + files found in the stories repo
    !python data_prep.py             # inspect + clean + split
"""
import argparse
import csv
import json
import os
import re
import subprocess

import pandas as pd

import config

DATA_EXT = {".csv", ".tsv", ".json", ".jsonl", ".parquet"}


def clone_repos():
    os.makedirs(config.RAW_DIR, exist_ok=True)
    for url, folder in [(config.POETRY_REPO, config.POETRY_DIR), (config.STORIES_REPO, config.STORIES_DIR)]:
        if os.path.isdir(folder):
            print(f"[skip] {folder} already exists")
        else:
            subprocess.run(["git", "clone", "--depth", "1", url, folder], check=False)


def find_data_files(folder: str) -> list[str]:
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d != ".git"]
        for f in files:
            if os.path.splitext(f)[1].lower() in DATA_EXT:
                found.append(os.path.join(root, f))
    return sorted(found)


def _read_delimited(path: str, sep: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=sep, nrows=config.MAX_ROWS_PER_FILE)
    except Exception:       # stray quotes in poetry text -> tolerant fallback
        return pd.read_csv(path, sep=sep, nrows=config.MAX_ROWS_PER_FILE, engine="python",
                           quoting=csv.QUOTE_NONE, on_bad_lines="skip")


def load_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return _read_delimited(path, ",")
    if ext == ".tsv":
        return _read_delimited(path, "\t")
    if ext == ".parquet":
        return pd.read_parquet(path).head(config.MAX_ROWS_PER_FILE)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True, nrows=config.MAX_ROWS_PER_FILE)
    with open(path, encoding="utf-8") as fh:               # .json
        data = json.load(fh)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    return pd.json_normalize(data[:config.MAX_ROWS_PER_FILE])


def normalize_text(s):
    """Light normalisation only (whitespace, odd marks, repeated punctuation).
    Diacritics and letter forms are kept because they matter in poetry."""
    if not isinstance(s, str):
        return s
    s = s.replace("\u200f", "").replace("\u200e", "").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"([!?؟.،])\1{2,}", r"\1", s)
    return s.strip()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    if df.empty or df.shape[1] == 0:
        print("    (empty table, nothing to clean)")
        return df
    text_cols = [c for c in df.columns if df[c].map(lambda x: isinstance(x, str)).any()]
    for c in text_cols:
        df[c] = df[c].map(normalize_text)
    if text_cols:
        df = df.replace("", pd.NA).dropna(how="all", subset=text_cols)           # empty records
    df = df.reset_index(drop=True)
    df = df[~df.astype(str).duplicated()].reset_index(drop=True)                 # duplicates
    print(f"    cleaned: {before} -> {len(df)} rows")
    return df


def split_dev_test(df: pd.DataFrame, test_size: int = 50):
    df = df.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)
    test_size = min(test_size, max(1, len(df) // 5))
    return df.iloc[test_size:].reset_index(drop=True), df.iloc[:test_size].reset_index(drop=True)


def inspect(df: pd.DataFrame, path: str):
    print(f"\n  === {path}\n      {len(df)} rows, columns = {list(df.columns)}")
    if len(df):
        for k, v in df.iloc[0].items():
            print(f"      [{k}] {str(v)[:250]!r}")


def process_files(tag: str, named_paths: dict[str, str]):
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    for name, p in named_paths.items():
        if not os.path.exists(p):
            print(f"  [missing] {p}")
            continue
        try:
            df = load_any(p)
        except Exception as e:
            print(f"  [skip] {p}: {e}")
            continue
        inspect(df, p)
        df = clean_dataframe(df)
        if df.empty:
            continue
        dev, test = split_dev_test(df)
        dev.to_csv(f"{config.PROCESSED_DIR}/{tag}_{name}_dev.csv", index=False, encoding="utf-8-sig")
        test.to_csv(f"{config.PROCESSED_DIR}/{tag}_{name}_test.csv", index=False, encoding="utf-8-sig")
        print(f"    saved {len(dev)} dev + {len(test)} test rows -> {config.PROCESSED_DIR}/{tag}_{name}_*.csv")


def stories_files() -> dict[str, str]:
    files = find_data_files(config.STORIES_DIR)
    return {os.path.splitext(os.path.relpath(p, config.STORIES_DIR))[0].replace(os.sep, "_"): p for p in files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.clone:
        clone_repos()

    st = stories_files()
    if args.list:
        print("\n## Poetry target files")
        for n, p in config.POETRY_FILES.items():
            print(f"  {'OK     ' if os.path.exists(p) else 'MISSING'} {n}: {p}")
        print(f"\n## Stories repo: {len(st)} data file(s)")
        for n, p in st.items():
            print(f"  {os.path.getsize(p)/1e6:8.2f} MB  {p}")
    else:
        print("\n##### POETRY")
        process_files("poetry", config.POETRY_FILES)
        print("\n##### STORIES")
        process_files("stories", st)
