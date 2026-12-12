"""Central configuration for the P9 Arabic Poem & Story Generation project."""

# ---------------------------------------------------------------------------
# Candidate models (Hugging Face ids). Verify each id/licence on the Hub before
# use: some repos are gated and require accepting terms + `huggingface-cli login`.
# ---------------------------------------------------------------------------
MODELS = {
    "qwen3b":  "Qwen/Qwen2.5-3B-Instruct",                # light, fits free Colab T4
    "qwen7b":  "Qwen/Qwen2.5-7B-Instruct",                # better Arabic, use 4-bit on T4
    "allam":   "humain-ai/ALLaM-7B-Instruct-preview",     # Arabic-focused
    "fanar":   "QCRI/Fanar-1-9B-Instruct",                # Arabic-focused (needs more VRAM / 4-bit)
}
DEFAULT_MODEL = "qwen3b"

# ---------------------------------------------------------------------------
# Generation parameters (the ones listed in the checkpoint report)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "temperature": 0.8,          # creativity / variation
    "top_p": 0.9,                # nucleus sampling
    "repetition_penalty": 1.1,   # reduces repeated words / sentences
    "max_new_tokens": None,      # None -> derived from the chosen length (see prompts.py)
}

# Parameter grid for the experiments in evaluate.py
PARAM_GRID = [
    {"temperature": 0.5, "top_p": 0.9, "repetition_penalty": 1.1},
    {"temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.1},
    {"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.15},
]

# ---------------------------------------------------------------------------
# Datasets (both are distributed through GitHub repositories)
# ---------------------------------------------------------------------------
POETRY_REPO = "https://github.com/mbzuai-nlp/instructpoet-ar"   # Arabic Poetry IFT
STORIES_REPO = "https://github.com/UBC-NLP/arastories"          # AraStories
RAW_DIR = "data/raw"
POETRY_DIR = f"{RAW_DIR}/instructpoet-ar"
STORIES_DIR = f"{RAW_DIR}/arastories"
_SAMPLED = f"{POETRY_DIR}/evaluation/grid_search/grid_search_results/sampled_data"
# Files of the poetry repo that are useful for this project (the rest are paper evaluation results)
POETRY_FILES = {
    "generation":   f"{_SAMPLED}/generation/test/generation_ift.tsv",
    "continuation": f"{_SAMPLED}/continuation/test/continuation_ift.tsv",
}
# Reference outputs of the authors' models + their best decoding settings (for comparison/justification)
POETRY_BEST_PARAMS_DIR = f"{POETRY_DIR}/evaluation/grid_search/best_decoding_parameters"
MAX_ROWS_PER_FILE = 20000     # cap very large files so Colab RAM is not exhausted

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"
SEED = 42
