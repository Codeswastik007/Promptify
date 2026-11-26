"""Central settings for the project."""

from pathlib import Path

# --- Folder layout ---------------------------------------------------------
# This file is src/promptify/config.py, so the project root is 2 levels up.
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# --- Dataset ---------------------------------------------------------------
# Real user chats with many different LLMs (needs a free Hugging Face account
# and accepting the dataset's terms on its Hugging Face page).
DATASET_NAME = "lmsys/lmsys-chat-1m"
DATASET_LANGUAGE = "English"
DEFAULT_NUM_ROWS = 20_000
RANDOM_SEED = 42
RAW_PAIRS_PATH = RAW_DIR / "lmsys_pairs.csv"
PROCESSED_PAIRS_PATH = PROCESSED_DIR / "pairs_with_tokens.csv"

# --- Tokenizer -------------------------------------------------------------
# OpenAI's tokenizer used by the GPT-4o family. Other providers use different
# tokenizers, so their real token counts can differ a little.
DEFAULT_ENCODING = "o200k_base"

# --- Context window --------------------------------------------------------
# Used for the "% of context window used" metric (in tokens).
DEFAULT_CONTEXT_WINDOW = 128_000

# --- Reports ---------------------------------------------------------------
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

# --- Prediction ranges and the saved model ---------------------------------
# A prediction range should contain the real length about this often.
INTERVAL_COVERAGE = 0.8
# In the training data, most chatbots' answers were cut off around this length.
LIKELY_CUTOFF_TOKENS = 450
MODEL_PATH = MODELS_DIR / "promptify_model.joblib"

# --- Local language model (Ollama) -----------------------------------------
OLLAMA_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "qwen2.5:7b-instruct"
EMBEDDING_MODEL = "nomic-embed-text"
# A 7B model on a laptop can be slow, so we are willing to wait a long time.
LLM_TIMEOUT_SECONDS = 300
# Stop generating after this many tokens, so one reply can never run on forever.
DEFAULT_MAX_NEW_TOKENS = 1024

# --- Prompt improver -------------------------------------------------------
# Below this similarity (0 to 1) we warn that a rewrite may have changed the
# meaning. This is a rough starting value; check it against real examples.
MEANING_WARNING_SIMILARITY = 0.8
REWRITE_MAX_NEW_TOKENS = 300
# Low randomness: we want careful rewrites, not creative ones.
REWRITE_TEMPERATURE = 0.3