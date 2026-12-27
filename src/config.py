from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PAGES_DIR = DATA / "pages"          # extracted HTML, one folder per version
INDEX_DIR = DATA / "index"
DB_PATH = INDEX_DIR / "chunks.sqlite"
VEC_PATH = INDEX_DIR / "vectors.npz"
CACHE_DIR = DATA / "cache"
EVAL_PATH = DATA / "eval_questions.jsonl"
SYNTHETIC_PATH = DATA / "synthetic_questions.jsonl"
PAIRS_PATH = DATA / "train_pairs.jsonl"
RESULTS_DIR = DATA / "results"
MODELS = ROOT / "models"

# Short version used in metadata and URLs -> exact release that was downloaded.
VERSIONS = {"3.9": "3.9.20", "3.13": "3.13.0"}
ZIP_URL = "https://www.python.org/ftp/python/doc/{full}/python-{full}-docs-html.zip"
DOC_URL = "https://docs.python.org/{version}/{page}.html"

SHARED_PAGES = [
    "library/asyncio-task", "library/asyncio-queue", "library/asyncio-sync",
    "library/asyncio-exceptions", "library/asyncio-dev", "library/asyncio-subprocess",
    "library/asyncio-stream", "library/typing", "library/datetime", "library/zoneinfo",
    "library/pathlib", "library/subprocess", "library/logging", "library/venv",
    "library/dataclasses", "library/importlib.metadata", "library/shutil",
    "library/sqlite3", "library/json", "library/exceptions",
    "tutorial/errors", "tutorial/venv", "faq/programming", "faq/library",
    "faq/windows", "installing/index",
]
PAGES = {
    # distutils, imp and cgi no longer exist in 3.13; that is the point of keeping them.
    "3.9": SHARED_PAGES + ["library/distutils", "library/imp", "library/cgi",
                           "distutils/introduction", "whatsnew/3.9"],
    "3.13": SHARED_PAGES + ["library/asyncio-runner", "library/tomllib",
                            "whatsnew/3.10", "whatsnew/3.11", "whatsnew/3.12", "whatsnew/3.13"],
}

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
FINETUNED_DIR = MODELS / "reranker-finetuned"

CHUNK_TOKENS = 240      # rough size limit per chunk; both models read at most 512 word pieces
MIN_ENTRY_TOKENS = 45   # API entries shorter than this are merged with their neighbours
RERANK_MAX_LENGTH = 384
CANDIDATES = 20         # how many fused results the reranker sees

# Local chat model (src/chat.py), served by Ollama on this computer.
OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3:4b"
CHAT_CONTEXT = 8192     # tokens; Ollama's own default is too small for five passages and the question


def model_path(hub_id: str) -> str:
    """Use the copy in models/ when it is there, otherwise the Hugging Face id."""
    local = MODELS / hub_id.split("/")[-1]
    return str(local) if (local / "model.safetensors").exists() else hub_id
