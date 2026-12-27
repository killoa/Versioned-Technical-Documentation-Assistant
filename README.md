# Versioned Python Docs Assistant

Ask a question about Python 3.9 or 3.13 and get passages from the documentation of **that** version, each with a
link to its exact section. Claude Code is the chat interface: it calls this project's MCP server and writes the
cited answer.

Results, method and limitations are in [REPORT.md](REPORT.md).

## How it works

```
official HTML docs (3.9.20, 3.13.0)
   -> ingest.py      one chunk per section or API entry, with version, page, section, link, hash
   -> search.py      version filter -> BM25 + embeddings -> rank fusion -> reranker
   -> mcp_server.py  search_documentation, compare_versions, find_troubleshooting_steps
   -> Claude Code    writes the answer and cites the links
```

| Part | Choice |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2`, plus our fine-tuned version |
| Storage | SQLite for text and metadata, one NumPy file for vectors |

## Set up (Windows, tested with Python 3.13)

```powershell
python -m venv .venv
# With an NVIDIA GPU, install the CUDA build of PyTorch first (about 2.5 GB). Skip this line on a CPU.
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src\ingest.py        # downloads the docs, builds the index (about 4 min on a CPU)
```

The `python-docs` MCP server needs this `.venv` and the index, so run these steps before opening Claude Code here.

Both models download from Hugging Face on first use, unless a copy is already in `models/`.
The fine-tuned reranker is not in git: until you train it, the search uses the original one, which scores the same
(see the report).

## Use it

**In Claude Code.** Open Claude Code in this folder and approve the `python-docs` server when asked (`.mcp.json`
registers it; `/mcp` shows its status). Then ask, for example:

- *I'm on Python 3.13. How do I install a package that imports distutils?*
- *What changed in asyncio timeouts between 3.9 and 3.13?*
- *On 3.9 I get `AttributeError: module 'asyncio' has no attribute 'timeout'`. Why?*

**From the terminal.**

```powershell
.venv\Scripts\python src\search.py 3.13 "How do I read a TOML file?"
.venv\Scripts\python src\demo_client.py       # starts the MCP server and calls all three tools
```

## Update the docs

Change `VERSIONS` or `PAGES` in `src/config.py`, or replace a file in `data/pages/`, and run `src/ingest.py` again.
Unchanged pages are not parsed, unchanged chunks are not embedded, and removed sections leave the index.

## Evaluate

```powershell
.venv\Scripts\python src\evaluate.py --failures
.venv\Scripts\python -m pytest tests
```

`data/eval_review.md` lists the 60 questions with links, for checking by hand.

## Fine-tune the reranker

```powershell
.venv\Scripts\python src\make_pairs.py                    # builds data/train_pairs.jsonl
.venv\Scripts\python src\train_reranker.py --time-check   # how long will it take on this machine?
.venv\Scripts\python src\train_reranker.py                # settings for a laptop CPU
.venv\Scripts\python src\evaluate.py
```

### With a GPU

1. Check that it is visible: `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
2. Train with longer inputs, which takes under a minute on an RTX 4060. The best epoch on the validation questions is
   kept automatically:
   `.venv\Scripts\python src\train_reranker.py --epochs 3 --batch 16 --max-length 384`
3. Run `src\evaluate.py` and update the numbers in `REPORT.md`.

If the GPU runs out of memory, lower `--batch` to 8.

## Files

| Path | What it holds |
|---|---|
| `src/config.py` | versions, pages, model names, limits |
| `data/eval_questions.jsonl` | 60 evaluation questions with labelled answers |
| `data/eval_review.md` | the same questions with links, for checking by hand |
| `data/synthetic_questions.jsonl` | training questions written by Claude for sampled passages |
| `data/train_pairs.jsonl` | training groups: question, right passage, four wrong ones |
| `data/results/` | latest metrics and per-question ranks |
| `models/reranker-finetuned/` | fine-tuned model and `training_info.json` (not in git) |
