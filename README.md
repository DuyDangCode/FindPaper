# FindPaper

**FindPaper** is a fast, local, bilingual (**English ↔ Vietnamese**) smart PDF paper search tool for **Ubuntu Linux** with both a **Typer CLI** and a **2-column Textual TUI**.

It combines coordinate-aware PDF extraction (Smart Script), local CPU hybrid retrieval (**BM25 + Dense Vector + RRF + ONNX INT8 Cross-Encoder**), and **optional LLM** metadata enrichment & reranking — so you can search 200–500 local research papers **100% offline** in under 2 seconds, preview synthesized metadata, and open the selected PDF with `xdg-open`.

---

## Features

- **100% Offline Local CPU Search (< 2s):** Works completely without an API key using `intfloat/multilingual-e5-small` (384d) and a quantized multilingual Cross-Encoder on CPU.
- **Cross-Lingual (Vi ↔ En):** Query in Vietnamese to retrieve English papers and vice versa, with accent-insensitive filename/title matching.
- **Smart Script PDF Extraction:** Uses PyMuPDF coordinates to remove repeated headers/footers, respect 2-column academic layouts, strip `References`/`Appendix` noise from main-body text, and safely skip corrupted, encrypted, scanned, or oversized PDFs.
- **Incremental & Background Sync:** Fast `< 50ms` diff check on TUI startup prunes deleted entries immediately, preserves metadata across renames/moves via SHA-256 hash matching, and extracts/indexes new or modified files asynchronously with `flock` locking.
- **2-Column Textual TUI:** Live filename filtering as you type, full semantic search on `Enter`, rich metadata preview on the right pane, and detached `xdg-open` launch.
- **Optional LLM (Gemini / OpenRouter / Ollama):**
  - **Phase 2 Resumable Enrichment:** Generates concise `Summary` + `Keywords` from extracted body text and automatically updates FTS5 & FAISS. Stops gracefully on HTTP 429/timeout so the next session resumes where it left off.
  - **Sequential LLM Reranking:** Refines the top-15 Cross-Encoder candidates with a hard timeout (default `4.0s`) and **instant fallback** to local Cross-Encoder results on any error.
- **Built-in Settings & Bilingual UI:** Interactive TUI Settings modal (`s`) and `findpaper config` CLI with English default and live switching between **English (`en`)** and **Vietnamese (`vi`)**.

---

## Detailed Search Pipeline

FindPaper uses a **two-stage hybrid retrieval pipeline** designed to stay fast on CPU while maximizing both exact filename recall and cross-lingual semantic precision:

```mermaid
flowchart TD
    Q["User Query (English or Vietnamese)"] --> S1["Stage 1: Fast Name / Title Match (< 10ms)\nAccent-insensitive exact, prefix, substring & token matching"]
    Q --> S2A["Stage 2a: Lexical Search (SQLite FTS5 BM25)\nMatches high-signal sections (title, abstract, conclusion, llm_enrichment, fallback)"]
    Q --> S2B["Stage 2b: Dense Semantic Search (FAISS IndexFlatIP)\nQuery encoded with multilingual-e5-small (384d, L2-normalized cosine)"]

    S2A --> RRF["Stage 2c: Reciprocal Rank Fusion (RRF)\nscore(d) = Σ 1 / (k + rank_i(d)), default k = 60\nDeduplicates Stage 1 matches & keeps top rerank_top_k (default 30)"]
    S2B --> RRF

    RRF --> CE["Stage 2d: Local Cross-Encoder Rerank (ONNX INT8 CPU)\nScores compact (query, title + abstract + conclusion + llm_enrichment) pairs"]
    CE --> LLM{"Optional LLM Enabled?\n(rerank_enabled = true)"}
    LLM -- Yes --> LLMR["Stage 2e: Sequential LLM Rerank (Top 15)\nHard timeout (default 4.0s)\nInstant fallback to Cross-Encoder on timeout/429/error"]
    LLM -- No --> TH["Stage 2f: score_threshold Filter (default 0.35)\nDrops low-relevance candidates (bypass with --no-threshold / 't')"]
    LLMR --> TH

    S1 --> OUT["Final Results: Group 1 (Filename/Title Matches) + Group 2 (Semantic Matches)"]
    TH --> OUT
```

### Step-by-Step Breakdown

1. **Stage 1 — Fast Name / Title Match (`< 10ms`):**
   - Normalizes Unicode diacritics (including Vietnamese `đ → d`) and collapses `_`, `-`, and whitespace.
   - Scores matches across `file_name`, file stem, and extracted `title` (`1.0` exact, `0.95` prefix, `0.85` substring, `0.75` all-token match).
   - Results appear first in **Group 1** and work even with `--name-only` (without loading ONNX models).
2. **Stage 2a — Lexical Retrieval (`SQLite FTS5 BM25`):**
   - Tokenizes and safely escapes the query into a `unicode61` FTS5 `OR` query over indexable sections (`title_meta`, `abstract`, `conclusion`, `llm_enrichment`, `fallback_head`, `fallback_tail`).
   - Returns up to `retrieval_top_k * 2` section hits, keeping the best BM25 score per document.
3. **Stage 2b — Dense Semantic Retrieval (`FAISS IndexIDMap2(IndexFlatIP)`):**
   - Encodes the query with `intfloat/multilingual-e5-small` (384 dimensions, L2-normalized for exact cosine similarity via inner product).
   - Optionally restricts results to a single watched folder (`--folder` / `f` key).
   - Aggregates the highest-scoring section per document (top `retrieval_top_k = 50`).
4. **Stage 2c — Reciprocal Rank Fusion (RRF) & Deduplication:**
   - Merges BM25 and dense ranked document lists using `1 / (rrf_k + rank)` (`rrf_k = 60`).
   - Removes documents already returned in **Stage 1** so no paper appears twice.
   - Selects the top `rerank_top_k` (default `30`) candidates for deep scoring.
5. **Stage 2d — Local Cross-Encoder Reranking (ONNX INT8 CPU):**
   - Builds a compact high-signal passage (`Title`, `Abstract`, `Conclusion`, `llm_enrichment`, or head/tail fallback; truncated to ~1,600 chars).
   - Computes calibrated relevance scores in `[0.0, 1.0]` on CPU.
6. **Stage 2e — Optional LLM Reranking (if enabled):**
   - Sends only compact metadata (`doc_id`, `title`, `year`, `llm_summary` or truncated `abstract`, `keywords`) for the top `llm.rerank_top_k` (default `15`) candidates.
   - Enforces a hard timeout (`llm.timeout_seconds`, default `4.0s`) and **falls back immediately** to the local Cross-Encoder scores on timeout, HTTP 429, auth error, or malformed JSON.
7. **Stage 2f — Threshold Filtering (`score_threshold`):**
   - Filters out semantic candidates below `search.score_threshold` (default `0.35`) to eliminate irrelevant noise.
   - If nothing clears the threshold, FindPaper reports how many candidates were filtered and lets you bypass it (`--no-threshold` in CLI or `t` in TUI).

---

## Requirements & Installation

- **OS:** Ubuntu Linux (CPU)
- **Python:** `3.11+`
- **Package manager:** [`uv`](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/DuyDangCode/FindPaper.git
cd FindPaper
uv sync
```

---

## Quickstart

```bash
# 1. Register one or more PDF folders (recursively scanned)
uv run findpaper add ~/Documents/Papers

# 2. Extract PDF text, update FTS5, and build FAISS vectors
uv run findpaper sync

# 3. Launch the 2-column TUI
uv run findpaper

# Or search directly from the CLI
uv run findpaper search "sparse attention for transformers"
uv run findpaper search "tối ưu hóa bộ nhớ cho mô hình ngôn ngữ lớn"
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `findpaper` / `findpaper tui [--no-sync]` | Open the 2-column Textual TUI (auto-syncs in background by default). |
| `findpaper add <dir> [...]` | Register one or more root PDF folders (auto-merges child folders). |
| `findpaper remove <id\|path>` | Remove a folder from the index (original PDFs on disk are never deleted). |
| `findpaper folders` | List watched folders, sync timestamps, and document counts. |
| `findpaper status` | Show index stats, DB/FAISS paths and sizes, LLM mode, and UI language. |
| `findpaper sync [-f <id\|path>] [--no-extract] [--no-index]` | Run incremental sync, extraction, and FAISS indexing. |
| `findpaper search "<query>" [-f <id\|path>] [-k 10] [--no-threshold] [--name-only] [--no-llm]` | Run two-stage hybrid search from the terminal. |
| `findpaper enrich [-f <id\|path>] [-n <limit>] [--no-retry-errors] [--no-index]` | Run Phase 2 resumable LLM metadata enrichment. |
| `findpaper config show` | Show all settings and API key status (never prints secret values). |
| `findpaper config llm` | Interactive LLM setup wizard (or pass `--provider`, `--model`, `--rerank/--no-rerank`, `--timeout`). |
| `findpaper config set <section.field> <value>` | Update any setting (e.g., `ui.language vi`, `search.score_threshold 0.4`). |
| `findpaper config reset [--yes]` | Reset all settings to defaults. |
| `findpaper config path` | Print the path to `~/.config/findpaper/config.toml`. |

---

## TUI Keyboard Shortcuts

Mouse tracking is disabled by default so the TUI stays 100% keyboard-driven (and terminal text selection works normally).

| Key | Action |
| :--- | :--- |
| `/` | Focus search input |
| `j` / `k` (or `↓` / `↑`) | Move through results (left pane) or scroll preview (right pane) |
| `g` / `G` | Jump to top / bottom of results or preview |
| `h` / `l` | Focus left results pane / right preview pane |
| `Ctrl+H` / `Ctrl+J` / `Ctrl+K` / `Ctrl+L` | Move focus between Search, Results, and Preview panels (Vim-style) |
| `Enter` | Run semantic search (in input) / Open selected PDF via `xdg-open` (in list) |
| `t` | Toggle `score_threshold` filtering on/off |
| `f` | Cycle watched-folder filter |
| `r` | Trigger incremental background sync |
| `s` | Open Settings modal (Language, LLM, Search, Indexing) |
| `q` / `Esc` | Quit TUI (or close modal) |

---

## Configuration & Optional LLM

FindPaper follows the Ubuntu XDG Base Directory Specification:

- **Config file:** `~/.config/findpaper/config.toml`
- **Database & vectors:** `~/.local/share/findpaper/findpaper.db`, `vectors.faiss`, `sync.lock`
- **ONNX model cache:** `~/.cache/findpaper/models/`

Example `config.toml`:

```toml
[ui]
language = "en" # "en" (default) or "vi"

[indexing]
max_pages = 30
max_file_size_mb = 50

[search]
score_threshold = 0.35
rerank_top_k = 30
embedding_model = "intfloat/multilingual-e5-small"
reranker_model = "jinaai/jina-reranker-v2-base-multilingual"
rrf_k = 60
retrieval_top_k = 50

[llm]
provider = "none" # "none", "gemini", "openrouter", or "ollama"
model = ""
base_url = ""
api_key_env = "OPENROUTER_API_KEY"
timeout_seconds = 4.0
enrich_timeout_seconds = 30.0
enrich_requests_per_minute = 15
rerank_enabled = true
rerank_top_k = 15
```

### API Keys & Security

- API keys are **never** written to `config.toml` or committed to git.
- Copy [`.env.example`](./.env.example) to your local `.env` (or export variables in your shell):
  - `GEMINI_API_KEY` for `provider = "gemini"` (automatically used when `api_key_env` is left at default). Supports both Google AI Studio keys (`AIza...`) via Gemini's OpenAI-compatible endpoint and Vertex AI Express Mode keys (`AQ.*`).
  - `OPENROUTER_API_KEY` for `provider = "openrouter"`.
  - No key required for `provider = "ollama"` (local server at `http://localhost:11434/v1`).

---

## Documentation

- **English:** [01-project-overview.md](./docs/en/01-project-overview.md) · [02-user-requirements.md](./docs/en/02-user-requirements.md) · [03-architecture-and-tech.md](./docs/en/03-architecture-and-tech.md)
- **Vietnamese:** [01-project-overview.md](./docs/01-project-overview.md) · [02-user-requirements.md](./docs/02-user-requirements.md) · [03-architecture-and-tech.md](./docs/03-architecture-and-tech.md)

---

## Development & Testing

```bash
uv run pytest -q       # Run all offline unit & integration tests
uv run ruff check .    # Lint & formatting checks
```
