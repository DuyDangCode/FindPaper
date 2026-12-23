# 03 — Architecture & Technology Framework

## 1. System Architecture

```mermaid
flowchart TB
    UI["Terminal UI: Typer CLI + Textual TUI (2-column + Settings Modal)"]
    Core["Core Pipeline: Sync/Diff · Smart Extractor · Hybrid Search · Optional LLM · i18n · xdg-open"]
    IR["Local ONNX CPU: multilingual-e5-small + Cross-Encoder INT8"]
    Store["Local Storage (XDG): config.toml · SQLite (WAL + FTS5) · FAISS IndexFlatIP · Model Cache"]
    Ext["Optional LLM: Gemini / OpenRouter / Ollama"]

    UI --> Core
    Core --> IR
    Core --> Store
    Core -. "Optional (Enrichment & Rerank)" .-> Ext
```

- **Search Pipeline:** Stage 1 (`file_name`/`title` match `< 10ms`) → Stage 2 (`FTS5 BM25` + `FAISS Dense` → `RRF` Top-50 → `Cross-Encoder ONNX INT8` Top-`rerank_top_k` → *(optional)* `LLM Rerank` Top-15 → `score_threshold` filter & Stage 1 deduplication).
- **Non-blocking Startup:** TUI renders immediately while ONNX models preload into RAM (~300–600 MB) and background sync runs asynchronously.

## 2. Technology Stack

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language & Packaging** | Python 3.11+, `pyproject.toml`, `uv` | Natural fit for PDF/ONNX/FAISS ecosystem; single-command reproducible installs on Ubuntu. |
| **CLI & TUI** | `Typer` + `Textual` | Type-safe CLI; async 2-column TUI with modals, background workers, and reliable UTF-8 rendering. |
| **PDF Extraction** | `PyMuPDF` (`fitz`) | C/C++ speed and coordinate-level access for 2-column layouts, header/footer removal, and section splitting. |
| **Metadata DB & BM25** | `SQLite` (`WAL mode` + `FTS5`) | Zero-server built-in storage; `WAL` allows concurrent background writes and TUI reads; `FTS5` delivers millisecond BM25. |
| **Dense Vector Store** | `FAISS` (`IndexIDMap2(IndexFlatIP)`, L2-normalized) | Compact exact cosine search (~4 MB RAM for ~2,500 vectors), `< 5ms` query latency, atomic persistence. |
| **ONNX CPU Models (Vi ↔ En)** | `intfloat/multilingual-e5-small` (384d) + multilingual Cross-Encoder INT8 (`jina-reranker-v2-base-multilingual`) | Strong Vi ↔ En cross-lingual retrieval while remaining fast on CPU once preloaded. |
| **Optional LLM Client** | `httpx` + `Pydantic` | Supports OpenAI-compatible `/chat/completions` (OpenRouter, Ollama, Gemini AI Studio) and Vertex AI Express Mode (`AQ.*` keys); strict JSON schema validation. |
| **PDF Viewer** | `xdg-open` (detached subprocess) | Uses the user's default Ubuntu PDF viewer without disrupting the TUI. |

## 3. Repository Structure

```text
FindPaper/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .env.example
├── docs/
│   ├── 01-project-overview.md       # Vietnamese docs
│   ├── 02-user-requirements.md
│   ├── 03-architecture-and-tech.md
│   └── en/                          # English docs
│       ├── 01-project-overview.md
│       ├── 02-user-requirements.md
│       └── 03-architecture-and-tech.md
├── src/findpaper/
│   ├── cli.py              # Typer CLI commands (add/remove/folders/status/sync/search/enrich/config)
│   ├── config.py           # XDG TOML load/save/validation + .env loader
│   ├── i18n.py             # English (default) & Vietnamese UI translations
│   ├── db.py               # SQLite (WAL + FTS5) schema and queries
│   ├── extractor.py        # Smart Script PDF extraction (PyMuPDF)
│   ├── sync.py             # Fast <50ms diff & incremental sync worker
│   ├── vector_store.py     # Persistent FAISS IndexIDMap2(IndexFlatIP)
│   ├── models.py           # Local ONNX CPU model download/preload/inference
│   ├── search.py           # Two-stage hybrid retrieval, RRF, and reranking
│   ├── llm_client.py       # Gemini / OpenRouter / Ollama client + rate limiter
│   ├── enricher.py         # Phase 2 resumable metadata enrichment + re-indexing
│   ├── llm_reranker.py     # Optional LLM reranker with hard timeout & fallback
│   ├── tui.py              # 2-column Textual TUI + SettingsModal
│   └── opener.py           # Detached xdg-open launcher
└── tests/
```

**XDG runtime paths on Ubuntu:**
- Configuration: `~/.config/findpaper/config.toml`
- Data: `~/.local/share/findpaper/findpaper.db`, `~/.local/share/findpaper/vectors.faiss`, `~/.local/share/findpaper/sync.lock`
- ONNX model cache: `~/.cache/findpaper/models/`

## 4. Core Entities & Conventions

- **Entities:**
  - `WatchedFolder`: Root PDF directory scanned recursively.
  - `Document`: Represents one PDF file (`mtime`, `file_size`, SHA-256 `content_hash`), Smart Script metadata (`title`, `authors`, `year`, `abstract`, `conclusion`, `total_pages`), optional LLM metadata (`llm_summary`, `keywords`), and pipeline statuses (`index_status`, `enrichment_status`).
  - `DocumentSection`: High-signal text regions (`title_meta`, `abstract`, `conclusion`, `middle_filtered`, `llm_enrichment`, `fallback_head`/`fallback_tail`) feeding FTS5, FAISS, and LLM enrichment.
- **Conventions:**
  - **Default limits:** `max_pages = 30`, `max_file_size_mb = 50` (configurable); oversized/invalid files are marked `skipped` so future syncs don't reopen them.
  - **Rename/Move preservation:** Matching SHA-256 `content_hash` against deleted records relocates the document path while retaining extracted metadata and LLM enrichment.
  - **Post-enrichment re-indexing:** Newly created `llm_enrichment` sections trigger FTS5 trigger updates and incremental FAISS re-indexing.
  - **Security & Concurrency:** API keys are read strictly from environment variables (or local `.env` at runtime, never saved in `config.toml` or committed to git); SQLite `WAL mode`, atomic temp-file replacement for `config.toml` and `vectors.faiss`, and `flock`-based sync locking.
