# 02 — User Requirements

## 1. Feature List

| Priority | Feature | Purpose | Short Scope |
| :---: | :--- | :--- | :--- |
| **P0** | **Watched PDF Folders** | Register local PDF collections. | Add/remove/list one or more root folders (recursive scan), view index stats via CLI (`add`, `remove`, `folders`, `status`). |
| **P0** | **Incremental & Background Sync** | Keep index synced with disk without freezing the UI. | Manual `findpaper sync` or `< 50ms` diff check when opening TUI: prune deleted records immediately, extract/index new/modified files in background; detect renames/moves via SHA-256 to preserve metadata. |
| **P0** | **Smart Script Extraction** | Clean extraction with zero LLM dependency. | Uses PyMuPDF coordinates to remove repeated headers/footers, preserve 2-column order, skip corrupt/encrypted/scanned/`> 30`-page files; extracts basic Metadata (`Title`, `Authors`, `Year`, `Pages`, `Path`) and key sections (`Abstract`, `Conclusion`, `middle_filtered` without `References`/`Appendix`, plus head/tail fallback). |
| **P0** | **Two-Stage Hybrid Search (Name → Content)** | Fast exact filename recall plus accurate Vi ↔ En semantic search. | Group 1 ranks filename/title matches first; Group 2 runs BM25 + Dense Vector (Top-50) → RRF → ONNX INT8 Cross-Encoder → optional LLM Rerank → `score_threshold` filtering (supports `--no-threshold`, `--folder`, `--name-only`, `--no-llm`). |
| **P0** | **2-Column TUI & Default PDF Opener** | Rapid triage, metadata preview, and one-key open. | Left pane: search input (live name filter; `Enter` runs full semantic search) + matching file list; right pane: metadata preview only; pressing `Enter` opens via detached `xdg-open` and keeps the TUI open. |
| **P1** | **Optional LLM Metadata Enrichment** | Enrich metadata with summary & keywords from main body text. | Phase 2 resumable background queue via Gemini, OpenRouter, or Ollama; saves `Summary` + `Keywords`, updates FTS5 and FAISS automatically. Fully optional. |
| **P1** | **Optional LLM Reranking** | Refine top-ranked results when an LLM is configured. | Runs sequentially after Cross-Encoder on top-10/15 compact summaries; hard `4s` timeout with instant fallback to local Cross-Encoder on error/429. |
| **P1** | **Interactive Settings & Bilingual UI** | Configure FindPaper without hand-editing TOML. | `findpaper config` CLI (`show`, `set`, `llm`, `reset`, `path`) and TUI Settings modal (`s`), including live UI language toggle (`en` default, `vi` optional). |

## 2. Primary Workflows

1. **Setup & Sync:**
   - Register PDF folders (`findpaper add <dir>`) and optionally configure an LLM (`findpaper config llm` or press `s` in TUI).
   - Run `findpaper sync` or launch `findpaper` (TUI auto-syncs in background). Phase 1 indexes locally for immediate search; Phase 2 (if LLM enabled) enriches metadata resumable in the background.
2. **Search, Preview & Open:**
   - Open TUI (`findpaper`) or run CLI (`findpaper search "<query>"`).
   - In TUI, type to filter filenames instantly; press `Enter` for full hybrid semantic search + rerank; browse the left list to inspect metadata on the right.
   - Press `Enter` on a selected result to open it with `xdg-open` while keeping the TUI active (`q`/`Esc` to quit).
3. **Edge-Case Handling:**
   - Corrupted, password-protected, scanned, or oversized (`> 30` pages / `> 50 MB`) PDFs are skipped without aborting the batch.
   - Zero results above `score_threshold`: clearly notifies the user and offers `--no-threshold` (CLI) or `t` (TUI).
   - LLM offline / HTTP 429 / timeout: leaves remaining docs `pending` for resumption; search immediately falls back to local Cross-Encoder.
   - File deleted during an active TUI session: displays an error notification without crashing.

## 3. Constraints & Acceptance Criteria

- **Speed:** Local CPU search **< 2 seconds** (200–500 papers); LLM rerank mode **2–5 seconds** (hard `4s` timeout).
- **Offline Independence:** With `provider = "none"`, indexing, metadata preview, and search work **100% offline**.
- **Cross-Lingual Relevance:** Vietnamese queries retrieve relevant English papers and vice versa; irrelevant queries are filtered out by `score_threshold`.
- **[OPEN QUESTION]** Empirically tune `score_threshold` (default `0.35`) and `rerank_top_k` (default `30`) on a larger real-world paper corpus.
