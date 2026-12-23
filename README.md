# FindPaper

English | [Tiếng Việt](./README.vi.md)

Fast, local, bilingual (**English ↔ Vietnamese**) smart PDF paper search for **Ubuntu Linux** (**Typer CLI + 2-column Textual TUI**). Works **100% offline** on CPU in under 2 seconds, with optional LLM enrichment and reranking.

![FindPaper 2-column TUI — Semantic Search & Metadata Preview](./docs/images/tui-search.svg)

<details>
<summary>More screenshots (More Like This &amp; Keyboard-Only Settings)</summary>

![More Like This — Similar Papers](./docs/images/tui-similar.svg)

![Settings Modal — 100% Keyboard-Operable](./docs/images/tui-settings.svg)

</details>

## Features

- **Offline CPU Hybrid Search (< 2s):** Fast name/title matching + `SQLite FTS5` (BM25) + `FAISS` (`multilingual-e5-small`) + `ONNX INT8` Cross-Encoder reranking.
- **Smart Script PDF Extraction:** Coordinate-aware PyMuPDF extraction strips repeated headers/footers, respects 2-column layouts, and skips encrypted, scanned, or oversized PDFs.
- **Incremental Sync:** Fast startup diff, `flock` locking, and SHA-256 rename/move tracking that preserves metadata.
- **Keyboard-Only 2-Column TUI:** Live name filtering, semantic search on `Enter`, metadata preview, and detached `xdg-open` PDF launch.
- **More Like This (`m` / `findpaper similar`):** Instant FAISS-based similar-paper lookup for indexed papers or external PDFs.
- **Optional LLM & Bilingual UI:** Gemini, OpenRouter, or Ollama for resumable summaries/reranking; live **English (`en`)** / **Vietnamese (`vi`)** switching via `s` or `findpaper config`.

## Installation & Daily Use

Requires **Ubuntu Linux**, **Python 3.11+**, and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DuyDangCode/FindPaper.git
cd FindPaper
uv sync

# Install globally for daily use (editable: auto-picks up git pull / local edits)
uv tool install --editable .

# If ~/.local/bin is not in PATH yet, run once and restart your shell:
uv tool update-shell
```

Other options:
- **Fixed snapshot:** `uv tool install .` (update with `uv tool install --force .`; remove with `uv tool uninstall findpaper`).
- **Zero extra venv:** `ln -sf "$PWD/.venv/bin/findpaper" ~/.local/bin/findpaper`

## Quickstart

```bash
findpaper add ~/Documents/Papers
findpaper sync
findpaper                                  # Launch 2-column TUI
findpaper search "sparse attention"        # Hybrid CLI search
findpaper similar ~/Downloads/paper.pdf    # Find similar papers in your library
```

## CLI Commands

| Command | Description |
| :--- | :--- |
| `findpaper` / `findpaper tui [--no-sync]` | Launch the 2-column TUI (auto-syncs in background by default). |
| `findpaper add <dir> [...]` | Register root PDF folders (scanned recursively). |
| `findpaper remove <id\|path>` | Remove a folder from index (keeps PDFs on disk). |
| `findpaper folders` / `findpaper status` | List watched folders or show index statistics. |
| `findpaper sync [-f <id\|path>] [--no-extract] [--no-index]` | Run incremental sync, extraction, and FAISS indexing. |
| `findpaper search "<query>" [-f <id\|path>] [-k 10] [--no-threshold] [--name-only] [--no-llm]` | Two-stage hybrid search from the terminal. |
| `findpaper similar <id\|name\|pdf> [-f <id\|path>] [-k 10]` | Find papers similar to an indexed paper or external PDF. |
| `findpaper enrich [-f <id\|path>] [-n <limit>]` | Run Phase 2 resumable LLM metadata enrichment. |
| `findpaper config show \| llm \| set \| reset \| path` | View or edit settings (`~/.config/findpaper/config.toml`). |

## TUI Shortcuts

Mouse tracking is disabled by default; everything works via keyboard:

| Key | Action |
| :--- | :--- |
| `/` | Focus search input |
| `j` / `k` (or `↓` / `↑`) | Move through results / scroll preview |
| `g` / `G` | Jump to top / bottom |
| `h` / `l` | Focus Results / Preview pane (outside text input) |
| `Ctrl+H` / `Ctrl+J` / `Ctrl+K` / `Ctrl+L` | Move focus between Search, Results, and Preview |
| `Enter` | Semantic search (in Search) / Open PDF via `xdg-open` (in Results) |
| `m` | Find similar papers ("More Like This") |
| `t` | Toggle `score_threshold` filter |
| `f` | Cycle watched-folder filter |
| `r` | Trigger background sync |
| `s` | Open Settings modal |
| `q` / `Esc` | Quit TUI / close modal |

## Configuration & Optional LLM

- **Config:** `~/.config/findpaper/config.toml` · **Data:** `~/.local/share/findpaper/` · **Model cache:** `~/.cache/findpaper/models/`
- Configure LLM anytime via `findpaper config llm` or `s` in the TUI.
- API keys are read from environment variables or `.env` (see [`.env.example`](./.env.example)): `GEMINI_API_KEY` or `OPENROUTER_API_KEY` (Ollama requires no key).

## Documentation & Development

- **Docs (EN):** [Overview](./docs/en/01-project-overview.md) · [Requirements](./docs/en/02-user-requirements.md) · [Architecture](./docs/en/03-architecture-and-tech.md)
- **Docs (VI):** [Tổng quan](./docs/01-project-overview.md) · [Yêu cầu](./docs/02-user-requirements.md) · [Kiến trúc](./docs/03-architecture-and-tech.md)

```bash
uv run pytest -q
uv run ruff check .
```

## License

[MIT](./LICENSE)
