# 01 — Project Overview

## 1. What is FindPaper?

**FindPaper** is a terminal-first smart PDF search tool (**CLI + 2-column TUI**) built for **Ubuntu Linux** to manage and search 200–500 local research papers and technical PDFs. It combines coordinate-aware extraction (Smart Script), bilingual **Vietnamese ↔ English** hybrid retrieval on local CPU, and optional LLM enrichment/reranking so you can quickly preview synthesized metadata and open the PDF in your system viewer (`xdg-open`).

## 2. Problems Solved

- **Hard-to-remember filenames:** Quickly locate content hidden inside hundreds of cryptic PDF filenames (e.g., `2305.12345.pdf`).
- **Limits of plain text search:** `grep` and filename search cannot capture semantic similarity or cross-lingual queries (e.g., searching in Vietnamese for English papers).
- **PDF noise & slow triage:** Raw text extraction often mixes repeated headers/footers and breaks two-column reading order; users waste time opening files just to see what a paper is about.

## 3. Target Audience

- **Primary:** Personal research workflow on Ubuntu Linux.
- **Secondary:** Clean, XDG-compliant design suitable for open-source distribution to the Linux/Ubuntu community.

## 4. Core Goals

- **Fast local CPU search:** Default offline mode (LLM disabled) targets **< 2 seconds** query latency and works **100% offline**.
- **Bilingual & cross-lingual support:** Supports English and Vietnamese documents and queries (Vi ↔ En).
- **Noise reduction & junk filtering:** Strips repeated headers/footers during indexing and filters irrelevant candidates using `score_threshold`.
- **Flexible optional LLM:** When configured (Gemini / OpenRouter / Ollama), an optional LLM enriches metadata (`Summary` + `Keywords`) from main-body text in the background and optionally reranks top candidates (hard timeout, instant fallback to local Cross-Encoder on error).

## 5. Scope

| In Scope | Out of Scope |
| :--- | :--- |
| 200–500 text-layer PDFs, default limit `≤ 30` pages/file (configurable). | Scanned image PDFs / OCR; long books exceeding `max_pages`. |
| Paper-level search using filename + high-signal sections (`Abstract`, `Conclusion`, Metadata). | Page-level jump-to-page search / full-book parent-child chunking. |
| Languages: English & Vietnamese (including Vi ↔ En cross-lingual search). | Other languages beyond En/Vi. |
| Ubuntu Linux (CPU), terminal UI only (CLI + 2-column TUI). | macOS, Windows, Web UI, Desktop GUI. |
| Optional LLM for background Metadata Enrichment and sequential Reranking. | Free-form RAG chatbot; deep parsing of math formulas, charts, or figures. |
| Opening PDFs via default system viewer (`xdg-open`). | Formal automated Recall/MRR benchmark harness. |
