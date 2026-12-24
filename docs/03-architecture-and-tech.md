# 03 — Architecture & Technology Framework

## 1. Kiến trúc tổng thể

```mermaid
flowchart TB
    UI["Terminal UI: Typer CLI + Textual TUI (2 cột)"]
    Core["Core Pipeline: Sync/Diff · Smart Extractor · Hybrid Search · Optional LLM · xdg-open"]
    IR["Local ONNX CPU: multilingual-e5-small + Cross-Encoder INT8"]
    Store["Local Storage (XDG): config.toml · SQLite (WAL + FTS5) · FAISS IndexFlatIP · Model Cache"]
    Ext["Optional LLM (OpenAI-compatible): OpenRouter Free API / Ollama Local"]

    UI --> Core
    Core --> IR
    Core --> Store
    Core -. "Optional (Enrichment & Rerank)" .-> Ext
```

- **Pipeline tìm kiếm:** Nhóm 1 (`file_name`/`title` exact/substring + live Fuzzy `< 10ms` khi đang gõ trên TUI). Khi nhấn `Enter`, gom toàn bộ ứng viên từ `FTS5 BM25` → `Fuzzy Search` (xếp dưới BM25, mở rộng qua `fts5vocab` + khớp mờ metadata ngắn) + `FAISS Dense` → `RRF` Top-50 → full pipeline rerank (`Cross-Encoder ONNX INT8` Top-`rerank_top_k` → *(tùy chọn)* `LLM Rerank` Top-10/15 → lọc `score_threshold`).
- **Khởi động không chặn:** Mở TUI hiển thị ngay trong khi model ONNX nạp vào RAM (~300–600 MB) và auto-sync chạy ở nền.

## 2. Công nghệ & Lý do lựa chọn

| Thành phần | Công nghệ / Framework | Lý do chọn |
| :--- | :--- | :--- |
| **Ngôn ngữ & Đóng gói** | Python 3.11+, `pyproject.toml`, `uv` / `pipx` | Tương thích tự nhiên với hệ sinh thái PDF/ONNX/FAISS; cài đặt gọn 1 lệnh trên Ubuntu. |
| **CLI & TUI** | `Typer` + `Textual` | CLI type-safe gọn nhẹ; TUI hỗ trợ layout 2 cột, worker nền bất đồng bộ và UTF-8 tiếng Việt ổn định. |
| **Trích xuất PDF** | `PyMuPDF` (`fitz`) | Tốc độ C/C++, đọc text theo tọa độ phục vụ xử lý 2 cột, khử header/footer và tách mục paper. |
| **Metadata DB & BM25** | `SQLite` (`WAL mode` + `FTS5`) | Built-in không cần server; `WAL` cho phép background sync ghi song song khi TUI đọc; `FTS5` cung cấp BM25 tốc độ mili-giây. |
| **Fuzzy Search** | `rapidfuzz` (C++ bit-parallel OSA/Levenshtein) + SQLite `fts5vocab` + chuẩn hóa tiếng Việt (`unicode61`, `đ → d`) | Chịu lỗi chính tả & thiếu dấu tiếng Việt dưới 1 ms trên CPU; kết quả Fuzzy xếp dưới BM25 và được đưa chung vào pipeline rerank để lọc nhiễu. |
| **Dense Vector Store** | `FAISS` (`IndexFlatIP`, chuẩn hóa L2) | Gọn nhẹ (~4 MB RAM cho ~2.500 vector từ 200–500 paper), tìm kiếm chính xác mất `< 5ms`, khởi động `< 100ms`. |
| **Model ONNX CPU (Vi ↔ En)** | `intfloat/multilingual-e5-small` (384d) + Cross-Encoder đa ngôn ngữ ONNX INT8 (`jina-reranker-v2-base-multilingual` hoặc `bge-reranker-v2-m3`) | Hỗ trợ chéo ngôn ngữ Vi ↔ En tốt và đủ gọn để đạt `< 2s` trên CPU khi pre-load vào RAM. |
| **Optional LLM Client** | `httpx` (async) + `Pydantic` | Chuẩn OpenAI-compatible (`/v1/chat/completions`) dùng chung cho cả OpenRouter và Ollama; validate chặt JSON đầu ra. |
| **Mở file PDF** | `xdg-open` (detached subprocess) | Dùng trực tiếp trình đọc PDF mặc định của Ubuntu, tách tiến trình để không làm vỡ giao diện TUI. |

## 3. Cấu trúc thư mục dự kiến

```text
FindPaper/
├── AGENTS.md
├── pyproject.toml
├── docs/
│   ├── 01-project-overview.md
│   ├── 02-user-requirements.md
│   └── 03-architecture-and-tech.md
├── src/findpaper/
│   ├── cli.py              # Lệnh CLI (Typer)
│   ├── config.py           # Đọc/validate XDG config.toml
│   ├── db.py               # SQLite (WAL + FTS5)
│   ├── extractor.py        # Smart Script (PyMuPDF)
│   ├── sync.py             # Diff < 50ms & Incremental Sync
│   ├── vector_store.py     # FAISS IndexFlatIP
│   ├── models.py           # Quản lý tải/nạp model ONNX CPU
│   ├── search.py           # Hybrid Retrieval & Cross-Encoder Rerank
│   ├── llm_client.py       # Client OpenAI-compatible + Rate Limiter
│   ├── enricher.py         # Pha 2 LLM Metadata Enrichment (resumable)
│   ├── llm_reranker.py     # Optional LLM Rerank + Fallback
│   ├── tui.py              # Giao diện Textual 2 cột
│   └── opener.py           # Mở PDF bằng xdg-open (detached)
└── tests/
```

**Đường dẫn runtime chuẩn XDG trên Ubuntu:**
- Cấu hình: `~/.config/findpaper/config.toml`
- Dữ liệu: `~/.local/share/findpaper/findpaper.db`, `~/.local/share/findpaper/vectors.faiss`
- Cache model ONNX: `~/.cache/findpaper/models/`

## 4. Thực thể & Quy ước nền tảng

- **Thực thể chính:**
  - `WatchedFolder`: Thư mục gốc chứa PDF được đăng ký quét đệ quy.
  - `Document`: Đại diện 1 file PDF gồm đường dẫn/metadata hệ thống (`mtime`, `file_size`, `content_hash` SHA-256), Metadata từ Smart Script (`title`, `authors`, `year`, `abstract`, `conclusion`, `total_pages`), Metadata từ Optional LLM (`llm_summary`, `keywords`), và trạng thái (`index_status`, `enrichment_status`).
  - `DocumentSection`: Các vùng nội dung trọng tâm thuộc `Document` (`title_meta`, `abstract`, `conclusion`, `middle_filtered`, `llm_enrichment`, `fallback_head`/`fallback_tail`) dùng cho BM25, FAISS và đầu vào LLM.
- **Quy ước nền tảng:**
  - **Giới hạn mặc định:** `max_pages = 30`, `max_file_size_mb = 50` (cấu hình trong `config.toml`); file vượt ngưỡng được đánh dấu `skipped` để không mở lại ở lần sync sau.
  - **Cấu hình Fuzzy Search (`config.toml`):** Mặc định bật (`fuzzy_enabled = true`), cho phép tinh chỉnh độ sâu và ngưỡng khớp gồm: `fuzzy_max_edits` (độ sâu edit distance `1` hoặc `2`, mặc định `1`), `fuzzy_min_score` (ngưỡng điểm khớp mờ `0–100`, mặc định `75`), và `fuzzy_min_term_length` (độ dài từ tối thiểu để mở rộng fuzzy, mặc định `4`).
  - **Tái sử dụng khi đổi tên/di chuyển:** Đối chiếu `content_hash` (SHA-256) với bản ghi vừa mất để cập nhật đường dẫn và giữ nguyên Metadata/LLM Summary cũ.
  - **Đồng bộ sau Pha 2:** Khi LLM enrich xong, tự động cập nhật `DocumentSection` và re-index lại `FTS5` + `FAISS`.
  - **Bảo mật & Đồng thời:** API key chỉ đọc từ biến môi trường (VD: `OPENROUTER_API_KEY`), không lưu cứng vào repo hay config; dùng SQLite `WAL mode`, atomic replace cho `vectors.faiss` và file lock khi sync.
