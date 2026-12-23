# FindPaper

[English](./README.md) | Tiếng Việt

Công cụ tìm kiếm paper/tài liệu PDF cục bộ song ngữ (**Việt ↔ Anh**) trên **Ubuntu Linux** (**Typer CLI + Textual TUI 2 cột**). Mặc định chạy **100% offline** trên CPU dưới 2 giây, hỗ trợ tùy chọn LLM làm giàu tóm tắt và xếp hạng lại.

![FindPaper TUI 2 cột — Tìm kiếm ngữ nghĩa & Xem trước Metadata](./docs/images/tui-search.svg)

<details>
<summary>Xem thêm ảnh (More Like This &amp; Cài đặt thuần bàn phím)</summary>

![More Like This — Tìm bài tương tự](./docs/images/tui-similar.svg)

![Cửa sổ Settings — Điều khiển 100% bằng bàn phím](./docs/images/tui-settings.svg)

</details>

## Tính năng chính

- **Tìm kiếm lai Offline trên CPU (< 2s):** Khớp tên/tiêu đề tức thì + `SQLite FTS5` (BM25) + `FAISS` (`multilingual-e5-small`) + `ONNX INT8` Cross-Encoder.
- **Trích xuất PDF thông minh (Smart Script):** Dùng PyMuPDF theo tọa độ để khử header/footer lặp, đọc đúng bố cục 2 cột, bỏ qua file mã hóa, scan ảnh hoặc quá số trang.
- **Đồng bộ tăng dần (Incremental Sync):** Quét diff nhanh khi mở, khóa `flock` an toàn và nhận diện đổi tên/di chuyển file qua SHA-256 để giữ nguyên metadata.
- **TUI 2 cột thuần bàn phím:** Lọc tên trực tiếp khi gõ, nhấn `Enter` tìm ngữ nghĩa, xem trước metadata bên phải và mở PDF bằng `xdg-open`.
- **More Like This (`m` / `findpaper similar`):** Tìm nhanh các bài tương tự bằng FAISS từ bài trong kho hoặc file PDF bên ngoài.
- **Optional LLM & Giao diện song ngữ:** Hỗ trợ Gemini, OpenRouter hoặc Ollama cho tóm tắt/rerank; chuyển **Tiếng Anh (`en`)** / **Tiếng Việt (`vi`)** ngay trong `s` hoặc `findpaper config`.

## Cài đặt & Dùng hằng ngày

Yêu cầu **Ubuntu Linux**, **Python 3.11+** và [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/DuyDangCode/FindPaper.git
cd FindPaper
uv sync

# Cài global để gọi lệnh findpaper từ mọi nơi (editable: tự nhận code mới khi git pull)
uv tool install --editable .

# Nếu ~/.local/bin chưa có trong PATH, chạy 1 lần rồi mở lại terminal:
uv tool update-shell
```

Tùy chọn khác:
- **Cài bản cố định:** `uv tool install .` (cập nhật bằng `uv tool install --force .`; gỡ bằng `uv tool uninstall findpaper`).
- **Không tạo thêm venv:** `ln -sf "$PWD/.venv/bin/findpaper" ~/.local/bin/findpaper`

## Bắt đầu nhanh

```bash
findpaper add ~/Documents/Papers
findpaper sync
findpaper                                  # Mở TUI 2 cột
findpaper search "tối ưu bộ nhớ"           # Tìm kiếm lai qua CLI
findpaper similar ~/Downloads/paper.pdf    # Tìm bài tương tự trong kho
```

## Lệnh CLI

| Lệnh | Mô tả |
| :--- | :--- |
| `findpaper` / `findpaper tui [--no-sync]` | Mở TUI 2 cột (mặc định tự sync nền). |
| `findpaper add <dir> [...]` | Đăng ký thư mục PDF gốc (quét đệ quy). |
| `findpaper remove <id\|path>` | Gỡ thư mục khỏi chỉ mục (không xóa PDF trên đĩa). |
| `findpaper folders` / `findpaper status` | Liệt kê thư mục theo dõi / xem thống kê chỉ mục. |
| `findpaper sync [-f <id\|path>] [--no-extract] [--no-index]` | Chạy đồng bộ tăng dần, trích xuất và đánh chỉ mục FAISS. |
| `findpaper search "<query>" [-f <id\|path>] [-k 10] [--no-threshold] [--name-only] [--no-llm]` | Tìm kiếm lai 2 giai đoạn từ terminal. |
| `findpaper similar <id\|name\|pdf> [-f <id\|path>] [-k 10]` | Tìm bài tương tự với bài đã index hoặc file PDF ngoài. |
| `findpaper enrich [-f <id\|path>] [-n <limit>]` | Chạy Pha 2 làm giàu metadata bằng LLM (resumable). |
| `findpaper config show \| llm \| set \| reset \| path` | Xem hoặc sửa cài đặt (`~/.config/findpaper/config.toml`). |

## Phím tắt TUI

Mặc định tắt chuột để thao tác 100% bằng bàn phím:

| Phím | Chức năng |
| :--- | :--- |
| `/` | Nhảy vào ô tìm kiếm |
| `j` / `k` (hoặc `↓` / `↑`) | Di chuyển danh sách kết quả / cuộn khung xem trước |
| `g` / `G` | Nhảy lên đầu / xuống cuối |
| `h` / `l` | Chuyển focus Kết quả / Xem trước (ngoài ô nhập liệu) |
| `Ctrl+H` / `Ctrl+J` / `Ctrl+K` / `Ctrl+L` | Điều hướng focus giữa Search, Results và Preview |
| `Enter` | Tìm ngữ nghĩa (ở ô Search) / Mở PDF bằng `xdg-open` (ở Results) |
| `m` | Tìm bài tương tự ("More Like This") |
| `t` | Bật/tắt lọc theo `score_threshold` |
| `f` | Xoay vòng lọc theo thư mục |
| `r` | Kích hoạt sync nền |
| `s` | Mở cửa sổ Cài đặt (Settings) |
| `q` / `Esc` | Thoát TUI / đóng cửa sổ |

## Cấu hình & Optional LLM

- **Cấu hình:** `~/.config/findpaper/config.toml` · **Dữ liệu:** `~/.local/share/findpaper/` · **Cache model:** `~/.cache/findpaper/models/`
- Thiết lập LLM bất kỳ lúc nào qua `findpaper config llm` hoặc phím `s` trong TUI.
- API key đọc từ biến môi trường hoặc `.env` (xem [`.env.example`](./.env.example)): `GEMINI_API_KEY` hoặc `OPENROUTER_API_KEY` (Ollama không cần key).

## Tài liệu & Phát triển

- **Tài liệu (VI):** [Tổng quan](./docs/01-project-overview.md) · [Yêu cầu](./docs/02-user-requirements.md) · [Kiến trúc](./docs/03-architecture-and-tech.md)
- **Tài liệu (EN):** [Overview](./docs/en/01-project-overview.md) · [Requirements](./docs/en/02-user-requirements.md) · [Architecture](./docs/en/03-architecture-and-tech.md)

```bash
uv run pytest -q
uv run ruff check .
```

## Giấy phép

[MIT](./LICENSE)
