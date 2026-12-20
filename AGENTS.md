# AGENTS.md — FindPaper

Công cụ tìm kiếm thông minh kho paper/tài liệu PDF cục bộ trên Ubuntu (CLI + TUI 2 cột, Hybrid Search Vi ↔ En trên CPU local + Optional LLM).

## Tài liệu nền tảng (Bắt buộc đọc trước khi triển khai)

- [docs/01-project-overview.md](./docs/01-project-overview.md) — Tổng quan dự án, bài toán, mục tiêu và phạm vi (In/Out of Scope).
- [docs/02-user-requirements.md](./docs/02-user-requirements.md) — Danh sách tính năng theo ưu tiên, luồng sử dụng chính và tiêu chí nghiệm thu mức cao.
- [docs/03-architecture-and-tech.md](./docs/03-architecture-and-tech.md) — Kiến trúc tổng thể, tech stack, cấu trúc thư mục và các thực thể/quy ước nền tảng.

## Quy trình làm việc

1. Đọc 3 tài liệu trong `docs/` làm nguồn chân lý tổng thể trước khi viết mã.
2. Khi bắt đầu triển khai từng tính năng cụ thể, dùng **`/plan`** để thiết kế chi tiết (UI/phím tắt, schema SQLite, payload API/LLM, test cases) rồi mới thực thi.
3. Giữ nguyên các quy ước nền tảng: Python 3.11+, chuẩn thư mục XDG trên Ubuntu, tuyệt đối không hardcode/commit secret hay đọc/sửa file `.env*`.

## Lệnh Build & Test

*(Repo hiện mới có tài liệu thiết kế, chưa khởi tạo mã nguồn. Sau khi khởi tạo `pyproject.toml` với `uv`, cập nhật các lệnh thực tế tại đây:)*

- Chạy test: `uv run pytest`
- Kiểm tra lint/format: `uv run ruff check .`
- Chạy ứng dụng: `uv run findpaper`
