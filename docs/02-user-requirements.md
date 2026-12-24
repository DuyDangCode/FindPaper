# 02 — User Requirements

## 1. Danh sách tính năng chính

| Ưu tiên | Tính năng | Mục đích | Phạm vi ngắn |
| :---: | :--- | :--- | :--- |
| **P0** | **Quản lý thư mục PDF** | Đăng ký kho tài liệu cần tìm. | Thêm/xóa/liệt kê 1 hoặc nhiều thư mục gốc (quét đệ quy thư mục con), xem thống kê chỉ mục qua CLI (`add`, `remove`, `folders`, `status`). |
| **P0** | **Incremental Sync & Auto-Sync ngầm** | Giữ chỉ mục luôn khớp ổ đĩa mà không làm đơ ứng dụng. | Chạy `sync` thủ công hoặc tự quét diff `< 50ms` khi mở TUI: dọn file đã xóa ngay, index file mới/sửa ở nền; nhận diện file đổi tên/di chuyển để tái sử dụng Metadata cũ. |
| **P0** | **Smart Script Extraction** | Trích xuất nội dung sạch mà không cần phụ thuộc LLM. | Dùng PyMuPDF theo tọa độ khử header/footer lặp, đọc đúng layout 2 cột, bỏ qua file lỗi/mật khẩu/scan/`> 30` trang; bóc Metadata cơ bản (`Title`, `Authors`, `Year`, `Pages`, `Path`) và vùng quan trọng (`Abstract`, `Conclusion`, phần giữa đã bỏ `References`/`Appendix`; có fallback đầu/cuối). |
| **P0** | **Tìm kiếm lai 2 giai đoạn (Tên → Nội dung)** | Vừa tìm nhanh theo tên, vừa tìm chính xác theo ngữ nghĩa Vi ↔ En và chịu lỗi gõ sai. | Ưu tiên khớp tên file/tiêu đề lên đầu (hỗ trợ Fuzzy Search mặc định bật, cấu hình được độ sâu); khi nhấn `Enter` chạy BM25 + Fuzzy (xếp dưới BM25) + Dense Vector → gom toàn bộ ứng viên (Top-50) vào full pipeline Cross-Encoder ONNX CPU → lọc theo `score_threshold` (có chế độ bỏ ngưỡng `--no-threshold` và lọc theo thư mục). |
| **P0** | **TUI 2 cột & Mở PDF mặc định** | Tra cứu nhanh, xem tổng quan Metadata và mở ngay tài liệu. | Cột trái: ô search (gõ lọc tên/tiêu đề tức thì có hỗ trợ Fuzzy, nhấn `Enter` gom toàn bộ ứng viên chạy full pipeline tìm kiếm ngữ nghĩa + rerank) + danh sách file khớp; cột phải: chỉ hiển thị Metadata của file đang chọn (không hiện số trang khớp); nhấn `Enter` mở file qua `xdg-open` và giữ TUI mở. |
| **P1** | **Optional LLM Metadata Enrichment** | Làm giàu Metadata tóm tắt phương pháp & từ khóa từ nội dung giữa. | Pha 2 chạy nền qua OpenRouter free API (có rate-limit & hàng đợi resumable) hoặc Ollama local; bổ sung `Summary` + `Keywords` và tự cập nhật lại chỉ mục. Tắt LLM hệ thống vẫn chạy bình thường. |
| **P1** | **Optional LLM Reranking** | Nâng chất lượng xếp hạng khi người dùng có cấu hình LLM. | Nối tiếp tự động sau Cross-Encoder trên Top-10/15 ứng viên gọn; timeout cứng `4s` và fallback tức thì về kết quả Cross-Encoder khi lỗi/429. |

## 2. Luồng sử dụng chính

1. **Thiết lập & Đồng bộ:**
   - Người dùng đăng ký thư mục PDF (`findpaper add <dir>`) và tùy chọn cấu hình LLM trong file config.
   - Chạy `findpaper sync` hoặc mở thẳng `findpaper` (TUI tự quét diff ngầm): Pha 1 trích xuất & đánh chỉ mục 100% local để tìm được ngay; Pha 2 (nếu bật LLM) chạy nền bổ sung Metadata dần theo hàng đợi resumable và tự re-index.
2. **Tìm kiếm, Preview & Mở file:**
   - Mở TUI (`findpaper`) hoặc dùng CLI (`findpaper search "<query>"`).
   - Trên TUI, gõ từ khóa để lọc tức thì theo tên file/tiêu đề (hỗ trợ Fuzzy Search); nhấn `Enter` gom toàn bộ ứng viên (BM25, Fuzzy, Dense) chạy full pipeline rerank; duyệt danh sách cột trái để xem Metadata tổng hợp bên phải.
   - Nhấn `Enter` trên file đang chọn để mở bằng trình đọc PDF mặc định của Ubuntu (`xdg-open`), giữ TUI mở để tiếp tục tra cứu (`q`/`Esc` để thoát).
3. **Xử lý ngoại lệ mức cao:**
   - PDF lỗi, mã hóa, scan không text, hoặc vượt giới hạn trang/dung lượng (`> 30` trang mặc định): tự bỏ qua không làm dừng batch.
   - Không có kết quả vượt `score_threshold`: báo rõ không tìm thấy và cho phép bật chế độ bỏ ngưỡng để xem Top-K cao nhất.
   - LLM mất mạng / hết quota (HTTP 429) / timeout: giữ file trong hàng đợi enrich cho phiên sau; lúc tìm kiếm tự fallback tức thì về Cross-Encoder local.
   - File bị xóa giữa phiên đang mở TUI: báo lỗi file không tồn tại và gợi ý chạy `sync`.

## 3. Ràng buộc & Tiêu chí nghiệm thu mức cao

- **Tốc độ:** Tìm kiếm local đạt **< 2 giây** trên CPU (kho 200–500 file); chế độ có LLM rerank đạt **2–5 giây** (timeout cứng `4s`).
- **Độc lập với LLM:** Khi tắt LLM (`provider = "none"`), toàn bộ luồng index, preview Metadata cơ bản và tìm kiếm hoạt động **100% offline**.
- **Độ liên quan & Song ngữ:** Query tiếng Việt tìm đúng paper tiếng Anh liên quan và ngược lại; query không liên quan bị lọc rác bởi `score_threshold`.
- **[OPEN QUESTION]** Tinh chỉnh thực nghiệm giá trị tối ưu cho `score_threshold` (khởi điểm `0.35`) và `rerank_top_k` (khởi điểm `30`) trên kho paper thực tế khi triển khai.
