# 01 — Project Overview

## 1. Dự án là gì?

**FindPaper** là công cụ tìm kiếm thông minh trên terminal (**CLI + TUI 2 cột**) chạy trên **Ubuntu** cho kho 200–500 paper/tài liệu PDF cục bộ. Hệ thống kết hợp trích xuất vùng quan trọng (Smart Script), truy xuất lai song ngữ **Việt ↔ Anh** trên CPU local và tùy chọn LLM để xem nhanh Metadata tổng hợp rồi mở ngay file bằng trình đọc PDF mặc định của máy (`xdg-open`).

## 2. Bài toán giải quyết

- **Không nhớ bài báo nào:** Khó nhớ nội dung cần tra cứu nằm trong file nào giữa hàng trăm PDF có tên khó nhớ (VD: `2305.12345.pdf`).
- **Tìm kiếm chuỗi thường hạn chế:** `grep` hay tìm theo tên file không hiểu ngữ nghĩa tương đồng và không hỗ trợ tìm chéo ngôn ngữ (VD: gõ query tiếng Việt tìm paper tiếng Anh).
- **Nhiễu PDF & thiếu tổng quan nhanh:** Văn bản trích xuất dễ lẫn header/footer lặp lại; người dùng phải mở từng file lên đọc mới biết bài nói về phương pháp gì.

## 3. Đối tượng sử dụng

- **Chính:** Cá nhân sử dụng trên máy Ubuntu.
- **Mở rộng:** Thiết kế sạch sẽ, chuẩn cấu hình Linux để có thể phát hành **open-source** cho cộng đồng Ubuntu/Linux.

## 4. Mục tiêu cốt lõi

- **Tìm kiếm local nhanh trên CPU:** Chế độ mặc định (không dùng LLM) đạt độ trễ **< 2 giây**, hoạt động **100% offline**.
- **Hỗ trợ song ngữ & chéo ngôn ngữ:** Hỗ trợ tài liệu và câu truy vấn tiếng Việt và tiếng Anh (Vi ↔ En).
- **Khử nhiễu & chống kết quả rác:** Loại header/footer lặp khi đánh chỉ mục và lọc kết quả không liên quan qua `score_threshold`.
- **Optional LLM linh hoạt:** Khi cấu hình (OpenRouter free / Ollama), LLM bổ sung tóm tắt/từ khóa từ nội dung giữa vào Metadata và tùy chọn làm bước rerank tinh chỉnh (chấp nhận 2–5s, fallback tức thì về local khi lỗi).

## 5. Phạm vi (Scope)

| Trong phạm vi MVP (In Scope) | Ngoài phạm vi MVP (Out of Scope) |
| :--- | :--- |
| Kho 200–500 file PDF có text layer, mặc định giới hạn `≤ 30` trang/file (cấu hình được). | PDF dạng ảnh scan / OCR; sách hoặc tài liệu dài quá ngưỡng `max_pages`. |
| Tìm kiếm cấp độ bài báo theo tên file + vùng quan trọng (`Abstract`, `Conclusion`, Metadata). | Tìm kiếm chi tiết từng trang & nhảy thẳng đúng trang (Parent-Child Chunking toàn trang). |
| Ngôn ngữ: Tiếng Việt & Tiếng Anh (bao gồm Vi ↔ En). | Các ngôn ngữ khác ngoài Vi/En. |
| Nền tảng Ubuntu Linux (CPU), giao diện chỉ terminal (CLI + TUI 2 cột). | macOS, Windows, Web UI, Desktop GUI. |
| Optional LLM cho làm giàu Metadata chạy nền và Rerank nối tiếp. | Chatbot hỏi-đáp RAG tự do; phân tích sâu công thức toán/biểu đồ/hình ảnh. |
| Mở file bằng trình đọc PDF mặc định của Ubuntu (`xdg-open`). | Bộ benchmark đánh giá Recall/MRR tự động chính thức. |
