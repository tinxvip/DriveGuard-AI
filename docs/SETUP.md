# Setup
Kiểm tra macOS, kiến trúc, RAM, dung lượng đĩa, Homebrew, Python, Node, npm, Git, VS Code và Codex. Cài công cụ còn thiếu sau khi được duyệt. Nếu cần tạo lại venv chính, dùng `python3.11 -m venv .venv`. Kiểm chứng AI ở POC trước khi khởi tạo frontend.

## Quy trình M01 trên macOS Intel

Repo đã có Git và `.venv`. Dùng `.venv/bin/python` để kiểm tra Python 3.11 x86_64 và tạo venv thử nghiệm bên dưới `.m01/`. Python mặc định trên PATH có thể là phiên bản khác. Giữ `.venv` chính cho cấu hình đã duyệt sau POC.

Chạy từ thư mục gốc repo. Các lệnh tạo môi trường, kiểm tra wheel binary, cài từ PyPI và tái hiện smoke test nằm trong [báo cáo M01](M01_VALIDATION_REPORT.md). Mỗi venv sử dụng đúng một distribution OpenCV. Cần xác minh cả `pip check` lẫn package cung cấp `cv2`. Khóa dependency chính thức sau khi M02 xác nhận inference thực tế.
