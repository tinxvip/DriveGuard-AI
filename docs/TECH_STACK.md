# Stack dự kiến
Python 3.11 x86_64, venv, FastAPI/Uvicorn/Pydantic/SQLAlchemy/SQLite; OpenCV, NumPy, Ultralytics YOLO11n, PyTorch CPU, MediaPipe. React/TypeScript/Vite/Tailwind/shadcn/ui/Recharts/Lucide React; Node 22 LTS (bản tương thích Vite). Git, VS Code, Codex. Colab tùy chọn. Phiên bản dependency chưa khóa: kiểm tra wheel Intel và import/inference thật trước, sau đó lưu requirements và npm lockfile. Không cài torch mới nhất một cách mù quáng; nếu thiếu wheel tương thích, đánh giá ONNX fallback. Kiểm tra giấy phép model/thư viện trước khi phân phối.

## Kết quả kiểm tra đóng gói M01

Hai nhóm ứng viên được thử độc lập. Ultralytics 8.3.40 yêu cầu `opencv-python`, còn MediaPipe 0.10.21 yêu cầu `opencv-contrib-python`. Hai gói cùng cung cấp `cv2`. Trình cài đặt kiểm tra tên distribution và có thể chọn cả hai. Do đó, quy trình duyệt runtime kiểm tra riêng quyền sở hữu `cv2`.

Ứng viên trình duyệt cho M02 là YOLO11n dạng ONNX chạy trên ONNX Runtime CPU 1.22.1, MediaPipe Tasks 0.10.21 và OpenCV contrib 4.11.0.86 trong cùng môi trường. Kiểm tra inference và hiệu năng trên máy đích sau khi M02 được duyệt. Xem [báo cáo M01](M01_VALIDATION_REPORT.md) để biết các phiên bản ứng viên và kết quả thực thi.
