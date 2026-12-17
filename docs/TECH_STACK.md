# Stack dự kiến
Python 3.11 x86_64 và venv. TASK 011 dùng `sqlite3` của Python để lưu lịch sử. TASK 012 dùng FastAPI 0.168.2, Uvicorn 0.58.0 và Pydantic 2.14.4. `backend/requirements-api.lock.txt` khóa layer API riêng, `backend/requirements-api-test.lock.txt` bổ sung HTTPX cho test. AI giữ YOLO11n ONNX với ONNX Runtime CPU, OpenCV contrib, NumPy và MediaPipe Tasks. React/TypeScript/Vite và Node thuộc M06. Git, VS Code, Codex. Colab tùy chọn. PyTorch, Torchvision và Ultralytics dùng trong môi trường export hoặc nghiên cứu riêng. Kiểm tra giấy phép model/thư viện trước khi phân phối.

## Kết quả kiểm tra đóng gói M01

Hai nhóm ứng viên được thử độc lập. Ultralytics 8.3.40 yêu cầu `opencv-python`, còn MediaPipe 0.10.21 yêu cầu `opencv-contrib-python`. Hai gói cùng cung cấp `cv2`. Trình cài đặt kiểm tra tên distribution và có thể chọn cả hai. Do đó, quy trình duyệt runtime kiểm tra riêng quyền sở hữu `cv2`.

M02 đã duyệt runtime thử gồm ONNX Runtime 1.22.1, MediaPipe Tasks 0.10.21, OpenCV contrib 4.11.0.86 và NumPy 1.26.4 trên Python 3.11.18 x86_64. Môi trường tích hợp là `.m01/mediapipe`, còn `.m01/yolo` dùng để export và kiểm chứng tương đương. Xem [báo cáo M01](M01_VALIDATION_REPORT.md) và [kết quả M02](M02_POC_REPORT.md).

## Baseline POC TASK 003.2

POC mặc định dùng YOLO11n ONNX 480×480, confidence 0,25, ORT CPU 2 threads, YOLO mỗi ba frame, Hand mỗi frame và AVFoundation. Camera giữ cơ chế khởi tạo lại với độ phân giải gốc khi cần. EAR 0,20, yaw 25°, pitch 20°. Xem [nguồn model](M02_MODEL_SOURCES.md) và [hướng dẫn chạy](SETUP.md).

## Nghiệm thu và runtime bàn giao

Baseline POC ở trên đã được duyệt tại TASK 003.3. Python 3.11.18 x86_64 và phiên bản runtime trực tiếp, bắc cầu đã được đối chiếu trong môi trường .m01/mediapipe. Việc chuyển sang .venv chính thuộc kế hoạch M03. [Phiên bản thực tế và quy trình chuyển môi trường](M03_HANDOFF.md#runtime-và-chuyển-môi-trường)

## Khóa runtime AI TASK 004

backend/requirements-ai.txt giữ bốn dependency trực tiếp đã được duyệt. backend/requirements-ai.lock.txt được tạo từ inventory M02 và bao gồm toàn bộ package runtime bắc cầu đã kiểm chứng bằng wheel x86_64 hoặc universal2. Runtime chỉ dùng OpenCV contrib làm nhà cung cấp cv2. PyTorch, Torchvision, Ultralytics và ONNX exporter thuộc môi trường nghiên cứu/export riêng. [Báo cáo TASK 004](M03_FOUNDATION_REPORT.md)
