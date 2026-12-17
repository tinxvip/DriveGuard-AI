# Setup
Kiểm tra macOS, kiến trúc, RAM, dung lượng đĩa, Homebrew, Python, Node, npm, Git, VS Code và Codex. Cài công cụ còn thiếu sau khi được duyệt. Nếu cần tạo lại venv chính, dùng `python3.11 -m venv .venv`. Kiểm chứng AI ở POC trước khi khởi tạo frontend.

## Quy trình M01 trên macOS Intel

Repo đã có Git và `.venv`. Dùng `.venv/bin/python` để kiểm tra Python 3.11 x86_64 và tạo venv thử nghiệm bên dưới `.m01/`. Python mặc định trên PATH có thể là phiên bản khác. Giữ `.venv` chính cho cấu hình đã duyệt sau POC.

Chạy từ thư mục gốc repo. Các lệnh tạo môi trường, kiểm tra wheel binary, cài từ PyPI và tái hiện smoke test nằm trong [báo cáo M01](M01_VALIDATION_REPORT.md). Mỗi venv sử dụng đúng một distribution OpenCV. Cần xác minh cả `pip check` lẫn package cung cấp `cv2`. Khóa dependency chính thức sau khi M02 xác nhận inference thực tế.

## Chạy M02 từ Terminal trên macOS

Từ thư mục gốc repo, dùng venv đã kiểm chứng ở M01. Nếu cần tạo lại model và fixture, chạy các lệnh sau. Chỉ môi trường export cần thêm ONNX.

```sh
.m01/yolo/bin/python -B -m pip install --only-binary=:all: onnx==1.17.0
.m01/yolo/bin/python -B experiments/m02/prepare.py download
YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$PWD/.m01/ultralytics-config" \
  MPLCONFIGDIR="$PWD/.m01/matplotlib-yolo" OMP_NUM_THREADS=2 \
  .m01/yolo/bin/python -B experiments/m02/prepare.py export --size 480
```

Kiểm tra quyền camera và khả năng mở lại bằng `MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe" .m01/mediapipe/bin/python -B experiments/m02/poc.py --probe-camera`. Nếu Terminal xin quyền, dùng hộp thoại macOS hoặc **System Settings → Privacy & Security → Camera**, sau đó chạy lại từ Terminal. Khi chạy POC, nhìn thẳng và nhấn **C** để hiệu chỉnh, nhấn **Q** hoặc **Esc** để thoát.

```sh
MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe" \
  .m01/mediapipe/bin/python -B experiments/m02/poc.py
```

Mặc định dùng YOLO 480, confidence 0,25, ORT 2 threads, YOLO mỗi ba frame, Hand mỗi frame và AVFoundation. Nếu camera mở nhưng chưa trả frame, đóng ứng dụng khác đang dùng camera rồi chạy lại probe.

Xem [kịch bản webcam](TEST_PLAN.md) và [báo cáo M02](M02_POC_REPORT.md) để chạy kiểm thử và benchmark.

## Chẩn đoán TASK 003.1

```sh
export MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe"
.m01/mediapipe/bin/python -B experiments/m02/camera_probe.py --backend both --cycles 5
.m01/mediapipe/bin/python -B experiments/m02/poc.py --yolo-size 320 --confidence 0.25 --debug
.m01/mediapipe/bin/python -B experiments/m02/poc.py --yolo-size 480 --confidence 0.25 --debug
```

`--backend auto` chọn CAP_ANY và probe in backend thực tế. `--yolo-size 640` cần model tĩnh tương ứng. Nếu thiếu file, dùng lệnh export ở trên và thêm `--size 480` hoặc `--size 640`. Probe in thời gian tới frame hợp lệ, kích thước thực và lỗi từng lần thử đọc. Hai attempt khởi tạo cách nhau 250 ms. Khi thử lại sau lỗi đọc, camera cũ được release trước và dùng độ phân giải mặc định của thiết bị. Dừng ứng dụng nếu báo capture worker chưa thoát trước khi chạy phiên mới.


## Kiểm thử lại TASK 003.2

```sh
export MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe"
.m01/mediapipe/bin/python -B experiments/m02/poc.py --debug
for trial in 1 2 3; do
  .m01/mediapipe/bin/python -B experiments/m02/poc.py --warmup 15 --seconds 60 || break
done
```

Thoát phiên debug bằng Q trước khi đo. Trong nhóm **HEAD POSE / EYES**, dòng **Calibrated** có giá trị Pitch vừa đo sau khi nhấn C, dòng **Raw** cho góc trước hiệu chỉnh và dòng **Thresholds** cho ngưỡng. Ghi ba dòng khi kiểm tra cúi/ngẩng.

## Môi trường của baseline đã nghiệm thu

POC tiếp tục dùng .m01/mediapipe với model yolo11n-480.onnx. Giữ môi trường này làm tham chiếu cho đến khi quy trình chuyển sang .venv chính được kiểm chứng và duyệt. [Kế hoạch chuyển môi trường](M03_HANDOFF.md#runtime-và-chuyển-môi-trường)

## Runtime AI TASK 004

Danh sách trực tiếp nằm trong backend/requirements-ai.txt. File backend/requirements-ai.lock.txt khóa runtime AI trên CPython 3.11.18 x86_64, gồm các dependency bắc cầu của wheel MediaPipe và ONNX Runtime. Dùng interpreter của venv và wheel binary khi tái lập.

```sh
.venv/bin/python -m venv .m03-runtime
.m03-runtime/bin/python -m pip install --only-binary=:all: -r backend/requirements-ai.lock.txt
.m03-runtime/bin/python -m pip check
export MPLCONFIGDIR="$PWD/.m03-runtime/matplotlib"
.m03-runtime/bin/python -B -m unittest discover -s backend/tests -v
.m03-runtime/bin/python -B -m backend.tests.smoke_ai_foundation
.m03-runtime/bin/python -B experiments/m02/camera_probe.py --backend avfoundation --cycles 2
.m03-runtime/bin/python -B experiments/m02/poc.py --warmup 15 --seconds 60
```

Smoke cần assets và ảnh công khai chuẩn bị từ M02. Kiểm tra SHA-256 dùng bản 480×480 đã nghiệm thu. Terminal có quyền camera và phiên desktop macOS phục vụ phép đo preview, đồng thời cho phép MediaPipe khởi tạo trên thiết bị Intel. [Kết quả TASK 004](M03_FOUNDATION_REPORT.md)

### Môi trường chính sau TASK 004

.venv chính đã được cài từ lock sau khi runtime thử vượt qua gate. Có thể tái kiểm tra từ thư mục gốc repo bằng các lệnh sau.

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m pip check
.venv/bin/python -B -m unittest discover -s backend/tests -v
.venv/bin/python -B -m backend.tests.smoke_ai_foundation
.venv/bin/python -B experiments/m02/camera_probe.py --backend avfoundation --cycles 2
```

Giữ .m01/mediapipe để đối chiếu kết quả M02.

## Harness AI Core TASK 005

Từ thư mục gốc repo, dùng .venv chính và các model đã chuẩn bị ở M02.

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B experiments/m03/debug_harness.py --debug
```

Nhìn thẳng và nhấn C để hiệu chỉnh. D bật/tắt debug. Q hoặc Esc thoát. Có thể thêm --seconds 15 để lấy mẫu FPS/latency ngắn. Harness dùng camera AVFoundation của M02 và AI Core mới, ảnh webcam chỉ nằm trong bộ nhớ. Nếu cửa sổ hoặc camera bị chặn, chạy từ Terminal có quyền Camera trên desktop macOS.

## Kiểm thử và benchmark M03 — TASK 006

Chạy thủ công từ repository root trên desktop macOS đã cấp quyền camera cho Terminal.

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B experiments/m03/debug_harness.py --debug
```

Sau khi thoát bằng Q, chạy benchmark tuần tự với overlay debug tắt.

```sh
mkdir -p .m03-runtime/acceptance
for run in 1 2 3; do
  .venv/bin/python -B experiments/m03/debug_harness.py --warmup 15 --seconds 60 \
    > ".m03-runtime/acceptance/manual-benchmark-$run.log" 2>&1 || break
done
```

Log chỉ chứa số liệu. Một lượt thoát sớm trả mã khác 0 hoặc completed=false, cần chạy lại lượt đó. Ghi resolution thực tế và recovery khi so sánh. Mỗi thời lượng đo loại bỏ warm-up. Đo processing latency từ capture đến đánh giá trong AI Core. Preview/lần inference được đếm riêng.

## Backend localhost — TASK 012

Từ gốc repo, cài layer API vào `.venv` đã có runtime AI. Dùng lock AI làm constraint và chọn wheel đã kiểm thử trên Python 3.11 macOS Intel.

```sh
.venv/bin/python -B -m pip install --only-binary=:all: \
  -c backend/requirements-ai.lock.txt -r backend/requirements-api.lock.txt
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m backend.app.main
```

Launcher dùng `127.0.0.1:8000` và một Uvicorn worker. Thêm `--audio` vào lệnh launcher để bật âm báo offline. Khi thử camera, dùng Terminal macOS trên desktop đã có quyền Camera. Camera chỉ mở sau yêu cầu Start.

```sh
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS -X POST http://127.0.0.1:8000/api/monitoring/start
curl -fsS http://127.0.0.1:8000/api/monitoring/status
curl -fsS -X POST http://127.0.0.1:8000/api/monitoring/calibrate
curl -fsS 'http://127.0.0.1:8000/api/events?limit=10'
curl -fsS -X POST http://127.0.0.1:8000/api/monitoring/stop
```

Đợi trạng thái `running` và frame sẵn sàng trước khi hiệu chỉnh hoặc mở `http://127.0.0.1:8000/api/video/stream` trên browser. Preview là stream trong bộ nhớ. Dùng Ctrl+C ở Terminal để shutdown.

## Dashboard localhost — TASK 013

Với runtime M05 đã cài, mở hai cửa sổ Terminal từ gốc repo.

```sh
MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib" .venv/bin/python -B -m backend.app.main
```

Thêm `--audio` khi cần bật cảnh báo M04 tại backend. Terminal phải có quyền Camera khi bắt đầu giám sát.

```sh
cd frontend
npm ci
npm run dev
```

Mở `http://127.0.0.1:5173` bằng Chrome hoặc Cốc Cốc, môi trường trình diễn chính thức. Vite proxy các request `/api` tới `127.0.0.1:8000`. Chọn **Bắt đầu giám sát**, đợi camera có hình rồi nhìn thẳng và chọn **Hiệu chỉnh**. Dùng **Dừng giám sát** trước khi kết thúc kiểm thử. Production build tạo `frontend/dist`. Khi phục vụ build, cấu hình cùng origin cho `/api` và SPA fallback cho các đường dẫn dashboard. [Giới hạn trình duyệt và các ca còn mở](M06_ACCEPTANCE_REPORT.md)
