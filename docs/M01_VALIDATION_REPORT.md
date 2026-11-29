# M01 — Kiểm chứng dependency trên macOS Intel

Ngày 29/11/2026. Môi trường kiểm tra dùng macOS 15.7.4 (24G517), CPython 3.11.18 x86_64 và pip 26.2.2. Git bắt đầu ở `main`, commit `9612a51`, working tree sạch. `.venv` chính có pip 26.2.2 và setuptools 84.2.1 trước và sau thử nghiệm.

## Ma trận dependency

| Package | .m01/yolo | .m01/mediapipe |
|---|---|---|
| NumPy | 1.26.4 | 1.26.4 |
| OpenCV | opencv-python 4.11.0.86 | opencv-contrib-python 4.11.0.86 |
| PyTorch | 2.2.2 | — |
| Torchvision | 0.17.2 | — |
| Ultralytics | 8.3.40 | — |
| MediaPipe | — | 0.10.21 |
| JAX / jaxlib | — | 0.4.38 / 0.4.38 |
| ONNX Runtime | — | 1.22.1 |
| SciPy | 1.17.1 | 1.17.1 |
| Protobuf | — | 4.25.9 |

Hai lần giải dependency với `--dry-run --only-binary=:all:` và hai lần cài wheel đều PASS. Pip chọn wheel Intel cho Torch, Torchvision, NumPy, MediaPipe và jaxlib, wheel `abi3` Intel cho OpenCV và wheel `universal2` cho ONNX Runtime. Các phiên bản là ứng viên M01. Dependency bắc cầu do resolver chọn từ PyPI tại thời điểm thử. Hai bản ghi `pip freeze` nằm trong `.m01/yolo-installed.txt` và `.m01/mediapipe-installed.txt` để tái hiện đúng phiên bản trên máy này.

## Lệnh tái hiện

Chạy trong thư mục gốc repo. Cần truy cập PyPI để kiểm tra resolver và cài wheel.

```sh
git --no-optional-locks status --short --branch
sw_vers
.venv/bin/python -B -c 'import sys, platform; print(sys.version, platform.machine())'
.venv/bin/python -B -m pip --no-cache-dir --disable-pip-version-check list

.venv/bin/python -m venv .m01/yolo
.venv/bin/python -m venv .m01/mediapipe
.m01/yolo/bin/python -B -m pip --no-cache-dir --disable-pip-version-check debug --verbose

pip_m01() {
  interpreter="$1"
  shift
  "$interpreter" -B -m pip --no-cache-dir --disable-pip-version-check "$@"
}

# Kiểm tra resolver trước, sau đó cài từ cùng nguồn.
for mode in validate install; do
  set --
  if [ "$mode" = validate ]; then set -- --dry-run; fi
  pip_m01 .m01/yolo/bin/python install "$@" --only-binary=:all: \
    --index-url https://pypi.org/simple torch==2.2.2 torchvision==0.17.2 \
    ultralytics==8.3.40 numpy==1.26.4 opencv-python==4.11.0.86 || break
done

for mode in validate install; do
  set --
  if [ "$mode" = validate ]; then set -- --dry-run; fi
  pip_m01 .m01/mediapipe/bin/python install "$@" --only-binary=:all: \
    --index-url https://pypi.org/simple mediapipe==0.10.21 numpy==1.26.4 \
    opencv-contrib-python==4.11.0.86 jax==0.4.38 jaxlib==0.4.38 \
    onnxruntime==1.22.1 || break
done

mkdir -p .m01/ultralytics-config
YOLO_CONFIG_DIR="$PWD/.m01/ultralytics-config" \
  MPLCONFIGDIR="$PWD/.m01/matplotlib-yolo" \
  .m01/yolo/bin/python -B experiments/m01/smoke.py yolo
MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe" \
  .m01/mediapipe/bin/python -B experiments/m01/smoke.py mediapipe
pip_m01 .m01/yolo/bin/python check
pip_m01 .m01/mediapipe/bin/python check
pip_m01 .m01/yolo/bin/python freeze > .m01/yolo-installed.txt
pip_m01 .m01/mediapipe/bin/python freeze > .m01/mediapipe-installed.txt

.m01/yolo/bin/python -B -c 'from importlib.metadata import requires; print([r for r in requires("ultralytics") if r.startswith("opencv")])'
.m01/mediapipe/bin/python -B -c 'from importlib.metadata import requires; print([r for r in requires("mediapipe") if r.startswith("opencv")])'
```

## Kết quả thực thi

| Kiểm tra | .m01/yolo | .m01/mediapipe |
|---|---|---|
| Import NumPy và OpenCV | PASS | PASS |
| Import Torch, Torchvision và Ultralytics | PASS | — |
| NumPy → Tensor CPU → NumPy | PASS | — |
| Torchvision NMS CPU | PASS, giữ bbox 0 và 2 | — |
| Import MediaPipe | — | PASS |
| API Tasks Face/Hand Landmarker | — | PASS, kiểm tra API công khai |
| Import ONNX Runtime và kiểm tra CPU provider | — | PASS, có `CPUExecutionProvider` |
| Một distribution cung cấp `cv2` | PASS, `opencv-python` | PASS, `opencv-contrib-python` |
| `pip check` | PASS | PASS |

Hai lần `pip check` trả `No broken requirements found`. Dấu — chỉ phép thử ngoài nhóm.

## Lỗi và giới hạn tích hợp

- Lần resolver đầu tiên trong sandbox báo `No matching distribution found for torch==2.2.2`. `curl -IsS https://pypi.org/simple/torch/` trả lỗi DNS `Could not resolve host: pypi.org`. Sau khi chạy lệnh với quyền mạng, resolver chọn đúng wheel Intel và cài thành công.
- Fontconfig báo `No writable cache directories` khi Matplotlib dựng cache lần đầu trong sandbox. Cả hai smoke test tiếp tục và đạt. Cache Matplotlib và cấu hình Ultralytics được hướng vào `.m01/`.
- Metadata wheel đã cài khai báo `opencv-python>=4.6.0` cho Ultralytics và `opencv-contrib-python` cho MediaPipe. Cài chuẩn cả hai package trong một venv sẽ yêu cầu hai distribution cùng cung cấp `cv2`. Cấu hình đó vi phạm điều kiện một distribution OpenCV. Kết luận dựa trên metadata thực tế, hai venv đã cài và kiểm tra nhà cung cấp `cv2`. Không cài hai distribution cùng nhau để thử.
- M01 chỉ kiểm tra wheel, API và native ops. Chưa mở webcam, tải model riêng, chạy inference hoặc đo hiệu năng.

## Đề xuất trình duyệt M02

Thử YOLO11n ONNX với `CPUExecutionProvider`, MediaPipe Face/Hand Landmarker và OpenCV contrib trong venv ứng viên `.m01/mediapipe`. Sau phê duyệt, xác nhận nguồn model và tính tương đương đầu ra YOLO, rồi đo webcam, inference, tuổi kết quả và hiệu năng ghép. Cấu hình chính thức và dependency lock chỉ chốt sau review M02.


## Nghiệm thu M01

PASS. Python đúng phiên bản và kiến trúc, hai môi trường wheel có lệnh tái hiện, toàn bộ smoke test đã chạy, hai lần `pip check` đạt và mỗi môi trường có đúng một OpenCV. Phương án ONNX Runtime + MediaPipe đã được kiểm chứng ở cấp dependency, import và CPU provider. `.venv` chính tiếp tục có hai tool package ban đầu và `pip check` đạt. M02 cần phê duyệt riêng để xác nhận inference và hiệu năng trước khi khóa dependency.
