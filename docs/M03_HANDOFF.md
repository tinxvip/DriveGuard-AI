# Bàn giao kỹ thuật M03

M02 đã được Project Reviewer duyệt GO. Tài liệu này là đề xuất triển khai. [Baseline và giới hạn nghiệm thu](M02_POC_REPORT.md#task-0033--nghiệm-thu-cuối-m02)

## Tái sử dụng và refactor

| Thành phần POC | Đề xuất |
|---|---|
| yolo_onnx.py | Giữ kiểm tra shape, dtype và class, letterbox, hồi tọa độ bbox, NMS và ORT CPU. Đưa session và đường dẫn model vào adapter để thay thế trong test. |
| landmarks.py, phone_geometry.py | Giữ landmark pixel, xử lý điểm thiếu, EAR, pose tương đối và quy tắc cầm. Tách hình học thuần khỏi adapter MediaPipe. |
| pipeline.py | Giữ cadence, freshness, bbox rỗng và ưu tiên B02. Tách điều phối detector, logic từng frame và HighGUI. Đưa ngưỡng đã duyệt vào cấu hình có kiểu. |
| camera.py, camera_probe.py | Dùng lại ownership một worker, latest-frame buffer, recovery và probe. Đặt camera ngoài AI Core để runner có thể cấp frame từ fixture. |
| Script POC, benchmark, prepare và equivalence | Giữ trong experiments để tái tạo và kiểm chứng baseline. |

Đề xuất backend/app/ai/ gồm config.py, types.py, detectors/ (ONNX, face, hand), geometry/ (phone, EAR, pose), calibration.py, behaviors.py và pipeline.py. Phần AI Core M03 gồm các module Python thuần. Temporal engine, API và tích hợp dịch vụ thuộc các mốc tương ứng trong TASKS.

## Interfaces và data contracts

- FrameInput gồm sequence, captured_monotonic và pixels_bgr uint8 H×W×3. Frame chỉ truyền trong bộ nhớ. Adapter trả observation có timestamp và sequence nguồn.
- Phone bbox dùng xyxy pixel đã clip theo frame nguồn, class ID và confidence. Landmark dùng pixel của frame nguồn, điểm thiếu có biểu diễn rõ. Pose dùng độ theo thứ tự yaw, pitch, roll. Calibration trả trạng thái và baseline pose theo phiên.
- Phân biệt observation rỗng hợp lệ, thiếu và quá hạn. Giữ TTL 350 ms cho YOLO, 250 ms cho face/hand. YOLO rỗng xóa bbox cũ ngay. B02 cần cùng bbox khớp ở frame YOLO và frame hiện tại.
- evaluate(frame) trả FrameResult với YES, NO hoặc UNKNOWN từng hành vi, reason, tuổi kết quả và metrics nullable. B02 ưu tiên B01. B03 và B04 có thể xảy ra đồng thời. Tính quyết định bằng góc thực, làm tròn ở hiển thị.
- calibrate, reset_calibration và close có hợp đồng vòng đời rõ. Dừng hoặc lỗi khởi tạo giải phóng tài nguyên. Engine tương lai tiêu thụ kết quả từng frame để xét thời gian.

## Runtime và chuyển môi trường

Đã đối chiếu CPython 3.11.18 x86_64 trong .m01/mediapipe. pip check đạt. Distribution cung cấp cv2 duy nhất là opencv-contrib-python.

| Dependency trực tiếp | Phiên bản đã xác minh |
|---|---:|
| onnxruntime | 1.22.1 |
| mediapipe | 0.10.21 |
| opencv-contrib-python | 4.11.0.86 |
| numpy | 1.26.4 |

MediaPipe kéo theo JAX/jaxlib, Matplotlib và sounddevice qua metadata wheel. Các package bắc cầu cần được giữ trong bản cài tái lập. PyTorch, Torchvision, Ultralytics và ONNX dùng trong môi trường export/nghiên cứu. Công cụ môi trường quan sát được là pip 26.2.2 và setuptools 84.2.1.

1. Chuẩn bị bộ ràng buộc phiên bản cho macOS Intel dựa trên danh sách dưới đây. Resolve và cài wheel trong venv thử khi M03 được triển khai.
2. Chạy pip check, kiểm tra cv2, ORT CPU provider, smoke fixture, hồi quy AI Core, probe camera và benchmark cùng baseline. Giữ .m01/mediapipe để đối chiếu.
3. Khi đã đạt kiểm tra và được duyệt, cài cùng bộ phiên bản vào .venv chính. Chạy lại bằng .venv/bin/python và cập nhật lệnh vận hành. Nếu lệch kết quả, quay lại môi trường tham chiếu trong khi chẩn đoán.

### Phiên bản bắc cầu đã quan sát

```text
absl-py==2.5.1
attrs==26.1.0
cffi==2.1.1
coloredlogs==15.0.1
contourpy==1.3.3
cycler==0.12.1
flatbuffers==25.12.19
fonttools==4.69.1
humanfriendly==10.0
jax==0.4.38
jaxlib==0.4.38
kiwisolver==1.5.1
matplotlib==3.11.2
ml_dtypes==0.5.4
mpmath==1.3.0
opt_einsum==3.4.0
packaging==26.4
pillow==13.0.0
protobuf==4.25.9
pycparser==3.12
pyparsing==3.3.3
python-dateutil==4.0.0
scipy==1.17.1
sentencepiece==0.2.2
sounddevice==0.5.6
sympy==1.14.0
tzdata==2026.6
```

## Kiểm thử và rủi ro

- Unit test cho inverse letterbox, class filtering, NMS, EAR với điểm thiếu, pose sign và đúng biên ±20°/±25°, ưu tiên B02 và xóa bbox sau YOLO rỗng. Dùng fixture tại hai độ phân giải và thử trước, tại, sau TTL.
- Dùng detector giả để kiểm tra cadence, UNKNOWN, luồng hiệu chỉnh, đóng tài nguyên và hoán đổi nguồn frame. Giữ smoke model thật và TC01–TC14 để đối chiếu. Theo dõi TC06 chập chờn.
- Kiểm tra độ lặp hiệu chỉnh nhìn thẳng, drift 6–7°, khác biệt do làm tròn UI và trường hợp mất mặt. Đo lại FPS, p95 và freshness theo độ phân giải thực, gồm fallback 1280×720.
- Theo dõi false positive YOLO, ngón cái bị che, chồng lấp tay/phone trong ảnh 2D, quyền camera theo ứng dụng, MediaPipe trên macOS headless và wheel Intel của dependency bắc cầu. F1 và độ chính xác khi lái xe thực tế chưa được xác minh.
