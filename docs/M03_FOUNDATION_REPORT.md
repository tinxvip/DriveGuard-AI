# TASK 004 — AI Core Foundation và runtime

## Phạm vi và audit

Repo bắt đầu sạch trên main tại 28741e0. M02 đã được duyệt và tiếp tục là baseline tham chiếu. README vẫn ghi “Chưa có source code”, phản ánh thời điểm khởi tạo. Báo cáo nghiệm thu M02 là nguồn chính cho code và cấu hình hiện tại. TASK 004 đặt nền cho adapter độc lập. Behavior rules, fusion, integrated AI Core và nghiệm thu M03 sẽ được triển khai trong các task đã định.

## Runtime và asset

Interpreter tham chiếu là Python 3.11.18 x86_64. File requirements-ai.txt khai báo onnxruntime 1.22.1, mediapipe 0.10.21, opencv-contrib-python 4.11.0.86 và numpy 1.26.4. File requirements-ai.lock.txt khớp toàn bộ 31 package runtime trong inventory M02, gồm dependency bắc cầu. Môi trường .m03-runtime đã cài từ wheel PyPI bằng only-binary, freeze trùng lock và pip check đạt. Dùng duy nhất OpenCV contrib. .m01/yolo và .m01/mediapipe là môi trường tham chiếu.

AIConfig giữ model tĩnh FP32 480×480, class 67, confidence 0,25, NMS IoU 0,45 và tối đa 300 detection. ORT CPU intra/inter 2/1. Cadence YOLO/Hand 3/1, EAR 0,20, yaw 25°, pitch 20°, TTL YOLO/face/hand 0,35/0,25/0,25 giây. Model paths resolve từ gốc repo. Script smoke kiểm tra SHA-256 của ba model theo hồ sơ M02.

## Adapter và contract

| Module | Trách nhiệm |
|---|---|
| config.py | Mặc định M02, kiểm tra config, đường dẫn local và hash. |
| types.py | Frame, bbox, observations, metadata validity, EAR, pose và behavior result. |
| phone_detector.py | Session ORT CPU tường minh, kiểm tra metadata, giữ letterbox, RGB, FP32, decode, class 67, NMS và inverse letterbox của M02. |
| face_detector.py | Face Landmarker CPU, landmark pixel và transformation matrix nguyên bản để TASK 005 xử lý. |
| hand_detector.py | Hand Landmarker CPU, tối đa hai tay, landmark pixel với NaN cho điểm thiếu và handedness nếu có. |
| _landmarker.py | Chuẩn bị RGB, clock VIDEO và đóng MediaPipe task. |

Frame BGR uint8 H×W×3 thuộc caller, không serialize hoặc ghi xuống đĩa. Sequence và timestamp monotonic gắn với frame nguồn. MediaPipe VIDEO dùng max(ms hiện tại, ms trước + 1) theo M02; giá trị đã điều chỉnh không thay timestamp nguồn. Bbox xyxy dùng pixel đã clip trong ảnh nguồn. Observe VALID với tuple rỗng khác INVALID input, FAILED inference và STALE theo TTL. Giá trị EAR/pose thiếu dùng None. BehaviorResult chỉ chứa enum signal, identifier, reason và metrics nullable; landmark thô/ảnh thuộc hợp đồng nội bộ.

Adapter có constructor tường minh và hỗ trợ context manager. MediaPipe được close đúng một lần. ORT bỏ tham chiếu session do adapter sở hữu. Lỗi metadata khi khởi tạo cũng giải phóng session. Khởi tạo marker CPU có thể phụ thuộc desktop OpenGL trên macOS Intel đã thấy ở M02.

## Kiểm chứng thực thi

Unittest trong runtime thử đạt **10/10**. Test dùng session/task giả để kiểm tra defaults, input, asset SHA sai, bbox inverse letterbox, lọc class, clock trùng mili giây, kết quả rỗng, lỗi, metadata model và close. Smoke dùng ba ảnh công khai, asset SHA khớp và provider CPU. So sánh 13 lần mỗi detector với M02 cho sai lệch quan sát được bằng 0 ở bbox, confidence, landmark mặt/tay và phép quay mặt. Face adapter cung cấp ma trận gốc. Đối chiếu phép quay dùng cùng phép trích rotation của M02 trên ma trận đó. Tolerance là 0,001 pixel cho bbox/landmark và 0,00001 cho confidence/rotation.

### Benchmark xác minh runtime thử

Probe AVFoundation **2/2**, một lượt 640×480, một lượt recovery 1280×720. Benchmark dùng POC M02 với debug tắt, warm-up 15 giây và đo 60 giây mỗi lượt. Đây là xác minh runtime mới trên POC, benchmark tích hợp AI Core M03 thuộc TASK 006.

| Lượt | Camera thực | Preview FPS | YOLO / Face / Hand FPS | Processing p50 / p95 (ms) | Tuổi p95 YOLO / Face / Hand (ms) |
|---:|---|---:|---|---|---|
| 1 | 1280×720 | 14.14 | 4.71 / 14.14 / 14.14 | 56.39 / 114.20 | 238.36 / 114.20 / 114.20 |
| 2 | 1280×720 | 13.00 | 4.34 / 13.00 / 13.00 | 60.06 / 123.17 | 268.91 / 123.17 / 123.17 |
| 3 | 640×480 | 17.17 | 5.73 / 17.17 / 17.17 | 52.00 / 109.19 | 202.64 / 109.19 / 109.19 |

Gate migration đạt cả ba lượt. Sàn 10 FPS và p95 dưới 500 ms. Hai lượt fallback 1280×720 dưới mục tiêu 15 FPS. Smoke detector chạy trong lúc lượt preview thứ hai đang diễn ra. Dùng lượt smoke tách riêng trên .venv chính cho số liệu độ trễ adapter.

### Migration .venv chính

Sau khi gate đạt, kiểm tra lại interpreter .venv/bin/python là 3.11.18 x86_64 rồi cài wheel từ cùng lock. Inventory trước cài chỉ có pip 26.2.2 và setuptools 84.2.1. Inventory sau có hai tool ban đầu và 31 package AI. Freeze runtime khớp lock, pip check đạt. Inventory gốc nằm trong .m03-runtime/main-before.txt và main-after.txt.

Trong .venv chính, unittest đạt **10/10**, smoke model thật đạt lại trên cả ba detector, sai lệch quan sát đều bằng 0 trên fixture. Camera probe **2/2**, 640×480 và một lượt recovery 1280×720. Sau close, adapter trả FAILED theo contract. Mock xác minh đóng task/session một lần và giải phóng khi metadata sai.

### Đo riêng adapter trên .venv

| Adapter | Khởi tạo (ms) | Adapter p50 / p95 (ms) | M02 cùng runtime p50 / p95 (ms) |
|---|---:|---|---|
| Phone | 108,9 | 35,92 / 43,16 | 38,08 / 55,14 |
| Face | 147,9 | 14,89 / 18,23 | 14,21 / 16,37 |
| Hand | 53,9 | 28,57 / 32,63 | 28,13 / 30,41 |

Mỗi detector đo 12 mẫu sau mẫu đầu, cùng ảnh và phiên model đã load. Peak RSS khoảng 451 MiB cho tiến trình chứa cả adapter và các model M02 tham chiếu. Đây là phép đo nhỏ tại máy, gồm Python và các session đối chiếu. Face/Hand có p95 cao hơn nhẹ trên lượt này. Benchmark tích hợp và đánh giá dưới tải thực thuộc TASK 006.

## Kết luận và rủi ro

TASK 004 đã hoàn thành phạm vi kỹ thuật. Đề xuất **GO for TASK 005 sau khi Project Reviewer duyệt**. POC M02 khớp Git baseline 28741e0. M03 vẫn mở.

MediaPipe có thể cần desktop OpenGL dù delegate là CPU. Camera phụ thuộc quyền macOS và có thể quay về 1280×720. Lock đã xác minh trên macOS Intel, Python 3.11.18. Model export lại có thể đổi SHA vì metadata dù giữ tham số. Cần dùng đúng bản đã nghiệm thu hoặc review lại checksum. Chưa có kết luận F1 hay hiệu năng AI Core tích hợp.
