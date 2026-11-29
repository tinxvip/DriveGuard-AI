# M02 — AI Proof of Concept

**Trạng thái cuối: COMPLETED WITH KNOWN LIMITATIONS.** Project Reviewer chấp thuận M02 ở phạm vi Proof of Concept, quyết định **GO for M03**. Kết quả cuối có 13/14 kịch bản PASS, 1 INTERMITTENT và 0 FAIL. Xem mục nghiệm thu cuối bên dưới.

## Môi trường và model

MacBook Intel Core i5-8257U, macOS 15.7.4, CPython 3.11.18 x86_64. Môi trường tích hợp `.m01/mediapipe` dùng ONNX Runtime 1.22.1, MediaPipe 0.10.21, OpenCV contrib 4.11.0.86 và NumPy 1.26.4. `.m01/yolo` dùng Torch 2.2.2 và Ultralytics 8.3.40, bổ sung ONNX 1.17.0 để export. `pip check` đạt ở hai môi trường. `.venv` chính giữ pip và setuptools ban đầu.

ONNX checker xác nhận input `images` FP32 `[1,3,320,320]`, output `output0` FP32 `[1,84,2100]`, opset 17 và graph không nhúng NMS. Metadata `task=detect`, stride 32, 80 tên lớp COCO, `67=cell phone`. Layout học được từ model có 4 kênh bbox `cx,cy,w,h`, sau đó là điểm của 80 lớp. [Nguồn model, giấy phép, hash và tham số export](M02_MODEL_SOURCES.md)

## Đối chiếu PyTorch và ONNX

Cùng tensor đầu vào, FP32 CPU, confidence 0,25, NMS IoU 0,45. Tiền xử lý letterbox đã so sánh chính xác với Ultralytics trên các ảnh thử. Điều kiện là số bbox và class ID khớp, IoU mỗi bbox ≥0,99, sai lệch confidence ≤0,0001. So sánh thêm raw tensor trước NMS.

| Ảnh | Bbox khớp | Điện thoại | IoU thấp nhất | Sai lệch confidence lớn nhất |
|---|---:|---:|---:|---:|
| COCO 1296 | 4 | 1 | 0,9999984 | 0,00000036 |
| COCO 343706 | 1 | 0 | 1,0000000 | 0,00000197 |
| Bus | 5 | 0 | 0,9999973 | 0,00000036 |

Sai lệch tọa độ raw lớn nhất 0,001892 pixel trên input 320. Sai lệch điểm raw lớn nhất 0,00000747. Đối chiếu **PASS** trên ba ảnh. COCO 343706 có nhãn điện thoại nhưng cả hai runtime bỏ sót ở cấu hình so sánh, nên bổ sung COCO 1296 làm ca dương. Lần đối chiếu đầu phát hiện baseline NMS biến đổi tensor tại chỗ; phép đo trên dùng `in_place=False` để giữ nguyên raw output.

```sh
YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$PWD/.m01/ultralytics-config" \
  MPLCONFIGDIR="$PWD/.m01/matplotlib-yolo" OMP_NUM_THREADS=2 \
  .m01/yolo/bin/python -B experiments/m02/equivalence.py baseline
.m01/mediapipe/bin/python -B experiments/m02/equivalence.py compare
```

## Kết quả landmark và pipeline

Chạy trên fixture công khai bằng `MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe" .m01/mediapipe/bin/python -B experiments/m02/poc.py --verify-fixtures`. Ảnh được đưa về khung 640×480 có giữ tỷ lệ. Ngoài sandbox, Tasks mở được context OpenGL hệ thống và log XNNPACK CPU. Trong sandbox, `NSOpenGLPixelFormat` không tạo được, kéo theo lỗi `kGpuService` dù đã chọn delegate CPU.

| Fixture | Kết quả |
|---|---|
| Portrait | 478 landmark mặt, EAR trái/phải 0,1994 và 0,1943, yaw/pitch/roll thô 2,10° / 5,53° / 0,87°. Hiệu chỉnh trên cùng frame đưa góc tương đối gần 0. EAR trung bình kích hoạt B04 tức thời ở ngưỡng thử 0,20. |
| Thumb up | 1 tay với 21 điểm ảnh. Thiếu quan sát mặt, các tín hiệu về UNKNOWN. |
| COCO 1296 | 1 điện thoại, 2 tay, 478 landmark mặt. Khoảng cách chuẩn hóa nhỏ nhất đến tay 0,000 và vùng bên mặt 0,064. B02 bật và được ưu tiên hơn B01. |
| Frame trống và kết quả quá hạn | Frame trống không trả face/hand. Sau khi vượt cửa sổ freshness, tín hiệu phụ thuộc chuyển UNKNOWN. |

Pipeline cũng chạy được trong VIDEO mode khi phát lại ba frame từ ảnh COCO 1296 với mốc 33 ms. Hiệu chỉnh và ưu tiên B02 đều qua kiểm tra. Các giá trị trên xác nhận đường xử lý và hình học trên ảnh thử. Ngưỡng EAR, góc và khoảng cách cần hiệu chỉnh với người dùng. B01 và B03 dương tính qua webcam, B04 nhắm/mở mắt, vị trí đặt điện thoại và che mặt vẫn cần diễn tập. Chưa đánh giá F1.

## Webcam

Hai lần thử ban đầu với OpenCV AVFoundation báo `not authorized to capture video (status 0)` và `camera failed to properly initialize`. Lệnh `poc.py --probe-camera` chạy cuối ngoài sandbox trả exit 0, đọc frame **640×480** trong cả hai lần mở, với camera được release giữa hai lần. Kiểm tra trực tiếp các hành vi theo [SETUP](SETUP.md) và [TEST_PLAN](TEST_PLAN.md).

## Kết quả benchmark CPU

### Ngoại tuyến, ảnh công khai

Chạy tuần tự ba lượt mỗi mode, warm-up 15 giây và đo 15 giây mỗi lượt. Dùng bốn ảnh công khai có giữ tỷ lệ trong frame 640×480, MediaPipe IMAGE mode, ORT intra-op 2 và inter-op 1. YOLO chạy mỗi frame ở mode riêng, mỗi ba frame ở mode ghép. OpenCV trả 8 từ `getNumThreads()` kể cả sau `setNumThreads(1)`. Camera, preview và số frame bỏ không áp dụng cho lượt ngoại tuyến.

```sh
M02_WARMUP=15 M02_SECONDS=15 sh experiments/m02/benchmark.sh --offline --headless
```

| Mode/lượt | Frame đã xử lý | Pipeline FPS | YOLO / Face / Hand FPS | Xử lý p50 / p95 (ms) | Tuổi kết quả p95 YOLO / Face / Hand (ms) |
|---|---:|---:|---|---|---|
| yolo / 1 | 743 | 49.52 | 49.52 / — / — | 18.56 / 27.21 | 27.21 / — / — |
| yolo / 2 | 601 | 40.03 | 40.03 / — / — | 23.62 / 33.41 | 33.41 / — / — |
| yolo / 3 | 539 | 35.89 | 35.89 / — / — | 23.61 / 45.68 | 45.68 / — / — |
| face / 1 | 1099 | 73.26 | — / 73.26 / — | 15.59 / 23.48 | — / 23.48 / — |
| face / 2 | 1104 | 73.57 | — / 73.57 / — | 15.51 / 23.56 | — / 23.56 / — |
| face / 3 | 1095 | 72.91 | — / 72.91 / — | 15.63 / 24.07 | — / 24.07 / — |
| hand / 1 | 392 | 26.06 | — / — / 26.06 | 35.91 / 63.91 | — / — / 63.91 |
| hand / 2 | 323 | 21.47 | — / — / 21.47 | 44.08 / 80.10 | — / — / 80.10 |
| hand / 3 | 394 | 26.25 | — / — / 26.25 | 35.72 / 57.97 | — / — / 57.97 |
| all / 1 | 238 | 15.86 | 5.27 / 15.86 / 15.86 | 61.37 / 105.93 | 225.13 / 105.93 / 105.93 |
| all / 2 | 236 | 15.63 | 5.23 / 15.63 / 15.63 | 64.95 / 105.40 | 231.91 / 105.40 / 105.40 |
| all / 3 | 239 | 15.93 | 5.33 / 15.93 / 15.93 | 63.27 / 106.14 | 222.99 / 106.14 / 106.14 |

Các lượt ghép đạt 15,63–15,93 FPS xử lý ngoại tuyến, p95 105,40–106,14 ms. Tuổi kết quả p95 nằm dưới 350 ms ở YOLO và dưới 250 ms ở face/hand. Log từng detector gồm thêm p50 và p95 cho inference và tuổi kết quả, lưu cục bộ trong `.m02/benchmark-offline.log`.

Lượt đo tài nguyên ghép riêng dùng `/usr/bin/time -l`, warm-up 2 giây và đo 10 giây. Tiến trình gồm cả khởi tạo có 15,13 giây thời gian thực, 18,98 giây user CPU và 1,17 giây system CPU, tương đương trung bình khoảng 1,33 lõi. Peak RSS 275.697.664 byte, khoảng 263 MiB. Đây là số đo của tiến trình ngoại tuyến.

### Webcam và preview

Ba lượt cấu hình ban đầu chạy trên webcam 640×480, VIDEO mode và cửa sổ OpenCV. Mỗi lượt warm-up 15 giây, đo 15 giây. YOLO mỗi ba frame, face/hand mỗi frame. Các lượt đo thông lượng webcam chưa gồm kịch bản hành vi có nhãn.

| Cấu hình/lượt | Camera FPS | Preview / pipeline FPS | YOLO / Face / Hand FPS | Xử lý p50 / p95 (ms) | Tuổi p95 YOLO / Face / Hand (ms) | Capture bỏ qua |
|---|---:|---:|---|---|---|---:|
| Mỗi frame / 1 | 29.62 | 12.99 | 4.31 / 12.99 / 12.99 | 72.25 / 106.66 | 260.36 / 106.66 / 106.66 | 56.15% |
| Mỗi frame / 2 | 29.93 | 14.23 | 4.72 / 14.23 / 14.23 | 64.99 / 104.76 | 244.31 / 104.76 / 104.76 | 52.44% |
| Mỗi frame / 3 | 29.79 | 15.66 | 5.26 / 15.66 / 15.66 | 59.35 / 96.04 | 221.80 / 96.04 / 96.04 | 47.43% |
| Mỗi hai frame / lượt thành công | 29.86 | 22.37 | 7.50 / 22.37 / 11.22 | 42.41 / 69.74 | 145.36 / 69.74 / 102.70 | 25.11% |

Mỗi lượt có 15 giây warm-up và 15 giây đo. Cả ba lượt cấu hình ban đầu vượt 10 FPS preview và đạt p95 dưới 500 ms. Một lượt vượt 15 FPS. Tùy chọn `--hand-stride 2` vượt 15 FPS trong một lượt có số đo, đồng thời giữ p95 tuổi kết quả tay dưới giới hạn 250 ms. Ba lần thử cấu hình này dừng trước khi có frame đo với `Camera opened but failed to read a frame`. Lỗi xuất hiện ở khâu capture, trước inference. Code đã thêm cửa sổ thử đọc frame đầu trong tối đa 2 giây. Cần xác minh thêm khả năng mở lại camera và độ ổn định của số đo trên Terminal. Giữ cadence ban đầu làm mặc định.

```sh
export MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe"
.m01/mediapipe/bin/python -B experiments/m02/poc.py --probe-camera
.m01/mediapipe/bin/python -B experiments/m02/poc.py --warmup 15 --seconds 15
.m01/mediapipe/bin/python -B experiments/m02/poc.py --hand-stride 2 --warmup 15 --seconds 15
```

Các lượt 15 giây dùng để sàng lọc M02. Script `sh experiments/m02/benchmark.sh` hỗ trợ quy trình đầy đủ 3 lượt × 60 giây cho từng mode. Log độ trễ, FPS và frame drop cục bộ tại `.m02/webcam-*.log`.

## Review ban đầu trước TASK 003.1

| Tiêu chí | Trạng thái |
|---|---|
| YOLO ONNX CPU và đối chiếu model gốc | PASS trên fixture, gồm ca dương tính điện thoại |
| Face/Hand Landmarker, EAR hai mắt và pose | PASS trên fixture thật |
| Pipeline tích hợp, VIDEO mode và xử lý UNKNOWN | PASS trên fixture, webcam 640×480 cũng chạy đủ ba detector và preview |
| Camera mở, đọc, release và mở lại | PASS ở probe hai lần và nhiều lượt benchmark. Cần xác minh thêm lỗi đọc frame đầu không ổn định |
| Benchmark có thể tái lập | PASS, có 12 lượt ngoại tuyến và 4 lượt webcam thành công, cùng các lượt webcam thất bại được ghi riêng |
| Bốn tín hiệu trong diễn tập trực tiếp | PENDING MANUAL VERIFICATION |
| Hướng dẫn chạy và quyết định | Có [SETUP](SETUP.md), [TEST_PLAN](TEST_PLAN.md) và đề xuất CONDITIONAL GO |

Ở thời điểm review ban đầu, M02 ở trạng thái **PENDING MANUAL VERIFICATION** cho đến khi hoàn thành [diễn tập bốn hành vi](TEST_PLAN.md) và kiểm tra lại độ ổn định của camera. Chốt runtime và khóa dependency sau review. M03 chờ phê duyệt riêng.

## TASK 003.1 — Điều tra sau diễn tập Terminal

Người dùng báo B01 FAIL khi đổi góc điện thoại, B02 PARTIAL khi nhìn thẳng, B03 quay trái/phải PASS và cúi xuống FAIL, B04 PASS với EAR mở mắt 0,32/0,28 và đóng mắt 0,03/0,02. UNKNOWN chưa được diễn tập. Camera mở thành công 4/5 lần theo người dùng. FPS do người dùng quan sát là preview/YOLO/face/hand 14,2/4,1/14,2/14,2.

- **YOLO và điểm tin cậy.** Bbox bị mất theo quan sát trực tiếp. Ảnh công khai xác nhận YOLO 320 có thể bỏ sót cả ca xoay lẫn ca được che một phần. Kết quả phụ thuộc kích cỡ đầu vào và ngưỡng. Kiểm thử đối chiếu tensor/raster và output được chạy riêng với PyTorch.
- **Tay, tai và association.** B01/B02 cần bbox còn hạn và hình học hợp lệ. Nếu bbox biến mất, association không có bằng chứng để kích hoạt. Chưa có số liệu tay/tai trên những frame người dùng báo lỗi, nên chưa quy lỗi cho landmark hay ngưỡng khoảng cách. Vùng tai suy ra từ hai điểm bên mặt, còn chuẩn hóa theo bề rộng mặt có thể nhạy với yaw. Điểm landmark trong ảnh có thể là điểm được ước lượng khi bị che. Debug bổ sung lý do, tuổi kết quả, khoảng cách và scale để đo trực tiếp hai yếu tố này.
- **Pose và calibration.** Kiểm thử toán học với baseline đã quay xác nhận pitch ±30°, yaw ±32°, roll 15°, tương đối quanh ba trục và UNKNOWN khi mất pose. Giữ ngưỡng. Cần đo raw/relative khi cúi và ngẩng mới xác định được ảnh hưởng của baseline, độ lớn pitch hay mất landmark. Head pose đo hướng đầu. [MediaPipe Face Geometry](https://github.com/google-ai-edge/mediapipe/wiki/MediaPipe-Face-Mesh)
- **EAR.** Giữ công thức và ngưỡng 0,20. Geometry check bao phủ hai bộ số từ diễn tập và mắt thiếu điểm. Chớp tự nhiên có thể bật tín hiệu trong vài frame. Thử lại diễn tập theo thời gian vẫn cần thiết.
- **Camera.** Probe độc lập trước thay đổi fallback resolution tái hiện mở session nhưng không đọc được frame, nên nguyên nhân nằm ở đường capture trong các lượt đó. Trong 5 vòng mỗi backend, AVFoundation đạt 2/5 và CAP_ANY 1/5. Các lần thành công đều chọn AVFoundation, 640×480. Code OpenCV 4.11.0 có thao tác flush khi đổi độ phân giải, nên lần thử sau dùng kích thước gốc để tránh tái cấu hình. Đây là biện pháp giảm rủi ro, chưa có bằng chứng quy nguyên nhân gốc cho đổi độ phân giải hoặc quyền VS Code. [Mã OpenCV AVFoundation 4.11.0](https://github.com/opencv/opencv/blob/4.11.0/modules/videoio/src/cap_avfoundation_mac.mm)

### Ma trận kiểm tra đối tượng

Hai ảnh COCO có điện thoại, ba biến đổi xoay toàn ảnh và một biến đổi che một phần trên ảnh COCO 1296 tạo sáu ca dương tính ở cấp ảnh. Có ba ảnh âm. Mỗi cấu hình chạy 45 lượt inference với ORT 2 threads. Thời gian gồm letterbox, ONNX và decode/NMS. Các biến đổi dùng ảnh công khai trong bộ nhớ, đại diện cho một tập thử nhỏ. Xoay toàn ảnh mô phỏng xoay 2D. Tư thế cạnh mỏng và che tai thật cần thử trực tiếp. Quy tắc đếm là có ít nhất một bbox phone trên ảnh.

| Input | Confidence | Ca dương có bbox / 6 | Ca âm có bbox / 3 | p50 / p95 (ms) |
|---:|---:|---:|---:|---:|
| 320 | 0.15 | 2 | 0 | 19.59 / 23.24 |
| 320 | 0.25 | 1 | 0 | 15.11 / 21.68 |
| 320 | 0.35 | 0 | 0 | 22.89 / 92.91 |
| 480 | 0.15 | 5 | 0 | 51.61 / 78.35 |
| 480 | 0.25 | 4 | 0 | 39.58 / 44.29 |
| 480 | 0.35 | 3 | 0 | 38.76 / 43.17 |
| 640 | 0.15 | 4 | 0 | 91.12 / 119.19 |
| 640 | 0.25 | 4 | 0 | 73.11 / 96.39 |
| 640 | 0.35 | 2 | 0 | 73.67 / 84.97 |

### Preview webcam TASK 003.1

Warm-up 5 giây, ORT 2 threads, confidence 0,25, YOLO mỗi ba frame và face/hand mỗi frame. Overlay debug tắt cho bảng so sánh.

| YOLO input | Webcam thực | Đo (s) | Camera FPS | Preview FPS | YOLO / Face / Hand FPS | YOLO p95 (ms) | Xử lý p95 (ms) |
|---:|---|---:|---:|---:|---|---:|---:|
| 320 | 1280×720 | 60,043 | 29,01 | 14,81 | 4,93 / 14,81 / 14,81 | 26,37 | 91,16 |
| 480 | 640×480 | 15,009 | 29,85 | 15,06 | 5,06 / 15,06 / 15,06 | 48,42 | 109,22 |
| 640 | 640×480 | 15,048 | 29,84 | 13,49 | 4,45 / 13,49 / 13,49 | 79,74 | 136,51 |

Preview 320 đạt hơn 60 giây liên tục. Cả ba vượt sàn 10 FPS và p95 dưới 500 ms trong lượt đo. Frame nguồn của 320 khác hai lượt kia. Các số preview không dùng để xếp hạng tốc độ YOLO độc lập. p95 tuổi kết quả YOLO lần lượt 230,25 / 223,88 / 248,80 ms, dưới giới hạn 350 ms.

Ưu tiên 480, confidence 0,25 cho diễn tập lại. Bản 480 bắt được 4/6 mẫu dương và đạt 15,06 FPS trong lượt ngắn. Bản 640 cũng bắt 4/6 nhưng chậm hơn ở phép đo 640×480. Ở ngưỡng 0,15, bản 480 bắt thêm một mẫu xoay. Ba mẫu âm còn quá ít để kết luận về false positive.

### Kiểm chứng bổ sung

- Đối chiếu PyTorch–ONNX **PASS** cho 320/480/640 trên ba ảnh. Tensor tiền xử lý khớp với Ultralytics. Bbox, class và số lượng khớp theo tiêu chí M02. IoU thấp nhất toàn bộ là 0,9999973. Chênh confidence lớn nhất 0,00000215. Kiểm thử geometry **PASS**, gồm trục pose, calibration, EAR, chuẩn hóa tỷ lệ, ưu tiên B02 và cửa sổ tuổi kết quả.
- Probe sau thay đổi **AVFoundation 5/5, CAP_ANY 5/5**. Cả hai chọn backend thực AVFoundation. Sáu vòng trả 640×480 ngay lần đầu. Bốn vòng phục hồi sau một lỗi đọc và trả 1280×720 ở độ phân giải gốc. Thời gian tới frame đầu 1,83–5,20 giây. Kết quả chứng minh đường phục hồi hoạt động trên loạt thử này. Cần tái kiểm tra trên Terminal và VS Code của người dùng.
- Trạng thái sau TASK 003.1 là **PENDING MANUAL VERIFICATION**. Khi đó còn chờ diễn tập B01, B02, cúi/ngẩng, chớp/nhắm mắt, UNKNOWN, ca âm và mở lại camera. Không có số F1 cho các nhóm thử nhỏ này.

### Tái lập

```sh
export MPLCONFIGDIR="$PWD/.m01/matplotlib-mediapipe"
.m01/mediapipe/bin/python -B experiments/m02/phone_matrix.py
.m01/mediapipe/bin/python -B experiments/m02/check_geometry.py
.m01/mediapipe/bin/python -B experiments/m02/poc.py --verify-fixtures
.m01/mediapipe/bin/python -B experiments/m02/camera_probe.py --cycles 5
.m01/mediapipe/bin/python -B experiments/m02/poc.py --yolo-size 480 --confidence 0.25 --debug --warmup 5 --seconds 60
```

Đối chiếu theo lệnh baseline và compare ở đầu báo cáo, thêm `--size 480` hoặc `--size 640` cho cả hai lệnh. Log số liệu lưu trong `.m02/refine-*.log`.

Lượt 480 bật debug, webcam 640×480, chạy 60,048 giây liên tục. Camera 29,96 FPS, preview 14,54 FPS, YOLO/face/hand 4,85/14,54/14,54 FPS. YOLO p95 48,85 ms, xử lý ghép p95 109,72 ms, tuổi YOLO p95 233,96 ms. Lượt đo qua sàn 10 FPS và p95 dưới 500 ms. Mục tiêu 15 FPS chưa đạt ở lượt bật debug.

## TASK 003.2 — Giảm báo nhầm sau diễn tập lần 2

Người dùng báo B01 PASS với điện thoại thẳng, nghiêng và nhìn cạnh. B02 sát tai trái/phải khi nhìn thẳng PASS. Tay gần tai khi không có phone cho kết quả chập chờn. Phone trên bàn FAIL. B03 quay trái/phải và ngẩng PASS, cúi chập chờn. B04 nhắm mắt, UNKNOWN khi che mặt hoặc rời khung đều PASS. Preview 13–16 FPS và camera mở 5/5. Giá trị Pitch thực tế chưa được quan sát.

- B01 trước đây dùng khoảng cách nhỏ nhất tới bất kỳ landmark tay nào. Quy tắc này có thể kích hoạt từ một điểm tay cạnh phone trên bàn. Regression hình học tái hiện khoảng cách bằng 0 ở ca tay cùng cạnh. Quy tắc mới xét vùng giao và các điểm ngón đối diện, đồng thời hiển thị khoảng cách tay, lòng bàn tay và tai. Chi tiết ngưỡng ở [AI design](AI_DESIGN.md).
- B02 đã yêu cầu bbox điện thoại. Chưa có dữ liệu từ lần chập chờn để biết YOLO gán nhầm vùng tay thành phone hay bbox của lần infer trước còn hạn. Cùng bbox giờ phải khớp vùng tai trên frame YOLO và mặt hiện tại. Lần YOLO hợp lệ trả rỗng loại bbox ngay. Thiếu dữ liệu hoặc hết hạn không sinh YES. Tai trái/phải và bàn tay bị che một phần vẫn cần xác nhận khi diễn tập.
- Debug dùng panel chữ riêng cạnh vùng camera, tự ngắt dòng ở 640×480 và 1280×720. Pitch thực tế có nhãn trong cả dòng Raw và Calibrated. Giữ nguyên giới hạn pitch 20°, yaw 25° và EAR 0,20.
- Cấu hình mặc định đã chuyển sang 480×480, confidence 0,25, ORT CPU 2 threads, YOLO stride 3, Hand stride 1 và AVFoundation.

### Regression và benchmark TASK 003.2

`check_geometry.py` và `poc.py --verify-fixtures` đều PASS. Hồi quy bao phủ hình học cầm/xa/gần một cạnh, tay thiếu điểm, B02 với hai phía và tay che một phần, bbox hết hạn, lần YOLO rỗng, bbox cũ lệch vùng tai của frame gốc, lọc class, EAR, pitch nhẹ/rõ và bố cục panel. Smoke test ảnh công khai xác nhận pipeline VIDEO vẫn ưu tiên B02.

Đã chạy ba lượt webcam trên mã cuối, warm-up 15 giây và đo 60 giây mỗi lượt, debug tắt. AVFoundation mở thành công ba lượt. Lượt thứ hai dùng độ phân giải gốc qua cơ chế recovery.

| Lượt | Camera thực | Giây đo | Camera FPS | Preview FPS | YOLO / Face / Hand FPS | Pipeline p50 / p95 (ms) | Tuổi p95 YOLO / Face / Hand (ms) |
|---:|---|---:|---:|---:|---|---|---|
| 1 | 640×480 | 60,021 | 29,92 | 14,49 | 4,83 / 14,49 / 14,49 | 68,34 / 112,79 | 230,16 / 112,79 / 112,79 |
| 2 | 1280×720 | 60,062 | 28,95 | 12,42 | 4,15 / 12,42 / 12,42 | 78,27 / 116,33 | 264,68 / 116,33 / 116,33 |
| 3 | 640×480 | 60,048 | 29,98 | 14,21 | 4,73 / 14,21 / 14,21 | 69,67 / 114,59 | 234,97 / 114,59 / 114,59 |

Cả ba lượt đạt sàn 10 FPS và p95 dưới 500 ms, chưa đạt mục tiêu 15 FPS. p95 tuổi YOLO nằm dưới 350 ms, face/hand dưới 250 ms. Log đầy đủ p50/p95 cho từng detector và độ tươi trong `.m02/refine-0032-480-*.log`. Lệnh tái lập trong [SETUP](SETUP.md).

**Trạng thái sau TASK 003.2 là PENDING MANUAL VERIFICATION.** Khi đó cần kiểm tra lại B01 ở tư thế cầm sau thay đổi và điện thoại trên bàn gần tay, B02 hai tai và tay không có phone, cùng Pitch thực tế khi cúi nhẹ/rõ. Một bbox bị YOLO gán nhầm hoặc chồng lấp 2D phù hợp vẫn có thể gây tín hiệu sai. Đề xuất review lại kết quả diễn tập trước khi đóng M02.

## TASK 003.3 — Nghiệm thu cuối M02

Project Reviewer phê duyệt M02 ở phạm vi Proof of Concept với trạng thái **COMPLETED WITH KNOWN LIMITATIONS** và quyết định **GO for M03**.

### Kết quả kiểm thử thủ công do người dùng cung cấp

| Kịch bản | Nội dung | Kết quả |
|---|---|---|
| TC01 | Điện thoại trên bàn, tay ở xa | PASS |
| TC02 | Điện thoại trên bàn, tay đặt sát | PASS |
| TC03 | Tay gần tai, không có điện thoại | PASS |
| TC04 | Bỏ điện thoại xuống rồi đưa tay lên tai | PASS |
| TC05 | B01 điện thoại thẳng | PASS |
| TC06 | B01 điện thoại nghiêng | INTERMITTENT |
| TC07 | B01 điện thoại nhìn cạnh | PASS |
| TC08 | B02 tai trái | PASS |
| TC09 | B02 tai phải | PASS |
| TC10 | B03 cúi đầu | PASS |
| TC11 | B03 quay trái/phải | PASS |
| TC12 | B03 ngẩng đầu | PASS |
| TC13 | B04 nhắm mắt | PASS |
| TC14 | UNKNOWN khi che mặt hoặc rời camera | PASS |

**13/14 PASS, 1/14 INTERMITTENT, 0/14 FAIL. Tỷ lệ kịch bản đạt là 92,86%.** Accuracy và F1 chưa được đo trong lượt diễn tập này.

| Tư thế | Calibrated Pitch quan sát được |
|---|---:|
| Nhìn thẳng | 6–7° |
| Cúi nhẹ | 15–17° |
| Cúi rõ | 30° |
| Ngẩng đầu | −20° |

Preview quan sát thủ công đạt **15–16 FPS**. Camera mở lại **5/5 lần** trong đợt kiểm thử trước. Các số quan sát thủ công thuộc những lượt riêng với benchmark có log ở TASK 003.2.

### Baseline được duyệt

YOLO11n ONNX FP32 tĩnh 480×480, confidence 0,25, ONNX Runtime CPU với 2 threads, YOLO mỗi ba frame và Hand mỗi frame. Dùng MediaPipe Face/Hand Landmarker, OpenCV và AVFoundation trên macOS với camera recovery hiện có. Ngưỡng EAR 0,20, yaw 25° và pitch 20°.

### Giới hạn được chấp nhận

- B01 chập chờn ở một số góc nghiêng. Ngón cái bị che có thể làm mất tín hiệu cầm.
- Hình học 2D chỉ cung cấp dấu hiệu tiếp xúc vật lý gián tiếp.
- Head Pose đo hướng đầu. Eye Gaze Tracking nằm ngoài phạm vi POC.
- Calibrated Pitch khi nhìn thẳng còn lệch 6–7° trong lượt diễn tập. Baseline nghiệm thu giữ nguyên ngưỡng pitch 20°.

### Giới hạn bổ sung được xác nhận khi đóng mốc

- Theo dõi độ ổn định hiệu chỉnh nhìn thẳng với neutral pitch 6–7°. Pitch hiển thị −20° nằm sát ngưỡng. Mã dùng giá trị thực với điều kiện abs(pitch) > 20. Góc đúng bằng −20° không vượt ngưỡng. Giá trị hiển thị đã làm tròn có thể che khác biệt này. TC12 được ghi theo kết quả người dùng báo.
- Benchmark chính thức với debug tắt đạt sàn 10 FPS cả ba lượt và chưa đạt mục tiêu 15 FPS. Preview thủ công 15–16 FPS thuộc lượt khác. Camera recovery có thể trả 1280×720.
- F1 và độ chính xác trong môi trường lái xe thực tế chưa được đánh giá. B04 là tín hiệu đóng mắt. Chẩn đoán buồn ngủ nằm ngoài phạm vi. DriveGuard AI là prototype đồ án, chưa được chứng nhận làm hệ thống an toàn ô tô.

Xem [kế hoạch bàn giao M03](M03_HANDOFF.md).
