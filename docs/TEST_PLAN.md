# Test plan
Unit: EAR geometry, pose thresholds, phone proximity, B02 precedence, monotonic timing, brief blink, missing/stale observations, cooldown and event dedup. Integration: start/stop twice, camera denied/disconnected, model load fail, DB persistence, filters, delete active event rejected, settings validation, WS reconnect, MJPEG, shutdown. UI: four routes, loading/empty/error/unknown, sound permission, keyboard, real data. AI evaluation: consented live enactments in simulation or while parked, with timestamp labels and metrics only; include normal, phone use/call, head turn, eye closure, glasses, lighting, occlusion; separate tuning and test by person/session where possible. Label per behavior with timestamps; report per-class precision/recall/F1, support, multi-label confusion per class, false alarms per minute, FPS, processing latency and alert latency separately. Record hardware, resolution, versions, sample counts and limitations. Targets F1>=0.85, 10–15 FPS, processing <500ms; report actual even if below target. No fabricated results.


## Kiểm tra dependency M01

Chạy smoke test trong hai venv thử riêng theo [báo cáo M01](M01_VALIDATION_REPORT.md). Kiểm tra import, MediaPipe Tasks API, chuyển đổi NumPy ↔ tensor, NMS trên CPU, ONNX Runtime CPU provider, một distribution cung cấp `cv2` và `pip check`. Giai đoạn này giới hạn ở kiểm tra package và API.

## Đo POC M02

Đo FPS preview và inference riêng. Sàn preview dự kiến là 10 FPS, mục tiêu là 15 FPS. Đo p95 từ khi nhận frame đến khi có kết quả xử lý, mục tiêu dưới 500 ms. Khi thiếu quan sát hoặc kết quả quá hạn, detector chuyển `UNKNOWN` và reset bộ đếm xác nhận. Kịch bản các milestone tiếp theo kiểm tra đóng event khi mất quan sát, đóng B01 khi chuyển B02, xác nhận B02 theo ngưỡng riêng và cooldown mặc định 5 giây theo từng hành vi.

### Kịch bản webcam M02

Thực hiện khi ngồi tại bàn hoặc trong mô phỏng, với người tham gia đồng ý. Khởi động bằng [hướng dẫn SETUP](SETUP.md), dùng probe để đọc được frame trong hai lần mở liên tiếp. Ghi độ phân giải thực nhận và kết quả từng mục bằng chữ hoặc số.

| Thao tác | Quan sát cần xác nhận |
|---|---|
| Nhìn thẳng, nhấn C | Hiệu chỉnh thành công. Yaw/pitch/roll gần 0 và cả hai EAR có giá trị. Tín hiệu bình thường cần đủ quan sát. |
| Cầm điện thoại sử dụng | Có bbox, landmark tay và khoảng cách chuẩn hóa. B01 bật khi đủ tín hiệu. |
| Đưa điện thoại gần tai | B02 bật khi đủ tín hiệu và ưu tiên hơn B01. |
| Quay trái/phải hoặc cúi | Yaw hoặc pitch thay đổi rõ, vượt ngưỡng thử cho B03. |
| Nhắm rồi mở mắt | Theo dõi EAR hai mắt và tín hiệu B04 tức thời. |
| Che mặt hoặc rời khỏi camera | Khi mất hoàn toàn quan sát mặt, cả bốn tín hiệu về UNKNOWN. |
| Đặt điện thoại trong khung, cách xa tay và tai | B01/B02 tắt khi tay và mặt còn quan sát được. Ghi UNKNOWN nếu thiếu tín hiệu cần thiết. |
| Thoát bằng Q, chạy lại | Cửa sổ đóng, camera được giải phóng và có thể đọc frame khi khởi động lại. |

Chạy `sh experiments/m02/benchmark.sh` để đo tuần tự YOLO, face, hand và pipeline kết hợp. Mặc định mỗi mode có 3 lượt, warm-up 15 giây và đo 60 giây. Chỉ lưu kết quả dạng số liệu khi cần. Thêm `--offline --headless` để đo ảnh công khai và ghi rõ chế độ ngoại tuyến.

Benchmark webcam lấy độ trễ xử lý từ lúc OpenCV đọc xong frame đến lúc pipeline có tín hiệu. Tuổi kết quả tính từ frame đầu vào của từng detector đến thời điểm dùng kết quả. FPS preview đếm frame gửi tới cửa sổ OpenCV. Frame drop rate tính từ khoảng trống sequence của camera. Benchmark ngoại tuyến có FPS xử lý và inference, còn trường camera, preview và frame drop để trống.

## Diễn tập lại TASK 003.1

Bật D khi quan sát hành vi. Ghi dấu hiệu, bbox/confidence, tuổi kết quả, lý do B01/B02, pose raw/tương đối và EAR dưới dạng số hoặc chữ. Khi benchmark FPS, giữ chế độ debug giống nhau giữa cấu hình.

| Kịch bản | Đối chiếu |
|---|---|
| Cầm trước ngực, xoay nghiêng từng góc, che một phần phone | Xác định mất bbox, thiếu landmark tay hay association không đạt. So 320 và 480 cùng ngưỡng 0,25 trước khi thử 0,15. |
| Phone gần tai trái và phải, đầu nhìn thẳng rồi quay nhẹ | Ghi nhận bbox, khoảng cách vùng tai và B02 ưu tiên. |
| Phone trên bàn và tay gần tai khi không có phone | Không phát B01/B02 chỉ do một vật thể hoặc một tay. Nếu có false positive, ghi lý do overlay. |
| Nhìn thẳng nhấn C, quay trái/phải, cúi và ngẩng | Ghi raw, relative, dấu pitch và landmark. Giữ nguyên ngưỡng trong lần đo. |
| Chớp tự nhiên, nhắm lâu, che mặt, rời camera | B04 có thể bật thoáng qua khi chớp, kéo dài khi mắt đóng và về UNKNOWN khi thiếu mặt. |
| Khởi động lại 5–10 vòng, preview ≥60 giây | Ghi backend thực, kích thước, lượt lỗi, preview FPS, inference FPS và p95 xử lý. |

Check tự động `check_geometry.py` kiểm tra toán học, còn `phone_matrix.py` chạy suy luận trên ảnh công khai với biến đổi xoay 2D và che một phần. Các ca sử dụng điện thoại thật, cúi/ngẩng, chớp và nhắm lâu cần người dùng thực hiện lại.

## Diễn tập lại TASK 003.2

Chạy baseline 480 và bật D khi kiểm tra. Ghi trạng thái, reason, confidence và tuổi detector từ panel. Chỉ ghi chữ và số.

| Kịch bản | Điều cần xác nhận |
|---|---|
| Cầm phone thẳng, nghiêng và nhìn cạnh | B01 YES khi đủ dấu hiệu cầm. Ghi UNKNOWN hoặc NO kèm reason khi ngón cái bị che. |
| Phone trên bàn, tay xa, tay đặt gần, tay lơ lửng phía trên | Theo dõi B01 và khoảng cách tay/lòng bàn tay. Trường hợp hình chiếu tay phủ phone cần ghi riêng. |
| Nhìn thẳng, phone sát từng tai, che một phần tay | B02 YES và ưu tiên B01 trong cả hai phía. Sau khi bỏ phone, quan sát lần YOLO rỗng và thử đưa tay lên tai. |
| Nhìn thẳng nhấn C, cúi nhẹ, cúi rõ, ngẩng và quay trái/phải | Ghi Pitch ở dòng Calibrated cho từng tư thế, cùng Raw và trạng thái B03. |
| Nhắm/mở mắt, che mặt hoặc rời khung | Kiểm tra B04 và UNKNOWN với dữ liệu bị mất. |
| Mở lại camera và benchmark | Giữ debug tắt. Chạy ba lượt warm-up 15 giây và đo 60 giây từ SETUP. |

Regression `check_geometry.py` bao phủ cầm, xa tay, tay gần cùng cạnh, thiếu điểm, phone hết hạn, YOLO trả rỗng, phone gần tai với tay bị che, class filtering, pitch nhẹ/rõ và kích thước panel 640×480/1280×720. `poc.py --verify-fixtures` chạy ảnh công khai qua runtime thật.

## Chốt kết quả M02

Lượt thủ công cuối đạt 13/14 PASS, 1 INTERMITTENT (TC06), 0 FAIL. Tỷ lệ kịch bản đạt 92,86%. F1 và độ chính xác khi lái xe thực tế chưa được đánh giá. Benchmark chính thức đạt sàn 10 FPS và p95 dưới 500 ms cả ba lượt, chưa đạt mục tiêu 15 FPS. Giữ TC01–TC14 làm hồi quy và bổ sung ca pitch chính xác ở hai phía ngưỡng ±20° trong kế hoạch M03. [Kết quả nghiệm thu](M02_POC_REPORT.md#task-0033--nghiệm-thu-cuối-m02)

## Kiểm thử TASK 004

Dùng unittest với session/task giả để kiểm tra frame, schema, thời gian, release, shape và metadata. Dùng ảnh công khai chạy ba detector thật, đối chiếu output với code M02 trên cùng runtime. Dùng camera probe và preview M02 để xác minh môi trường wheel mới. Benchmark tích hợp AI Core M03 thuộc TASK 006. [Kết quả TASK 004](M03_FOUNDATION_REPORT.md)

## Kiểm thử TASK 005

Từ gốc repo, chạy `.venv/bin/python -B -m unittest discover -s backend/tests -v`. Đối chiếu VIDEO gọi `.venv/bin/python -B -m backend.tests.smoke_ai_pipeline` trong desktop macOS để MediaPipe có OpenGL. Script dùng ảnh công khai, mẫu trống và clock đồng nhất. Harness webcam mới dùng lệnh ở SETUP. Lượt smoke 15 giây chỉ kiểm tra đường chạy. TC01–TC14 và benchmark tích hợp 3 × 60 giây dành cho TASK 006. [Kết quả TASK 005](M03_PIPELINE_REPORT.md)
