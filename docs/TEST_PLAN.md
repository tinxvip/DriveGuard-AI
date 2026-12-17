# Test plan
Unit: EAR geometry, pose thresholds, phone proximity, B02 precedence, monotonic timing, brief blink, missing/stale observations, cooldown và event dedup. Integration: start/stop lặp, lỗi camera/model, SQLite cho event hoàn tất, queue đầy, shutdown và MJPEG khi có transport. UI: monitoring/history, dữ liệu thật, trạng thái loading/empty/error/unknown và thao tác bàn phím. Đánh giá AI dùng mô phỏng có đồng ý tại bàn hoặc khi xe đỗ, ghi nhãn thời gian và số liệu. Tách tuning khỏi tập đánh giá nếu có thể. Báo precision, recall, F1, support, false alarm, FPS, processing latency và alert latency riêng. Ghi phần cứng, độ phân giải, phiên bản, số mẫu và giới hạn. Giữ mục tiêu F1 ≥ 0,85, 10–15 FPS, processing latency dưới 500 ms và báo kết quả thực tế.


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

Từ gốc repo, chạy `.venv/bin/python -B -m unittest discover -s backend/tests -v`. Đối chiếu VIDEO legacy với M02 gọi `.venv/bin/python -B -m backend.tests.smoke_ai_pipeline --legacy-phone-rules` trong desktop macOS để MediaPipe có OpenGL. Script dùng ảnh công khai, mẫu trống và clock đồng nhất. Harness webcam mới dùng lệnh ở SETUP. Lượt smoke 15 giây chỉ kiểm tra đường chạy. TC01–TC14 và benchmark tích hợp 3 × 60 giây dành cho TASK 006. [Kết quả TASK 005](M03_PIPELINE_REPORT.md)

## Manual verification M03 — TASK 006

Ngồi tại bàn trong môi trường mô phỏng. Từ gốc repo, chạy harness theo [SETUP](SETUP.md). Nhấn C khi nhìn thẳng, D để đổi debug, Q để thoát. Ghi tín hiệu, reason và số đo bằng chữ/số. Tất cả các ca sau chờ người dùng thực hiện.

| TC | Tình huống |
|---|---|
| TC01 | Phone trên bàn, tay xa. |
| TC02 | Phone trên bàn, tay sát. |
| TC03 | Tay gần tai và chưa cầm phone. |
| TC04 | Bỏ phone xuống rồi đưa tay lên tai. |
| TC05 | Cầm phone thẳng. |
| TC06 | Cầm phone nghiêng. |
| TC07 | Cầm phone nhìn cạnh. |
| TC08 | Phone sát tai trái. |
| TC09 | Phone sát tai phải. |
| TC10 | Cúi đầu nhẹ và rõ. |
| TC11 | Quay đầu trái/phải. |
| TC12 | Ngẩng đầu. |
| TC13 | Nhắm rồi mở mắt. |
| TC14 | Che mặt hoặc rời camera. |

Ghi neutral yaw/pitch sau C, pitch cúi nhẹ/cúi rõ/ngẩng, EAR mở/nhắm, chớp mắt tự nhiên, camera reopen và FPS. B04 YES thoáng qua khi chớp là tín hiệu raw có thể xảy ra. Kiểm tra kỹ TC06 là giới hạn đã biết. Đối chiếu [báo cáo nghiệm thu kỹ thuật](M03_ACCEPTANCE_REPORT.md).

## Diagnostic B01 và điều chỉnh phạm vi — TASK 006.1

TC01–TC02 trong bảng M03 vẫn chạy dưới dạng negative regression. Hai ca này ra khỏi danh sách nghiệm thu bắt buộc. Giữ nguyên toàn bộ kết quả lịch sử. Kiểm tra trong vùng khuôn mặt và tay quan sát được của tài xế. [Project Scope](PROJECT_SCOPE.md)

Các log TASK 006.1 dùng cách điều khiển lịch sử. Với lượt mới, dùng [quy trình TASK 006.3](#manual-regression-cuối-m03--task-0063).

## A/B B01 — TASK 006.2

Trong `--compare-b01`, harness chọn Candidate A legacy cho preview để tái lập TASK 006.2. Candidate B chỉ được tính trong trial này. Cả hai dùng cùng observation đã qua kiểm tra freshness, cùng timestamp và ưu tiên B02. Candidate chạy sau AI Core, không gọi lại detector.

Trong Terminal macOS tại desktop, chạy:

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
mkdir -p .m03-runtime/acceptance
.venv/bin/python -B experiments/m03/debug_harness.py --debug --compare-b01 \
  | tee ".m03-runtime/acceptance/b01-ab-$(date +%Y%m%d-%H%M%S)-$$.log"
```

Giữ khoảng cách, góc camera và ánh sáng ổn định. Tập trung cửa sổ preview. Thực hiện đúng thứ tự nhãn trong `b01_ab_ready`.

| Trial | Tư thế giữ khoảng 10 giây | Kỳ vọng |
| --- | --- | --- |
| 1 | Cầm điện thoại thẳng | YES |
| 2 | Cầm điện thoại hơi nghiêng | YES |
| 3 | Cầm điện thoại nằm ngang | YES |
| 4 | Cầm điện thoại, một phần ngón tay bị che | YES |
| 5 | Đưa tay vào vùng quan sát, không có điện thoại | NO |
| 6 | Tay sát điện thoại nhìn thấy được, không cầm | NO |

1. Vào đúng tư thế khi trial đang chờ. Nhấn **R** một lần để bắt đầu, xác nhận `b01_ab_start` đúng nhãn.
2. Giữ tư thế khoảng 10 giây rồi nhấn **R** lần nữa để kết thúc. `b01_ab_summary` ghi thời lượng theo đồng hồ monotonic từ lúc nhấn đến lúc kết thúc. Thời gian chuẩn bị được ghi riêng. Frame chụp trước lúc bắt đầu bị bỏ qua, và thống kê đợi lượt YOLO theo cadence kế tiếp để tránh dùng bbox cache từ giai đoạn chuẩn bị.
3. Chỉ đổi tư thế sau khi kết thúc trial. Lặp lại với nhãn kế tiếp. Sau trial 6, đợi `b01_ab_complete` rồi nhấn **Q**. Q trong trial ghi summary với `ended_by: quit`, nên giữ riêng kết quả dở.
4. Với ca dương, đối chiếu `longest_yes_seconds` với mục tiêu 2 giây và xem `yes_losses` (YES → NO/UNKNOWN). Khoảng trống giữa hai lần đánh giá lớn hơn 250 ms ngắt chuỗi YES. Với ca âm, kiểm tra mọi YES, đặc biệt chuỗi đạt 2 giây. Các bất đồng có reason và sequence để đối chiếu. TC01–TC02 vẫn là negative regression ngoài bộ ca nghiệm thu bắt buộc.

Log chỉ chứa nhãn và số liệu. `candidate_overhead_ms` đo thời gian đánh giá B và tạo chi tiết số liệu, gồm frame dùng lại kết quả của gate. `geometry_frames` đếm frame thực sự có cặp phone–hand được đánh giá. Phép đo này không gồm JSON, ghi log, preview hoặc inference. Manual verification chờ kết quả có nhãn.

## Manual regression cuối M03 — TASK 006.3

Trong lượt lịch sử TASK 006.3, Candidate A là B01 chính thức. Candidate B và Mini Pilot V1 đều NOT ADOPTED. Chỉ mô phỏng tại bàn, dùng Terminal macOS trên desktop. B02 trong log là raw signal theo frame. Warning Engine chưa tham gia.

Chuẩn bị thư mục log và mã lượt chạy. Các lệnh dùng chung phiên Terminal.

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
log_dir=.m03-runtime/acceptance
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d-%H%M%S)-$$"
set -o pipefail
```

### A và B — Diagnostic có nhãn

Chạy A trước, thoát bằng Q rồi chạy B.

```sh
.venv/bin/python -B experiments/m03/debug_harness.py --debug --diagnose-b01 --diagnostic-group a \
  2>&1 | tee "$log_dir/m03-final-a-$run_id.log"
.venv/bin/python -B experiments/m03/debug_harness.py --debug --diagnose-b01 --diagnostic-group b \
  2>&1 | tee "$log_dir/m03-final-b-$run_id.log"
```

Theo nhãn `b01_ready`, chuẩn bị tư thế, nhấn **R** để bắt đầu, giữ khoảng 10 giây, rồi nhấn **R** để kết thúc trước khi đổi tư thế. Thống kê bắt đầu ở lần chạy YOLO đầu tiên có capture sau lúc nhấn R, loại cache từ giai đoạn chuẩn bị. Sau `b01_complete`, nhấn **Q**. Q giữa ca ghi summary với `ended_by: quit`. Lỗi nguồn ghi `source_interrupted`. Dùng thêm `--legacy-phone-rules` nếu cần tái lập luật A của lượt lịch sử.

| Ca | Tư thế | Kỳ vọng raw |
| --- | --- | --- |
| A1 | Tay trong khung, không phone | B02 NO |
| A2 | Tay lên tai trái, không phone | B02 NO |
| A3 | Tay lên tai phải, không phone | B02 NO |
| A4 | Đặt phone xuống, bắt đầu trial rồi đưa tay lên tai | B02 NO |
| A5 | Gọi phone thật ở tai trái | B02 YES |
| A6 | Gọi phone thật ở tai phải | B02 YES |
| B1 | Cầm phone thẳng | B01 YES |
| B2 | Cầm phone hơi nghiêng | B01 YES |
| B3 | Cầm phone nằm ngang hoặc nhìn cạnh | B01 YES |
| B4 | Cầm phone, che một phần ngón | B01 YES |
| B5 | Phone trên bàn, tay ở xa | B01 NO |
| B6 | Phone trên bàn, tay gần nhưng không cầm | B01 NO |

Mỗi `b01_sample` chứa raw B01/B02, reason, priority và bbox/score đã qua lọc. `yolo.source_sequence` và `source_captured_monotonic` lấy từ metadata observation thật. `fresh_inference` là lượt gọi detector được pipeline ghi nhận, kể cả khi trả failed/invalid. `cached` dùng lại nguồn, kể cả nguồn đã stale. `valid_empty` là kết quả hợp lệ không có bbox. Bbox lịch sử của nguồn stale có thể xuất hiện trong `source_filtered_boxes`, trong khi `phone_count` là null vì AI Core không sử dụng nguồn đó. `eligible_near_ear_at_source` ghi tư cách ứng viên gần tai ở nguồn YOLO, còn `current_ear_distance_face_widths` dùng mặt hiện tại nếu nguồn còn hợp lệ.

Khi A1–A4 có raw B02 YES, rà từng nguồn YOLO theo cặp sequence/timestamp, bbox, score, tuổi và khoảng cách tai. `b02_priority_count` đếm lượt đánh giá, `unique_b02_priority_yolo_sources` đếm nguồn riêng biệt. Với A5–A6 kiểm tra B02 YES và B01 suppression. Với B1–B4 giữ mục tiêu YES liên tục **ít nhất 2 giây**. B5–B6 là negative regression. Giữ UNKNOWN riêng. Chuỗi YES ngắt khi gặp NO, UNKNOWN hoặc khoảng trống lớn hơn 250 ms. `yes_losses` đếm YES → NO/UNKNOWN. Log chỉ chứa số liệu và không có điểm trước filtering.

### C — B03 và B04

```sh
.venv/bin/python -B experiments/m03/debug_harness.py --debug \
  2>&1 | tee "$log_dir/m03-final-c-$run_id.log"
```

Nhìn thẳng và nhấn **C**, ghi relative yaw/pitch trung tính. Quay đầu trái/phải, cúi và ngẩng. Ghi relative pose và B03 theo các ngưỡng hiện có. Mở mắt bình thường rồi nhắm kéo dài, ghi EAR hai bên và B04. Che mặt hoặc rời khung để kiểm tra UNKNOWN khi mất evidence. Ghi kết quả quan sát từ panel vào ghi chú thủ công. Log mặc định không chép lại panel. Nhấn **Q** trước khi chạy D.

### D — Camera, hiệu năng và smoke

Dùng ba lượt benchmark hiện có, warm-up 15 giây rồi đo 60 giây. Mỗi lượt mở và giải phóng camera riêng. Ghi độ phân giải, startup/recovery, preview FPS, processing latency và trạng thái hoàn tất. Kiểm tra mở lại camera được sau Q. Nếu Q trước khi hết thời lượng, chạy lại lượt đó.

```sh
for run in 1 2 3; do
  .venv/bin/python -B experiments/m03/debug_harness.py --warmup 15 --seconds 60 \
    2>&1 | tee "$log_dir/m03-final-d-$run_id-$run.log" || break
done

.venv/bin/python -B -m backend.tests.smoke_ai_pipeline --legacy-phone-rules \
  2>&1 | tee "$log_dir/m03-final-smoke-$run_id.log"
```

Áp dụng tiêu chí M03 hiện có. Gửi log và ghi chú tư thế B03/B04 cho Reviewer trước khi quyết định nghiệm thu.

## Manual B01/B02 — TASK 006.4

Trong lượt thử TASK 006.4 lịch sử, panel hiển thị Candidate A. Sau promotion TASK 007, panel mặc định hiển thị TASK 006.4. Cờ `--compare-phone-rules` tiếp tục tính cả hai trên cùng phone, face và hand đã kiểm tra freshness. Dùng thêm `--legacy-phone-rules` để tái lập panel Candidate A. Chế độ này khác A/B TASK 006.2.

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
log_dir=.m03-runtime/acceptance
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d-%H%M%S)-$$"
set -o pipefail
.venv/bin/python -B experiments/m03/debug_harness.py --debug --diagnose-b01 \
  --diagnostic-group phone --compare-phone-rules 2>&1 | tee "$log_dir/m03-0064-$run_id.log"
```

Thử tại bàn. Theo nhãn `b01_ready`, chuẩn bị tư thế, nhấn **R**, giữ khoảng 10 giây rồi nhấn **R** trước khi đổi ca. Nhấn **Q** sau ca cuối. Thống kê bắt đầu từ lượt YOLO đầu tiên sau khi bắt đầu trial. Sau đó giữ mọi lượt gồm `VALID` empty và `UNKNOWN`. Cả NO, UNKNOWN và khoảng trống quá 250 ms đều ngắt chuỗi YES. Thứ tự trial:

| Ca | Tư thế | Kỳ vọng |
| --- | --- | --- |
| 1–4 | Phone thẳng, hơi nghiêng, nằm ngang, che một phần ngón | B01 YES |
| 5–6 | Phone trước ngực, trước mặt | B01 YES, B02 NO |
| 7–8 | Phone gần má trái, gần má phải, không áp tai | B01 YES, B02 NO |
| 9–10 | Áp phone tai trái, tai phải | B02 YES, B01 bị ưu tiên |
| 11 | Tay gần tai không có phone | B02 NO |
| 12 | Tay gần phone nhưng không cầm | B01 NO |

Khi bật đối chiếu, đọc `b01` và `b02` cho legacy A, `trial_rules.b01` và `trial_rules.b02` cho TASK 006.4. Log mới ghi rõ `phone_rule_sets` cho cả output công bố và từng nhóm trường. Nhánh bổ sung ghi `two_finger_chain_contacts` khi hai chuỗi ngón khác nhau có đoạn nối từ vùng gần bbox vào vùng trong. Vùng trong co 12% theo mỗi chiều. Khoảng cách vùng gần giữ margin gốc. Nếu thiếu đoạn quan sát được trên ít nhất hai chuỗi, reason là `finger_chains_unavailable` và pair được xem là chưa đủ bằng chứng.

B02 thử nghiệm giữ bán kính gần tai 0,28 bề rộng mặt. Tâm bbox phải lệch về phía tai hơn một phần tư bề rộng mặt tính từ trung điểm hai landmark bên mặt. Bbox phải giao dải tai dọc theo trục vuông góc với hai landmark, với nửa dải bằng một nửa bán kính gần tai. Các tỷ lệ này là điểm khởi đầu cần kiểm chứng manual. Reason xác nhận là `phone_same_lateral_ear_both_frames`. Reason từ chối là `phone_outside_lateral_ear_zone` hoặc `phone_lateral_ear_source_mismatch`. Góc quay, che khuất và phối cảnh có thể làm phone gần má và phone áp tai có hình chiếu tương tự.

Chọn phương án sau khi đối chiếu B01 YES liên tục ít nhất 2 giây, raw B02 sai ở trước mặt/gần má, B02 YES ở hai tai, các ca âm và hồi quy B03/B04/UNKNOWN theo Group C. Ghi riêng ca không đạt. Dùng Group D cho benchmark và chạy thêm lượt có đối chiếu:

```sh
.venv/bin/python -B experiments/m03/debug_harness.py --warmup 15 --seconds 60 \
  --compare-phone-rules 2>&1 | tee "$log_dir/m03-0064-benchmark-$run_id.log"
```

Benchmark này đo capture đến lúc hoàn tất cả hai bộ luật. Đối chiếu preview tối thiểu 10 FPS, mục tiêu 15 FPS và processing p95 dưới 500 ms. Reviewer đã duyệt kết quả manual trong TASK 007 và chọn TASK 006.4 làm luật chính thức. [Hồ sơ nghiệm thu và các ca chưa đạt](M03_ACCEPTANCE_REPORT.md#task-007--promotion-b01b02-và-bằng-chứng-closeout)

### Tiếp tục hoặc rà lại một ca TASK 006.4

Thêm `--start-trial 5` để tiếp tục TC05–TC12, hoặc `--only-trial 5` để chạy riêng TC05. Mỗi lượt dùng tên log mới. Panel hiện ID gốc, tư thế và trạng thái **READY**, **WAITING FOR YOLO**, hoặc **RECORDING** với thời gian tính từ mẫu đầu tiên. Nhấn rồi thả **R** để chuyển trạng thái. Các sự kiện R lặp trong khoảng 0,65 giây được bỏ qua. **Q** in `b01_session_end` kể cả khi đang READY. Summary ghi số ca dự kiến, ID ca hoàn thành và lý do thoát. Một ca hoàn thành cần kết thúc bằng R và có ít nhất một lượt đánh giá. Với ca không có lượt đánh giá, dùng `--only-trial` để chạy lại.

## TASK 007 — Smoke sau promotion

Chạy hai đường riêng từ gốc repo trong Terminal macOS có OpenGL:

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m backend.tests.smoke_ai_pipeline --legacy-phone-rules
.venv/bin/python -B -m backend.tests.smoke_ai_pipeline
```

Legacy đối chiếu đủ 60 tín hiệu B01–B04 với M02. Smoke mặc định dùng cùng 15 frame, kiểm tra B03/B04, lịch detector, UNKNOWN, valid empty, B02 priority và evidence đã thực thi gate TASK 006.4. Kết quả B01/B02 ở những nhánh thay đổi được kiểm tra theo hợp đồng và reason chính thức mới. Xem [bằng chứng nghiệm thu](M03_ACCEPTANCE_REPORT.md#task-007--promotion-b01b02-và-bằng-chứng-closeout).

## TASK 008 — Kiểm thử Warning Engine

Dùng fake clock và `FrameResult` tổng hợp để kiểm tra ngay trước, đúng tại và ngay sau biên xác nhận B01/B02/B03/B04 2/2/3/1,5 giây, khoảng trống 250 ms, TTL phone/face/hand 350/250/250 ms và cooldown 5 giây. Tại deadline, `accept` có thể tiếp tục chuỗi dù `tick` chạy trước. Sau deadline, `tick` chỉ có thể hết hạn chuỗi hoặc đóng event.

Test bao phủ duplicate và timestamp sai thứ tự, evidence cache, stale/failed, NO/UNKNOWN, gián đoạn, reset, START/UPDATE/END cùng ID, B02 thay B01, hành vi đồng thời và cooldown giữ event ngay cả khi chưa phát intent. Chạy test foundation riêng hoặc toàn bộ regression M03 và M04 từ gốc repo:

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m unittest discover -s backend/tests -p test_warning_engine.py -v
.venv/bin/python -B -m unittest discover -s backend/tests
git diff --check
```

Thử nghiệm này không cần camera. Các giới hạn nhận diện M03 vẫn áp dụng cho raw signals đưa vào Warning Engine.

## TASK 009 — Preview tích hợp và audio offline

Phần TASK 009 và TASK 010 ghi quy trình kiểm thử lịch sử. Thêm `--yolo-stride 3` khi dùng preview hiện tại để tái lập nhịp YOLO của các lượt đó. TASK 010.2 xác nhận cấu hình giám sát hiện hành.

Automated tests dùng fake clock, fake camera và fake player. Kiểm tra hợp đồng `Camera.poll()` và `Camera.next()`, frame theo đúng thứ tự, ngưỡng xác nhận, cooldown, mất nguồn, đổi độ phân giải, đóng phiên, dedup, mute, queue đầy, hết hạn, lỗi launch, timeout và thu hồi tiến trình.

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m unittest discover -s backend/tests -p 'test_warning*.py' -v
.venv/bin/python -B -m unittest discover -s backend/tests
git diff --check
```

Sau khi Reviewer duyệt kiểm thử thủ công, chạy một lệnh mỗi lượt từ Terminal macOS tại desktop. Mô phỏng tại bàn và chỉ ghi số liệu, trạng thái.

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B experiments/m04/warning_preview.py
.venv/bin/python -B experiments/m04/warning_preview.py --audio
.venv/bin/python -B experiments/m04/warning_preview.py --audio --warmup 15 --seconds 60
```

1. Nhìn thẳng, nhấn **C** và kiểm tra calibration. Thử cả bốn hành vi với thời lượng dưới rồi qua ngưỡng B01/B02/B03/B04 2/2/3/1,5 giây, tính từ raw YES liên tục. Ghi riêng ra giấy các ca raw YES thiếu ổn định.
2. Giữ một hành vi đủ lâu qua cooldown 5 giây. Kiểm tra intent nhắc dùng cùng event ID. Nhấn **M** khi âm đang phát hoặc chờ. Unmute phải đợi intent mới. Kiểm tra âm ngắn dễ phân biệt và hai âm không phát chồng.
3. Che mặt hoặc ngắt camera ngoài nếu có. Đối chiếu raw của frame cuối, temporal `UNKNOWN`, `END`, hủy audio và recovery. Hiệu chỉnh lại sau khi nguồn được đặt lại. Thoát bằng **Q**, **Esc** hoặc nút đóng cửa sổ, rồi mở lại camera.
4. Benchmark dùng độ phân giải thực nhận. Giữ sàn preview 10 FPS, mục tiêu 15 FPS và p95 từ capture tới engine dưới 500 ms. Ghi thời điểm launch player riêng với nhận xét nghe thực tế. `completed: false` cho biết lượt benchmark dừng sớm.

Trong lượt triển khai, các bước webcam và nghe âm thật chờ Reviewer kiểm tra báo cáo kỹ thuật.

## TASK 010 — Diagnostic reset, cooldown và benchmark đối chứng

Chạy từ Terminal macOS tại desktop, trong môi trường mô phỏng tại bàn. Thực hiện một lệnh mỗi lượt và thoát bằng **Q** trước khi chạy lệnh kế tiếp. Có thể lưu stdout và stderr dạng log chữ và số.

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B experiments/m04/warning_preview.py --diagnostic --trial b01-reset
.venv/bin/python -B experiments/m04/warning_preview.py --diagnostic --trial b02-reset
.venv/bin/python -B experiments/m04/warning_preview.py --audio --diagnostic --trial b03-cooldown
.venv/bin/python -B experiments/m04/warning_preview.py --audio --diagnostic --trial unknown
```

- **B01/B02.** Hiệu chỉnh bằng **C**, giữ tư thế sử dụng/gọi điện thoại đã thử và đối chiếu từng `streak_reset`. Xem `operation`, `reason`, `expired`, deadline và hai trường frame. So raw NO/UNKNOWN với tuổi evidence. `source_kind: cached` và cùng `source_sequence` chỉ một observation nguồn. `rejected_frame` được ghi riêng.
- **B03.** Hiệu chỉnh khi nhìn thẳng. Quay đầu ổn định tại bàn và giữ mặt trong vùng quan sát khoảng 10 giây. Đối chiếu intent đầu sau 3 giây raw YES liên tục và intent nhắc cùng event ID trên frame YES hợp lệ đầu tiên ở hoặc sau 5 giây tính từ intent đầu. Nếu event bị ngắt trước mốc nhắc, ghi INCONCLUSIVE cho lượt đó.
- **UNKNOWN và âm.** Khi có event, che mặt hoặc rời vùng quan sát để kiểm tra UNKNOWN và END. Quan sát hủy audio nếu có intent đang chờ hoặc player đang phát. Nếu âm đã phát xong trước END, ca đó chỉ xác minh được UNKNOWN và END. Đánh giá hai tiếng beep và độ rõ bằng nghe thực tế. Trường `launch_latency_ms` chỉ đo đến lúc tạo được process handle.

Benchmark dùng cùng camera, độ phân giải, ánh sáng và kịch bản ở cả ba chế độ. Chạy ở cùng vị trí, warm-up 15 giây, đo 60 giây. Có thể dùng cùng các lượt mô phỏng B04 tại bàn để B01/B02 không làm thay đổi số lượt phát quá nhiều. Giữ mỗi đợt cách nhau đủ để cooldown kết thúc. Đối chiếu `alert_intents` giữa các lượt và kiểm tra `player_launches` thực tế khi so audio. Lặp các lượt nếu số lần phát hoặc điều kiện thay đổi đáng kể.

```sh
.venv/bin/python -B experiments/m04/warning_preview.py --warmup 15 --seconds 60
.venv/bin/python -B experiments/m04/warning_preview.py --audio --warmup 15 --seconds 60
.venv/bin/python -B experiments/m04/warning_preview.py --no-render --warmup 15 --seconds 60
```

Lượt đo không bật diagnostic và giữ chế độ audio đã chọn lúc khởi động. `stage_ms` ghi số mẫu, p50 và p95 của camera poll, tuổi frame tại lúc bắt đầu AI, AI processing, `accept`/`tick`, audio dispatch, render, `imshow` và `waitKey`. Mẫu poll và tick bao gồm lượt chưa có frame mới. `capture_to_engine_ms` đo từ capture đến khi nhận kết quả engine. Processing FPS đếm frame chuyển sang AI. Preview FPS đếm frame mới gửi tới cửa sổ. No-render để preview FPS và các số đo GUI là null. Giữ sàn preview 10 FPS, mục tiêu 15 FPS và capture-to-engine p95 dưới 500 ms. Đánh giá throughput trên những lượt có `completed: true`.

## TASK 010.1 — Đối chứng YOLO stride 2 và 3

Chạy từ Terminal macOS ở desktop. Thử tại bàn với cùng camera, độ phân giải, ánh sáng, tư thế, khoảng cách và thời lượng. Mỗi lệnh là một lượt, thoát bằng **Q** trước lượt kế tiếp. Các ca dương tập trung vào B01 sử dụng điện thoại và B02 áp điện thoại vào tai theo tư thế đại diện đã thử ở TASK 010.

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B experiments/m04/warning_preview.py --audio --diagnostic --trial b01-stride3 --yolo-stride 3 --require-resolution 640x480
.venv/bin/python -B experiments/m04/warning_preview.py --audio --diagnostic --trial b01-stride2 --yolo-stride 2 --require-resolution 640x480
.venv/bin/python -B experiments/m04/warning_preview.py --audio --diagnostic --trial b02-stride3 --yolo-stride 3 --require-resolution 640x480
.venv/bin/python -B experiments/m04/warning_preview.py --audio --diagnostic --trial b02-stride2 --yolo-stride 2 --require-resolution 640x480
```

Đối chiếu `session_summary.longest_continuous_yes_seconds` và các intent của đúng hành vi đang thử. Xác nhận chuỗi YES đạt ít nhất 2 giây, event START và cảnh báo thực tế ở ca dương. Đối chiếu `reset_reasons` và `raw_result_counts` để tách `stale_evidence`, `phone_empty`, phone không khả dụng và các reason grip/hình học. Nếu evidence mất, giữ kết quả UNKNOWN và reset theo hiện trạng. Ghi riêng các tư thế chưa đạt theo hồ sơ nghiệm thu hiện có.

```sh
.venv/bin/python -B experiments/m04/warning_preview.py --yolo-stride 3 --require-resolution 640x480 --warmup 15 --seconds 60
.venv/bin/python -B experiments/m04/warning_preview.py --yolo-stride 2 --require-resolution 640x480 --warmup 15 --seconds 60
.venv/bin/python -B experiments/m04/warning_preview.py --yolo-stride 2 --require-resolution 640x480 --audio --warmup 15 --seconds 60
.venv/bin/python -B experiments/m04/warning_preview.py --yolo-stride 2 --require-resolution 640x480 --no-render --warmup 15 --seconds 60
```

Chỉ đối chiếu các lượt có cùng độ phân giải thực nhận, `completed: true` và đo đủ 60 giây. Guard dừng lượt nếu camera trả độ phân giải sai hoặc đổi độ phân giải trong phiên đo. Lượt bị dừng báo `resolution_error` và trạng thái chưa hoàn tất. Camera dùng mode capture hiện có. Nếu máy trả kích thước khác, kiểm tra cấu hình camera và chọn một kích thước thực nhận chung cho cả nhóm lượt trước khi lấy số đối chứng.

`yolo_inference_fps` đếm các lượt gọi YOLO trong cửa sổ đo, kể cả lượt trả empty hoặc lỗi. `stage_ms.yolo_refresh_interval` đo từ capture nguồn YOLO trước đến capture nguồn YOLO kế tiếp trong cùng nguồn. `stage_ms.yolo_capture_to_engine` chỉ tính các frame gọi YOLO. `process_cpu_pct_one_core` là CPU của tiến trình preview và các thread của nó, lấy 100% làm một lõi. Xem riêng số lượt launch khi đối chiếu audio. Sàn preview là 10 FPS, mục tiêu 15 FPS và capture-to-engine p95 dưới 500 ms. No-render chỉ dùng để đối chiếu processing FPS.

## TASK 010.2 — Kiểm chứng mặc định và chốt M04

Chạy toàn bộ regression từ gốc repository. Test CLI kiểm tra mặc định stride 2, hai lựa chọn tường minh và mặc định stride 3 của `AIConfig()`. Giữ các test về biên freshness, UNKNOWN, event, cooldown và hủy âm. Kết quả cuối **100/100 PASS** và `git diff --check` PASS.

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m unittest discover -s backend/tests
git diff --check
```

M04 dùng các trial và benchmark TASK 010.1 đã được Reviewer duyệt. Cả ba lượt benchmark nghiệm thu hoàn tất ở 640×480 với warm-up 15 giây và ít nhất 60 giây đo. Preview stride 2 bật âm đạt 12,29 FPS và capture-to-engine p95 123,07 ms. Lượt này qua sàn 10 FPS và p95 dưới 500 ms, còn mục tiêu 15 FPS chưa đạt. Kết quả reset ghi theo số đếm từng lượt. [Bằng chứng và giới hạn](M04_ACCEPTANCE_REPORT.md)

Khi cần kiểm tra tập trung cho một hồi quy mới, dùng đúng ca liên quan. Từ Terminal macOS, hai lệnh sau chạy cấu hình mặc định hiện hành và cấu hình đối chứng ở cùng điều kiện camera.

```sh
.venv/bin/python -B experiments/m04/warning_preview.py --audio --require-resolution 640x480
.venv/bin/python -B experiments/m04/warning_preview.py --audio --yolo-stride 3 --require-resolution 640x480
```

## TASK 011 — Monitoring service và SQLite history

Chạy từ gốc repo với database tạm, camera giả, detector giả và player giả:

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m unittest backend.tests.test_event_history backend.tests.test_monitoring_service -v
.venv/bin/python -B -m unittest discover -s backend/tests
git diff --check
```

Kiểm tra schema đúng năm cột, trùng ID giữ nguyên bản ghi, đọc lại sau mở DB và từ chối dữ liệu sai. Kiểm tra start/stop lặp, một owner, hiệu chỉnh trên owner thread, stride 2, chỉ ghi END, duration monotonic và timestamp của deadline khi tick xử lý trễ. Lỗi khởi tạo hoặc ghi SQLite, queue đầy và flush quá hạn phải báo suy giảm lịch sử. Nhận diện và audio vẫn tiếp tục khi lỗi nằm ở tầng lưu trữ.

Stop trả về sau lần thử flush có thời hạn. Xem trạng thái persistence để phân biệt kết thúc owner với việc mất hoặc chậm ghi lịch sử. Khi camera chưa xác nhận release, service giữ chốt ownership và báo lỗi thay vì tạo thêm camera owner.

## TASK 012 — REST và MJPEG localhost

Từ gốc repo, cài layer test API riêng và giữ các phiên bản AI theo lock:

```sh
.venv/bin/python -B -m pip install --only-binary=:all: \
  -c backend/requirements-ai.lock.txt -r backend/requirements-api-test.lock.txt
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m unittest backend.tests.test_backend_api -v
.venv/bin/python -B -m unittest discover -s backend/tests
git diff --check
```

Test HTTP và multipart dùng service giả, frame tổng hợp và SQLite tạm. Kiểm tra import chưa tạo monitoring service, lifespan tạo đúng một service và gọi cleanup khi thoát, các trạng thái HTTP khi start/stop/calibrate, serialized raw và temporal, giới hạn history và lịch sử suy giảm. Test stream xác minh cùng một phần JPEG được gửi cho nhiều client, client chậm bỏ frame trung gian, client ngắt kết nối để các client khác tiếp tục, và stream kết thúc khi dừng hoặc mất frame. Smoke Uvicorn trên cổng loopback tạm xác minh startup, idle HTTP và shutdown với history tạm. Thử nghiệm này không cần webcam.

## TASK 013 — Dashboard frontend

Từ gốc repo, chạy:

```sh
npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run typecheck
npm --prefix frontend run build
MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib" .venv/bin/python -B -m unittest discover -s backend/tests
git diff --check
```

Vitest kiểm tra REST, polling không chồng request, phản hồi cũ đến sau lệnh dừng, phục hồi kết nối, phân biệt tín hiệu thô với trạng thái theo thời gian và việc đọc/retry/hủy MJPEG.

Kiểm tra bốn trang ở 884×470 và ở desktop từ 1280×720. Đối chiếu layout camera/trạng thái, vị trí điều khiển, điều hướng bàn phím và nhãn trạng thái. Smoke với backend cục bộ kiểm tra mở camera, chờ khung hình, hiệu chỉnh, dừng, lỗi nguồn/mất kết nối và tải lại lịch sử. Đối chiếu số liệu hiển thị với các snapshot và bản ghi thật của API.

## TASK 013.1 — Chờ JPEG đầu tiên

Regression kiểm tra request mở lúc starting, JPEG hết hạn trong lúc encode, timeout 4 giây, Stop trong lúc chờ và shutdown. Gọi Health và điều khiển monitoring trong lúc request MJPEG chờ. Sau Stop, xác minh request cũ kết thúc và request mới nhận JPEG của phiên mới.

Reviewer đã xác minh camera trên Cốc Cốc. Trình diễn chính thức dùng Chrome hoặc Cốc Cốc. Safari vẫn thiếu hình ảnh và kế hoạch TASK 013.2 đã hủy. Việc xác minh Stop → Start lại trên Cốc Cốc, âm báo B01/B02 và vận hành liên tục thuộc M07. [Kết quả nghiệm thu M06](M06_ACCEPTANCE_REPORT.md) · [Ca kiểm thử còn mở](M07_HANDOFF.md)
