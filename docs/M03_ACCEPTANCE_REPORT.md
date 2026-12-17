# TASK 006 — Nghiệm thu kỹ thuật M03

**M03 — COMPLETED WITH KNOWN LIMITATIONS.** Project Reviewer đã nghiệm thu tại TASK 007. Các phần TASK 006 và TASK 006.1 bên dưới ghi lại kết quả tại thời điểm kiểm thử. Đây là prototype đồ án, chưa được xác minh trong điều kiện lái xe thực tế.

## Audit và runtime

Repo bắt đầu sạch trên main tại 90f611c. POC M02, model và dependency lock giữ nguyên. Kiểm tra .venv/bin/python cho CPython 3.11.18 x86_64. pip check đạt và freeze khớp lock. cv2 chỉ do opencv-contrib-python cung cấp. Torch/Torchvision, Ultralytics và opencv-python vắng mặt. ONNX Runtime có CPUExecutionProvider. Ba model resolve theo AIConfig và khớp SHA-256 đã ghi nhận.

## Kiểm thử, model và hồi quy

- Smoke foundation đã chạy inference thật, ghi 13 quan sát mỗi detector. Bbox, confidence, landmark và phép quay dẫn xuất khớp M02 với sai lệch quan sát 0 trên fixture.
- Smoke pipeline VIDEO khớp **60/60 tín hiệu trong 15 frame** trên cùng model/cấu hình/timestamp/calibration. Bbox, confidence, landmark, EAR, raw/relative pose và khoảng cách đạt tolerance 0,001 pixel cho tọa độ và 0,00001 cho các giá trị còn lại. Có 3 frame ưu tiên B02, 9 frame YOLO rỗng và 7 frame tất cả UNKNOWN. Tỷ lệ khớp tham chiếu chỉ là kiểm tra hồi quy.
- Contract M03 cố ý phân loại đầu vào lỗi, TTL inclusive và JSON công khai riêng. Lượt đối chiếu không phát hiện lỗi hồi quy thuật toán. Harness được bổ sung đo warm-up, resource và timing theo yêu cầu kiểm thử.

## Camera và manual verification

Harness chạy qua AI Core mới và dùng camera owner AVFoundation của M02. Cả năm vòng đều xử lý và hiển thị frame rồi giải phóng camera trước vòng sau. **5 mở trực tiếp, 0 recovery, 0 thất bại.**

| Vòng | Resolution | Đến frame đầu (ms) |
|---:|---|---:|
| 1 | 640×480 | 2219,65 |
| 2 | 640×480 | 2103,55 |
| 3 | 640×480 | 2075,44 |
| 4 | 640×480 | 2111,04 |
| 5 | 640×480 | 2075,93 |

Ở thời điểm TASK 006, TC01–TC14 và các số đo pose/EAR trực tiếp còn chờ người dùng. [Kịch bản thủ công](TEST_PLAN.md#manual-verification-m03--task-006) · [Lệnh chạy](SETUP.md#kiểm-thử-và-benchmark-m03--task-006)

## Benchmark chính thức

Ba lượt liên tiếp trên .venv, debug tắt và cùng baseline. Lượt 3 dùng độ phân giải gốc sau recovery, nên so sánh với hai lượt 640×480 cần tính đến khác biệt về nguồn.

| Lượt | Resolution | Warm-up / đo (s) | Capture FPS ước lượng | Processing / Preview FPS | Inference YOLO / Face / Hand FPS | Processing p50 / p95 (ms) | Bỏ frame | Recovery |
|---:|---|---|---:|---|---|---|---:|---|
| 1 | 640×480 | 15.07 / 60.04 | 29.96 | 14.99 / 14.99 | 5.00 / 14.99 / 14.99 | 65.59 / 108.76 | 899 | Mở trực tiếp |
| 2 | 640×480 | 15.05 / 60.03 | 29.93 | 14.41 / 14.41 | 4.80 / 14.41 / 14.41 | 67.69 / 110.93 | 932 | Mở trực tiếp |
| 3 | 1280×720 | 15.01 / 60.06 | 28.96 | 12.75 / 12.75 | 4.26 / 12.75 / 12.75 | 66.23 / 111.22 | 973 | Có, 5551 ms đến frame đầu |

| Lượt | Inference p50/p95 YOLO (ms) | Face (ms) | Hand (ms) | Tuổi p95 YOLO / Face / Hand (ms) | CPU % một lõi | Peak RSS (MiB) |
|---:|---|---|---|---|---:|---:|
| 1 | 43.63 / 48.20 | 12.04 / 21.31 | 25.60 / 37.14 | 225.95 / 108.76 / 108.76 | 138.60 | 320.37 |
| 2 | 41.98 / 48.34 | 12.06 / 21.43 | 26.35 / 37.86 | 237.94 / 110.93 / 110.93 | 136.51 | 320.50 |
| 3 | 43.16 / 48.37 | 13.91 / 23.44 | 17.44 / 32.22 | 256.33 / 111.22 / 111.22 | 135.59 | 320.26 |

Tất cả đạt sàn 10 FPS và processing p95 dưới 500 ms. Cả ba dưới mục tiêu 15 FPS theo giá trị chưa làm tròn. Lượt 3 tái hiện fallback thực 1280×720. Capture FPS và số frame bỏ qua là ước lượng theo sequence của camera owner trong cửa sổ đo. Preview và processing có cùng số đếm vì trình chạy hiển thị một lần trên mỗi frame xử lý. CPU là mức sử dụng trung bình của tiến trình tính theo một lõi. Peak RSS tính cho toàn vòng đời tiến trình, gồm khởi tạo và warm-up. Các giá trị peak riêng lẻ chưa chứng minh tình trạng memory leak. Log gốc ở .m03-runtime/acceptance/benchmark-1.log đến benchmark-3.log.

## Lifecycle và lỗi

**25/25 unittest PASS** trên .venv, gồm 19 test baseline và 6 test bổ sung. Test giả lập kiểm tra nhiều vòng initialize/process/close, cleanup khi khởi tạo một phần thất bại, xử lý inference lỗi và chỉ đánh UNKNOWN đối với tín hiệu phụ thuộc, từ chối dùng pipeline đã đóng, xóa cache qua interrupt và recovery camera gọi lại mà bỏ yêu cầu độ phân giải. C/D/Q đã qua test dispatch và panel render được ở 640×480 lẫn 1280×720. Việc bấm phím trực tiếp và hành vi qua webcam thuộc phần thủ công.

Smoke vòng đời model thật đạt ba phiên bằng ảnh công khai, lần lượt 640×480, 1280×720, 640×480. Mỗi phiên xác minh VIDEO timestamp 10000 → 10001 ms cho Face/Hand, dù hai capture cùng một mili giây. Calibrate/reset/interrupt hoạt động, không còn cache cũ, trả UNKNOWN, close idempotent và process sau close bị từ chối. JSON strict serialize được. Peak RSS khoảng 274,49 MiB trong smoke lifecycle.

Lần đầu của smoke vòng đời kéo giãn ảnh chân dung và không phát hiện được mặt. Sửa cách tạo fixture để giữ tỷ lệ bằng padding, sau đó cả ba phiên đạt. Không thay detector, thuật toán hay ngưỡng để qua kiểm thử. Log đầu và log chạy lại được lưu trong thư mục ignore.

## Giới hạn và quyết định

Các giới hạn M02 vẫn áp dụng. B01 có thể chập chờn khi nghiêng phone hoặc ngón cái bị che, hình học 2D chỉ gợi ý tiếp xúc. B03 đo hướng đầu. B04 phản ánh nhắm mắt tức thời. Neutral calibrated pitch từng lệch 6–7°. Recovery có thể trả 1280×720. F1 và độ chính xác khi lái xe thực tế chưa được đánh giá. Prototype chưa được chứng nhận làm hệ thống an toàn ô tô.

Đã đạt các kiểm tra kỹ thuật runtime, hồi quy, vòng đời, recovery thực, benchmark theo sàn và hợp đồng công khai. Tại TASK 006, TC01–TC14 còn chờ người dùng và Project Reviewer. M04 mới có kế hoạch, xem [bàn giao kỹ thuật](M04_HANDOFF.md).

## TASK 006.1 — Điều chỉnh phạm vi và điều tra B01

Kết quả manual M03 do người dùng báo sau TASK 006 gồm **12/14 PASS, TC04 và TC06 INTERMITTENT, 0 FAIL** ở lần đầu. Lần thử lại không còn ghi nhận vấn đề TC04. B01 vẫn chập chờn, đặc biệt khi phone hơi nghiêng. Chưa có bảng kết quả đầy đủ cho lần thử lại. Các số liệu ở phần benchmark và các ghi nhận lịch sử được giữ nguyên.

Camera tập trung vào tài xế, mặt và vùng tay quan sát được. Phone ở yên ngựa hoặc ngoài vùng quan sát nằm ngoài phạm vi. TC01–TC02 chuyển sang negative regression, không còn là ca nghiệm thu bắt buộc. Tiếp tục bảo toàn kiểm tra chống báo nhầm và bốn hành vi B01–B04. [Phạm vi](PROJECT_SCOPE.md)

| Nhóm nguyên nhân cần phân biệt | Dữ liệu chẩn đoán |
|---|---|
| YOLO không còn bbox | Signal reason phone_empty hoặc phone_unavailable, detection count, accepted confidence và validity/age. |
| Hand mất dữ liệu | Hand validity/age, hand count và grip reason thumb_missing hoặc finger_missing. |
| Grip từ chối | Giao vùng, khoảng cách chuẩn hóa, distal points ngoài margin hay hướng đối diện không đạt. |
| TTL hoặc cadence | Age và trạng thái valid, stale, invalid hoặc failed theo detector. YOLO giữ cadence mỗi ba frame xử lý, bbox rỗng thay cache cũ. |
| B02 ưu tiên | Reason b02_priority ở B01 đi cùng B02 YES. |

Mẫu tổng hợp giữ nguyên landmark và khoảng cách 0, thay chiều rộng bbox 81 → 79 pixel ở chiều cao 100 pixel. Kết quả grip đổi từ YES sang NO vì đối diện chỉ theo trục dài. Che hai điểm ngón cái trong mẫu trả UNKNOWN. Đây là bằng chứng về độ nhạy của quy tắc, chưa chứng minh nguyên nhân của TC06 thực tế. Chưa có cơ sở để nới grip hoặc thay threshold/TTL/cadence. Chỉ xem xét bằng chứng thay thế khi cùng cảnh cho thấy grip bị loại với bbox/tay hợp lệ và phương án giữ được các ca âm trên bàn/tay đặt sát. [Lệnh và kịch bản thu diagnostic](TEST_PLAN.md#diagnostic-b01-và-điều-chỉnh-phạm-vi--task-0061)


### Smoke chẩn đoán và hồi quy

Smoke webcam 640×480 trong 8,01 giây ghi **54 YES, 55 NO, 1 UNKNOWN**, **6 lần đổi tín hiệu** và **chuỗi YES quan sát dài nhất 3,098 giây**. Trong một đoạn, B01 chuyển YES → NO → YES với phone/face/hand đều VALID và có một bbox phone cùng một tay; reason NO lần lượt ghi nhận no_opposing_distal_points và distal_points_outside_margin ở hai lần chuyển. Điều đó xác định grip là tầng từ chối trong các mẫu này, nhưng không có nhãn thao tác theo frame để kết luận đó là từ chối nhầm hoặc quy nguyên nhân của TC06. Đầu lượt cũng có phone_empty và face_scale_unavailable.

Unit test đạt **27/27**. Regression VIDEO với M02 đạt **60/60 tín hiệu trên 15 frame**, gồm B02 ưu tiên và UNKNOWN. Giữ nguyên quyết định grip, B02–B04 và baseline runtime. Smoke bật debug và diagnostic đạt **13,73 FPS**, p95 **110,79 ms**. Đây là phép kiểm tra đường chẩn đoán, không thay ba lượt benchmark chính thức của TASK 006 và không phải so sánh trước/sau có kiểm soát. M03 tiếp tục chờ diagnostic theo kịch bản có nhãn và review kết quả nghiệm thu.

## TASK 007 — Promotion B01/B02 và bằng chứng closeout

**Trạng thái M03: COMPLETED WITH KNOWN LIMITATIONS.** Reviewer đã nghiệm thu closeout và chấp thuận luật mặc định TASK 006.4 cùng các giới hạn bên dưới. Reviewer không yêu cầu lặp lại Group C hoặc 12 ca manual A/B. Candidate A gốc được giữ dưới dạng legacy có thể chọn tường minh. Candidate B của TASK 006.2 và Mini Pilot V1 đều NOT ADOPTED.

### Manual TASK 006.4 trước promotion

Log `m03-0064-final-20261217-181711-20576.log` có 12/12 trial hoàn chỉnh và 1.644 lượt đánh giá. Hai cột dùng cùng observation. Các frame liên tiếp có tương quan, nên đây là số đo trong buổi thử.

| Chỉ số | Candidate A legacy | TASK 006.4 |
| --- | ---: | ---: |
| B01 YES trong tám ca dương | 604/1.106 | 850/1.106 |
| Ca dương B01 có YES liên tục ≥ 2 giây | 6/8 | 7/8 |
| B02 YES trong các ca B01 | 256 | 71 |
| Gọi tai trái, lượt B02 YES / chuỗi YES dài nhất | 109 / 8,581 giây | 109 / 8,581 giây |
| Gọi tai phải, lượt B02 YES / chuỗi YES dài nhất | 111 / 7,309 giây | 111 / 7,309 giây |

Số lượt B02 nhận nhầm trong các ca B01 giảm 72,3%. Group C được Project Owner xác nhận PASS trước đó. Benchmark `m03-0064-final-benchmark-20261217-182706-20576.log` có 640×480, warm-up 15,03 giây, cửa sổ đo 60,04 giây, preview 19,85 FPS, processing p50 45,73 ms và p95 89,25 ms. Đây là lượt có `compare_phone_rules: true` và `completed: true`. Smoke legacy trước promotion ghi 60 tín hiệu trên 15 frame.

### Kiểm chứng sau promotion

- **43/43 unit test đạt**, gồm 42 test hiện có và một test xác nhận default pipeline chạy đúng một bộ luật và công bố kết quả TASK 006.4. Test đối chiếu xác nhận public output giữ nguyên khi bật thêm legacy, cùng số lượt YOLO, các ca cached/stale/empty và reset nguồn.
- **Legacy smoke đạt 60/60 tín hiệu** trên 15 frame đối chiếu M02. **Smoke mặc định đạt trên cùng 15 frame**, đối chiếu 30 tín hiệu B03/B04, kiểm tra scheduling, UNKNOWN, VALID empty và B02 priority. Ba lượt B02 công bố reason `phone_same_lateral_ear_both_frames`, xác nhận nhánh mới chạy trên fixture thật.
- Hai lệnh smoke dừng khi tạo OpenGL trong sandbox. Chạy lại ngoài sandbox trên Mac với OpenGL Intel 2.1 đều exit 0. Không chạy lại webcam hoặc Group C trong TASK 007.

### Giới hạn giữ lại khi nghiệm thu

- Phone nằm ngang còn không đạt 2 giây. Chuỗi raw B01 YES dài nhất chỉ 0,144 giây.
- TC08 phone gần má phải vẫn có raw B02 YES sai liên tục tối đa 4,387 giây.
- Ca tay gần tai không phone phát sinh ba lượt B01 YES mới, chuỗi dài nhất 0,121 giây.
- Hình học 2D có thể nhầm phone gần má với phone áp tai. Accuracy/F1 tổng quát và khả năng hoạt động khi lái xe thực tế chưa được xác minh.

Reviewer chấp thuận các giới hạn trên trong quyết định nghiệm thu M03. Hồ sơ kỹ thuật đã sẵn sàng để chuyển sang lập kế hoạch triển khai Warning Engine ở M04. [Bàn giao Warning Engine](M04_HANDOFF.md)
