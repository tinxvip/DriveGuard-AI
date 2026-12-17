# M04 — Nghiệm thu TASK 010.2

**COMPLETED WITH KNOWN LIMITATIONS.** Reviewer quyết định **CONDITIONAL GO** và chọn YOLO stride 2 làm mặc định cho preview giám sát M04 sau khi chạy hồi quy cuối. `--yolo-stride 3` vẫn dùng để đối chiếu. AI Core M03 giữ mặc định stride 3. M05 chờ lượt duyệt kế hoạch riêng.

## Cấu hình được nghiệm thu

M04 nhận `FrameResult` từ AI Core, xác nhận hành vi theo monotonic clock, quản lý vòng đời event và phát alert intent cho worker audio offline. Ngưỡng xác nhận B01/B02/B03/B04 là **2/2/3/1,5 giây**, cooldown **5 giây theo hành vi**, continuity **250 ms** và TTL phone/face/hand **350/250/250 ms**. Geometry, model weights, dependency lock và hợp đồng dữ liệu giữ nguyên. WAV hai âm và chính sách dedup, queue, mute và hủy khi event đóng giữ theo TASK 009/010. [Bàn giao kỹ thuật](M04_HANDOFF.md)

## Xác minh thủ công

| Hành vi | YES liên tục dài nhất | START | Alert intent | Reset `stale_evidence` |
| --- | ---: | ---: | ---: | ---: |
| B01 | 9,198 giây | 8 | 6 | 49 |
| B02 | 4,778 giây | 4 | 4 | 7 |

Bảng ghi số liệu TASK 010.1 do Reviewer xác nhận cho các ca dương đại diện. Hai hành vi vượt ngưỡng xác nhận 2 giây và có alert intent. B03 cooldown, UNKNOWN và âm báo mới đã được Project Owner xác nhận PASS ở TASK 010. Lượt closeout sử dụng kết quả đó và chạy lại hồi quy tự động.

Đối chiếu cục bộ xác nhận toàn bộ dòng B02 từ `logs/m04/task0101-b02-20261217-214642-20576.log`. B01 trong bảng lấy từ số liệu Reviewer. Các log B01 hiện có gồm một lượt dừng khi camera trả 1280×720 thay cho 640×480, và một lượt riêng ở 640×480 lúc 23:08. Lượt riêng ghi B01 YES dài nhất 9,239 giây, 3 START và 5 alert intent. Các số này thuộc lượt riêng, được giữ tách khỏi bảng nghiệm thu.

## Benchmark đã hoàn tất

Cả ba lượt TASK 010.1 dùng webcam 640×480, warm-up 15 giây và có `completed: true`.

| Lượt | Thời gian đo (giây) | Preview FPS | Capture-to-engine p50 (ms) | Capture-to-engine p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Stride 3, mute | 60,031 | 15,41 | 59,28 | 108,58 |
| Stride 2, mute | 60,060 | 17,60 | 54,24 | 93,33 |
| Stride 2, bật âm | 60,027 | 12,29 | 79,91 | 123,07 |

Preview bật âm đạt sàn **10 FPS** và capture-to-engine p95 **dưới 500 ms**. Mục tiêu **15 FPS** với audio chưa đạt. Lượt bật âm ghi 9 intent và 9 lần launch player. Số liệu giữa các lượt phản ánh điều kiện từng lượt, gồm số lần phát và tải xử lý thực tế.

Các benchmark có trong ba log cục bộ `logs/m04/task0101-bench-stride3-20261217-214642-20576.log`, `logs/m04/task0101-bench-stride2-20261217-214642-20576.log` và `logs/m04/task0101-bench-audio-20261217-214642-20576.log`.

## Known limitations

- **Evidence vẫn hết hạn.** Reviewer ghi nhận 49 stale reset ở B01 và 7 ở B02. Đây là số đếm theo lượt. Tính tỷ lệ lỗi cần mẫu số và điều kiện thử tương đương.
- **Detection và grip vẫn có thể ngắt chuỗi.** Lượt B02 cục bộ có 8 reset `phone_empty`. Lượt B01 riêng có 11 reset `phone_empty`, 11 `no_opposing_contact` và 1 `grip_unavailable`. Các trường hợp này giữ nguyên ý nghĩa raw NO hoặc UNKNOWN theo evidence. Các giới hạn hình học của M03, gồm phone nằm ngang và phân biệt phone gần má với phone áp tai, vẫn được ghi trong [hồ sơ M03](M03_ACCEPTANCE_REPORT.md).
- **Âm có thể bị hủy sớm khi event đóng.** Lượt B02 cục bộ ghi bốn intent đã vào `playing`, rồi `dropped/event_closed` sau khi event đóng bởi `stale_evidence`. Các END đến sau intent khoảng 0,102–0,247 giây. Intent, launch player và việc nghe đủ hai âm là ba mốc riêng.
- **Phạm vi prototype.** Kết quả đến từ mô phỏng tại bàn trên webcam và máy Intel dùng kiểm thử. Khả năng hoạt động khi lái xe thực tế, accuracy và tỷ lệ nhận nhầm tổng quát vẫn chưa được xác minh.

## Hồi quy sau promotion

- **100/100 automated tests PASS**. Assertions xác minh mặc định stride 2 của preview, hai lựa chọn tường minh, và mặc định stride 3 của AI Core M03. Giữ các ca kiểm thử deadline, UNKNOWN, cooldown, event và audio hiện có.
- **`git diff --check` PASS**. SHA-256 của phone, face và hand model khớp baseline. AI Core và dependency lock giữ nguyên.
- Lệnh tái lập và quy trình kiểm thử tập trung nằm trong [Test plan TASK 010.2](TEST_PLAN.md#task-0102--kiểm-chứng-mặc-định-và-chốt-m04).
