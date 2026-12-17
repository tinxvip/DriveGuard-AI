# M05 — Nghiệm thu và bàn giao

Reviewer phê duyệt **APPROVED WITH KNOWN LIMITATIONS**. M05 hoàn thành với trạng thái **COMPLETED WITH KNOWN LIMITATIONS**. TASK 011 cung cấp monitoring service và lịch sử SQLite. TASK 012 nối REST và MJPEG trên localhost. Cấu hình nhận diện M03 và chính sách cảnh báo M04 giữ nguyên.

## Smoke thủ công

| Ca | Kết quả theo Reviewer |
| --- | --- |
| Khởi động backend | PASS |
| Start monitoring | PASS |
| Stream MJPEG trên trình duyệt | PASS sau khi khởi động lại |
| Lưu lịch sử | PASS với hai event B04 |
| Stop monitoring và giải phóng camera | PASS |

Snapshot cuối có 2 event xác nhận, 2 event hoàn tất, `pending = 0`, `lost_events = 0` và `degraded = false`. Bằng chứng lưu lịch sử trong lượt này chỉ bao phủ B04. B03 chưa được xác minh trong lượt smoke. Trạng thái audio cuối là `dropped` với reason `event_closed`. Lượt smoke chưa xác minh độc lập việc nghe đủ âm báo.

## Kiểm chứng kỹ thuật và giới hạn

- **125/125 automated tests PASS**, gồm regression M03/M04, SQLite, service, REST và MJPEG. `pip check` và `git diff --check` PASS. [Cách tái hiện](TEST_PLAN.md#task-012--rest-và-mjpeg-localhost)
- Bằng chứng MJPEG ghi nhận lượt thành công sau restart. Lượt smoke chưa có số đo FPS hoặc latency qua HTTP và chưa xác định nguyên nhân cần restart.
- Lịch sử chỉ lưu event đã có `END`. Event chưa kết thúc hoặc dữ liệu chưa commit có thể mất khi tiến trình dừng đột ngột. Khi hàng đợi đầy hoặc lỗi ghi, snapshot báo trạng thái persistence suy giảm.
- Kết quả xác minh áp dụng cho prototype thử nghiệm tại bàn. Các known limitations nhận diện và audio vẫn được ghi trong [hồ sơ M03](M03_ACCEPTANCE_REPORT.md) và [hồ sơ M04](M04_ACCEPTANCE_REPORT.md).

## Bàn giao cho M06

Dashboard dùng REST polling cho trạng thái, MJPEG cho preview và danh sách event hoàn tất cho History. Hiển thị riêng raw và temporal state, trạng thái audio và cảnh báo lịch sử suy giảm. Khi stream kết thúc do mất frame hoặc Stop, dùng status để quyết định khi nào kết nối lại. [API contract](API_SPEC.md) · [Kiến trúc](ARCHITECTURE.md) · [Cách chạy backend](SETUP.md#backend-localhost--task-012)

[Kết quả nghiệm thu M06](M06_ACCEPTANCE_REPORT.md).
