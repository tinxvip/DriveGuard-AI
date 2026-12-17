# M07 — Bàn giao kiểm tra tích hợp và ổn định

M06 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS**. Môi trường kiểm tra ưu tiên Cốc Cốc hoặc Chrome, với backend và frontend trên localhost. [Hồ sơ M06](M06_ACCEPTANCE_REPORT.md) · [Cách chạy](SETUP.md#dashboard-localhost--task-013)

## Vấn đề cần xác minh

| ID | Hiện tượng | Bằng chứng cần đối chiếu |
| --- | --- | --- |
| BUG-01 | Dashboard hiển thị cảnh báo B01/B02 nhưng người dùng không nghe âm báo | Ghi cách khởi động backend, cờ `--audio`, `audio.enabled`, event ID, alert intent ID và trạng thái/reason audio. Đối chiếu thời điểm xác nhận, phát hoặc hủy và thời điểm người dùng nghe thực tế. |
| BUG-02 | Bộ đếm thời gian B01/B02 bị reset | Đối chiếu `raw_frame_sequence`, raw signal/reason, temporal state/reason, thời lượng YES, nguồn và event ID trước/sau reset. Phân biệt chuyển trạng thái từ engine với gián đoạn polling hoặc kết nối. |
| BUG-03 | Safari không hiển thị MJPEG | **Deferred**. TASK 013.2 đã hủy. Ghi nhận như giới hạn trình duyệt trong M07 và buổi trình diễn. |

Với BUG-01, kiểm tra riêng event đã xác nhận, alert intent, trạng thái player và âm nghe được. Với BUG-02, kiểm tra riêng gián đoạn bằng chứng, raw NO/UNKNOWN và hành vi ưu tiên B02 theo chính sách hiện có. Chỉ kết luận nguyên nhân khi có dấu vết khớp.

## Các ca tích hợp còn mở

1. Truy một ca B01 hoặc B02 từ **Camera → AI Core → Temporal Engine → Audio**. Đối chiếu snapshot cùng event ID tại REST và Dashboard. Theo event END tới SQLite rồi đối chiếu ID và thời lượng trong lịch sử. SQLite nhận event hoàn tất từ backend. Dashboard đọc kết quả qua API.
2. Xác minh **Start → Stop → Start lại** trên Cốc Cốc. Kiểm tra stream ở cả hai cổng đóng khi Stop, backend về idle, camera được giải phóng và phiên mới mở được trong cùng tiến trình. Kiểm tra thêm restart tiến trình backend và truy vấn lại lịch sử event hoàn tất. Kiểm tra dấu hiệu tài nguyên chưa giải phóng và việc ghi lịch sử trùng hoặc thiếu.
3. Chạy liên tục ở bàn trên Chromium. Ghi thời lượng thực tế, các lần mất/khôi phục stream, sự kiện B01/B02, trạng thái audio và persistence, cùng trạng thái sau lần Stop cuối. Ghi rõ ca nào chưa tái hiện và ca nào chưa kiểm tra.

Thu thập timestamp, mã hành vi, reason, ID và số liệu. Giữ khung hình và dữ liệu landmark trong bộ nhớ. Giữ nguyên ngưỡng và chính sách hiện có trong lượt tái hiện. Phương án sửa thuộc lượt duyệt M07 riêng.
