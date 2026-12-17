# SQLite history

TASK 011 dùng Python `sqlite3` và một bảng `distraction_events`. Đường dẫn mặc định là `.driveguard/monitoring.sqlite3`, có thể thay bằng đường dẫn file khi tạo `EventHistory`. Toàn bộ thư mục mặc định được Git ignore.

| Cột | Kiểu và ý nghĩa |
| --- | --- |
| `id` | `TEXT PRIMARY KEY`, giữ nguyên ID event M04. |
| `behavior_code` | `TEXT`, một trong B01–B04. |
| `started_at` | `TEXT`, UTC ISO 8601 của thời điểm xác nhận. |
| `ended_at` | `TEXT`, UTC ISO 8601 của thời điểm END thực tế theo engine. |
| `duration_ms` | `INTEGER` không âm, tính từ chênh lệch timestamp monotonic. |

Chỉ `EventTransition.END` của event đã xác nhận tạo bản ghi. Service quy đổi hai timestamp monotonic sang UTC từ một cặp mốc lúc bắt đầu monitoring. `INSERT ... ON CONFLICT(id) DO NOTHING` giữ nguyên bản ghi đầu khi nhận lại ID. Index `(started_at DESC, id DESC)` phục vụ danh sách mới nhất trước. `list_recent_events(limit)` mặc định 50, cho phép 1–200.

Một writer nhận event qua hàng đợi hữu hạn. Recognition và audio tiếp tục khi SQLite lỗi hoặc queue đầy. `PersistenceStatus` báo schema đã sẵn sàng, số event đang chờ hoặc đang ghi, số event đã biết bị mất và lý do suy giảm gần nhất. Stop đưa END cuối vào hàng đợi rồi chờ flush với timeout. Lịch sử vẫn có thể thiếu khi SQLite lỗi, queue đầy hoặc tiến trình bị dừng trước commit.

Phiên hiện tại, event đang mở, số đếm và trạng thái audio ở bộ nhớ. Sau khi tiến trình dừng bất ngờ, event chưa có END chưa được ghi và queue chưa commit có thể mất. SQLite chỉ có năm trường trên. Camera frame, ảnh, video và landmark chỉ phục vụ xử lý trực tiếp.
