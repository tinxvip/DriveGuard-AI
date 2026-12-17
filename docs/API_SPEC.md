# API contract TASK 012

Backend chạy ở `http://127.0.0.1:8000`. Lifespan tạo một `MonitoringService` và một JPEG producer. Camera mở khi nhận Start. Các phản hồi lỗi JSON có dạng `{"detail":"..."}`, còn lỗi validation dùng danh sách chi tiết của FastAPI.

| Method | Path | Kết quả |
| --- | --- | --- |
| GET | `/api/health` | `200` với `status`, `monitoring_phase` và `persistence`. Health phản ánh ứng dụng đang đáp ứng, persistence có cờ riêng. |
| POST | `/api/monitoring/start` | `202` cho yêu cầu mới, `200` nếu đã khởi động hoặc đang chạy, `409` khi đang dừng, `503` khi service báo lỗi. Body thành công là snapshot. |
| POST | `/api/monitoring/stop` | `200` khi owner đã dừng, kể cả stop lặp lúc idle. `202` nếu stop còn chạy sau hạn chờ, `503` nếu service báo lỗi như camera chưa release. Snapshot có kết quả persistence riêng. |
| POST | `/api/monitoring/calibrate` | `202` khi yêu cầu đã vào owner thread. `409` khi monitoring chưa chạy hoặc đang dừng, `503` khi service lỗi. Đọc `calibrated` qua snapshot để biết kết quả. |
| GET | `/api/monitoring/status` | `200` với snapshot hiện tại. |
| GET | `/api/video/stream` | Khi starting hoặc running, chờ tối đa 4 giây để gửi JPEG hợp lệ đầu tiên với `200` và `multipart/x-mixed-replace; boundary=frame`. `409` lúc idle hoặc stopping. `503` nếu hết thời gian chờ hoặc camera lỗi. |
| GET | `/api/events?limit=50` | `200` với `{"items":[...]}`, mới nhất trước. `limit` từ 1 đến 200, sai phạm vi trả `422`. SQLite không đọc được trả `503`. |

Snapshot có `phase`, `source`, `error`, `calibrated`, `elapsed_seconds`, `confirmed_events`, `completed_events`, `alert_intents` và `raw_frame_sequence`. `behaviors` luôn gồm B01–B04 với `behavior_code`, `raw_signal`, `raw_reason`, `temporal_state`, `temporal_reason`, `yes_duration_seconds` và `event_id`. Khi raw frame chưa có hoặc hết hạn, `raw_frame_sequence` là null và `raw_signal` là `UNKNOWN`.

`audio` có `enabled`, `queued`, `active` và `latest`. Bản ghi active/latest mang intent ID, event ID, hành vi, trạng thái phát và reason nếu có. Playback dùng audio backend M04. `persistence` có `ready`, `degraded`, `pending`, `lost_events` và `last_error`. Lỗi SQLite ảnh hưởng truy vấn lịch sử và cờ persistence, recognition và audio vẫn tiếp tục.

History gồm `id`, `behavior_code`, `started_at`, `ended_at`, `duration_ms`. Timestamps dùng UTC, frontend có thể hiển thị theo giờ địa phương. Stream dùng header `Cache-Control: no-store` và kết thúc khi monitoring dừng hoặc mất frame. Mỗi client lấy JPEG mới nhất, nên có thể bỏ qua frame trung gian.

Thời hạn chờ JPEG đầu tiên độc lập với giới hạn tuổi của frame là 250 ms. Khi JPEG hết tuổi, request đang chờ có thể nhận JPEG mới trong cùng phiên nếu còn thời gian. Stop, lần Start mở phiên mới và shutdown hủy lượt chờ thuộc phiên cũ. Các API điều khiển vẫn xử lý trong lúc request MJPEG chờ.

M06 dùng REST polling, MJPEG và history trên cùng origin qua proxy dev. Các trạng thái `starting`, `stopping`, `UNKNOWN` và lỗi lịch sử cần được hiển thị riêng. WebSocket, xóa lịch sử, thống kê nhiều phiên và API cấu hình đầy đủ chờ phạm vi riêng.

Phạm vi đã xác minh và các giới hạn khi dùng contract này được ghi trong [hồ sơ nghiệm thu M05](M05_ACCEPTANCE_REPORT.md).
