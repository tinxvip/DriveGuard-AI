# SQLite schema
monitoring_sessions: id INTEGER PK, started_at UTC ISO, ended_at nullable, status (running/stopped/error), duration_seconds nullable.
distraction_events: id PK, session_id FK, behavior_type enum PHONE_USAGE/PHONE_CALL/LOOKING_AWAY/DROWSINESS, started_at, ended_at nullable, duration_seconds nullable, alert_count >=1, confidence nullable (không gán confidence YOLO thành confidence hành vi).
system_settings: key PK, value JSON, value_type, updated_at UTC.
Index events(started_at), events(behavior_type,started_at), events(session_id). FK enabled. Transaction khi ghi; session DB riêng mỗi thread. Xóa event không xóa session; không xóa event đang hoạt động (409). Khôi phục phiên dang dở khi restart, đánh dấu error. Hiển thị giờ địa phương; không lưu video.
