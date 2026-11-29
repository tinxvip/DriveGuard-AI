# API contract
JSON REST; lỗi {detail: string}; 400/422 input, 404 missing, 409 conflict, 503 camera/model unavailable. Start/stop idempotent; status phản ánh loading/error.
| Method | Path | Result |
|---|---|---|
|POST|/api/monitoring/start|session/status|
|POST|/api/monitoring/stop|session/status|
|GET|/api/monitoring/status|snapshot|
|GET|/api/video/stream|multipart MJPEG|
|GET|/api/events|items,total; filters behavior_type,from,to,page,page_size|
|GET|/api/events/{id}|event|
|DELETE|/api/events/{id}|204|
|DELETE|/api/events|204; only completed events|
|GET|/api/statistics|total_events,by_type,by_day,monitoring_seconds; from,to|
|GET|/api/settings|settings|
|PUT|/api/settings|validated settings|
|POST|/api/settings/reset|defaults|
|WS|/ws/monitoring|snapshot + alert identifiers|
Snapshot: monitoring, session_id, status, driver_visible, fps (nullable), active_behaviors [{type,duration,confirmed}], metrics {ear,yaw,pitch} nullable, timestamp, alert_id nullable. Settings: enabled per behavior, threshold_seconds per behavior, cooldown_seconds, sound_enabled, camera_index. Validate positive bounded thresholds; camera change only when stopped. WS reconnect with backoff, stale state UNKNOWN. Dates ISO UTC, ranges [from,to).
