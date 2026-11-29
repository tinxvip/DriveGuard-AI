# Test plan
Unit: EAR geometry, pose thresholds, phone proximity, B02 precedence, monotonic timing, brief blink, missing/stale observations, cooldown and event dedup. Integration: start/stop twice, camera denied/disconnected, model load fail, DB persistence, filters, delete active event rejected, settings validation, WS reconnect, MJPEG, shutdown. UI: four routes, loading/empty/error/unknown, sound permission, keyboard, real data. AI evaluation: consented live enactments in simulation or while parked, with timestamp labels and metrics only; include normal, phone use/call, head turn, eye closure, glasses, lighting, occlusion; separate tuning and test by person/session where possible. Label per behavior with timestamps; report per-class precision/recall/F1, support, multi-label confusion per class, false alarms per minute, FPS, processing latency and alert latency separately. Record hardware, resolution, versions, sample counts and limitations. Targets F1>=0.85, 10–15 FPS, processing <500ms; report actual even if below target. No fabricated results.


## Kiểm tra dependency M01

Chạy smoke test trong hai venv thử riêng theo [báo cáo M01](M01_VALIDATION_REPORT.md). Kiểm tra import, MediaPipe Tasks API, chuyển đổi NumPy ↔ tensor, NMS trên CPU, ONNX Runtime CPU provider, một distribution cung cấp `cv2` và `pip check`. Giai đoạn này giới hạn ở kiểm tra package và API.

## Đo POC M02

Đo FPS preview và inference riêng. Sàn preview dự kiến là 10 FPS, mục tiêu là 15 FPS. Đo p95 từ khi nhận frame đến khi có kết quả xử lý, mục tiêu dưới 500 ms. Khi thiếu quan sát hoặc kết quả quá hạn, detector chuyển `UNKNOWN` và reset bộ đếm xác nhận. Kịch bản các milestone tiếp theo kiểm tra đóng event khi mất quan sát, đóng B01 khi chuyển B02, xác nhận B02 theo ngưỡng riêng và cooldown mặc định 5 giây theo từng hành vi.
