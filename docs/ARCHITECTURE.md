# Kiến trúc
Modular monolith backend FastAPI, frontend React. Webcam→OpenCV→AI→behavior engine→temporal engine→shared latest result→MJPEG/WS, event logger SQLite. Một background worker sở hữu camera và model, buffer giới hạn, bỏ frame cũ, thread-safe snapshot. REST điều khiển, WS trạng thái và cảnh báo, MJPEG video. Một Uvicorn worker, localhost, CORS chỉ origin dev. Browser phát âm thanh sau thao tác Start; xử lý autoplay failure. Dừng/exception/shutdown phải release camera và đóng event/session. Không lưu ảnh/video. Frontend src/components, pages, hooks, services, types; backend app/api, core, database, models, schemas, services, ai, tests. experiments/ và model_weights/ chỉ tạo khi cần.

## Pipeline POC M02

Một thread sở hữu webcam, đọc liên tục và cập nhật một ô chứa frame mới nhất trong bộ nhớ. Main thread lấy frame mới, chạy ONNX Runtime CPU và MediaPipe Tasks theo nhịp detector, tính tín hiệu thử rồi hiển thị bằng OpenCV. Sequence frame dùng để đo số frame bị bỏ. Timestamp monotonic dùng để tính latency và loại kết quả quá hạn. Camera và các task MediaPipe được giải phóng khi thoát hoặc gặp lỗi.

## Ranh giới bàn giao M03

POC 480×480 đã nghiệm thu. M03 dự kiến tách session detector, hình học, calibration và logic B01–B04 khỏi OpenCV HighGUI. Camera có một thành phần sở hữu. [Đề xuất module và hợp đồng dữ liệu](M03_HANDOFF.md)
