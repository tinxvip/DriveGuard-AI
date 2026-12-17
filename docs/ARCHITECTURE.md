# Kiến trúc
Modular monolith backend FastAPI, frontend React. Webcam→OpenCV→AI→behavior engine→temporal engine→shared latest result→MJPEG/WS, event logger SQLite. Một background worker sở hữu camera và model, buffer giới hạn, bỏ frame cũ, thread-safe snapshot. REST điều khiển, WS trạng thái và cảnh báo, MJPEG video. Một Uvicorn worker, localhost, CORS chỉ origin dev. Browser phát âm thanh sau thao tác Start; xử lý autoplay failure. Dừng/exception/shutdown phải release camera và đóng event/session. Không lưu ảnh/video. Frontend src/components, pages, hooks, services, types; backend app/api, core, database, models, schemas, services, ai, tests. experiments/ và model_weights/ chỉ tạo khi cần.

## Pipeline POC M02

Một thread sở hữu webcam, đọc liên tục và cập nhật một ô chứa frame mới nhất trong bộ nhớ. Main thread lấy frame mới, chạy ONNX Runtime CPU và MediaPipe Tasks theo nhịp detector, tính tín hiệu thử rồi hiển thị bằng OpenCV. Sequence frame dùng để đo số frame bị bỏ. Timestamp monotonic dùng để tính latency và loại kết quả quá hạn. Camera và các task MediaPipe được giải phóng khi thoát hoặc gặp lỗi.

## Ranh giới bàn giao M03

POC 480×480 đã nghiệm thu. M03 dự kiến tách session detector, hình học, calibration và logic B01–B04 khỏi OpenCV HighGUI. Camera có một thành phần sở hữu. [Đề xuất module và hợp đồng dữ liệu](M03_HANDOFF.md)

## AI Core Foundation TASK 004

backend/app/ai nhận frame từ thành phần gọi. config chứa mặc định M02 và xác minh asset. types định nghĩa frame, observations và behavior contract. detectors chứa adapter Phone ONNX, Face và Hand MediaPipe. Caller sở hữu lifecycle; adapter mở model qua constructor và hỗ trợ context manager. Camera, overlay, điều phối detector và fusion thuộc các phần bên ngoài foundation hoặc các task sau. [Báo cáo TASK 004](M03_FOUNDATION_REPORT.md)

## AI Core TASK 005

AIPipeline chạy đồng bộ với một caller. Caller cấp FrameInput, sở hữu camera và gọi interrupt khi nguồn gián đoạn. process trả FrameResult công khai. last_debug phục vụ công cụ cục bộ và có dữ liệu nội bộ. reset và interrupt giải phóng detector cũ, bỏ cache và calibration. Đổi kích thước frame tự mở phiên logic mới. Nếu nguồn thay đổi mà kích thước giữ nguyên, caller phải reset rõ ràng. Detector mới chỉ được load khi khởi tạo hoặc khi bắt đầu xử lý phiên tiếp theo. [Vòng đời và hợp đồng](M03_PIPELINE_REPORT.md)

## Promotion AI Core — TASK 007

AIPipeline công bố luật B01/B02 của TASK 006.4 mặc định. Khi YOLO cập nhật observation, pipeline lưu hình học mặt của frame nguồn để so cùng bbox và bên tai ở frame đánh giá. Cache bị xóa khi reset hoặc interrupt. Các detector vẫn theo lịch hiện có. Chế độ legacy chọn Candidate A gốc. Chế độ đối chiếu chạy hai bộ luật trên cùng observation và đưa kết quả phụ vào debug. Caller của Warning Engine dùng FrameResult chính thức với B01–B04, reason, thời gian monotonic và evidence.

## Tích hợp Warning Engine — TASK 009

Preview OpenCV dùng lại camera worker giữ frame mới nhất trong bộ nhớ. Caller của preview chờ tối đa 25 ms mỗi lượt, chuyển nguyên `FrameResult` từ AI Core sang TemporalEngine và gọi `tick()` khi chưa có frame mới. Cả hai dùng chung monotonic clock. Khi capture lỗi hoặc hết hạn chờ nguồn 12 giây, caller chuyển kết quả `AIPipeline.interrupt()` vào engine và thử mở lại tối đa một lần trong phiên sau khi đã join camera cũ. Đổi độ phân giải đặt ranh giới nguồn mới. Thoát phiên gọi `end_session()` trước khi giải phóng camera.

Tầng audio offline nhận alert intent và event transition từ engine. Một worker phát âm bằng `afplay`, giữ tối đa hai intent chờ và một player. Việc phát hoặc lỗi ở tầng này không tác động vòng đời event. Thiết kế browser audio ở phần kiến trúc ứng dụng áp dụng cho giao diện web ở milestone sau. [Chính sách audio và contract tích hợp](M04_HANDOFF.md#tích-hợp-và-audio-offline-task-009)

## Cấu hình giám sát M04 sau nghiệm thu TASK 010.2

Điểm vào preview M04 khởi tạo AI Core với YOLO stride 2 trên frame xử lý. `--yolo-stride 3` chọn nhịp đối chiếu tường minh. Cấu hình mặc định của AI Core M03 vẫn dùng stride 3. Timestamp nguồn, freshness và quyết định của TemporalEngine theo cùng hợp đồng hiện hành. Preview phát WAV hai âm qua worker audio với vòng đời TASK 009 và TASK 010. [Hồ sơ nghiệm thu M04](M04_ACCEPTANCE_REPORT.md)
