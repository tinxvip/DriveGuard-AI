# Kiến trúc
Backend chạy FastAPI/Uvicorn với một worker trên localhost. Một monitoring worker điều phối AI, TemporalEngine và audio M04. Camera capture có một owner. Service giữ snapshot và frame mới nhất trong RAM. Event đã kết thúc đi qua queue hữu hạn tới SQLite writer. REST cung cấp điều khiển, trạng thái và lịch sử. MJPEG cung cấp preview. React thuộc M06. Webcam và landmark chỉ nằm trên đường xử lý trực tiếp.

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

Tầng audio offline nhận alert intent và event transition từ engine. Một worker phát âm bằng `afplay`, giữ tối đa hai intent chờ và một player. Việc phát hoặc lỗi ở tầng này không tác động vòng đời event. Dashboard chỉ hiển thị trạng thái audio từ backend. [Chính sách audio và contract tích hợp](M04_HANDOFF.md#tích-hợp-và-audio-offline-task-009)

## Cấu hình giám sát M04 sau nghiệm thu TASK 010.2

Điểm vào preview M04 khởi tạo AI Core với YOLO stride 2 trên frame xử lý. `--yolo-stride 3` chọn nhịp đối chiếu tường minh. Cấu hình mặc định của AI Core M03 vẫn dùng stride 3. Timestamp nguồn, freshness và quyết định của TemporalEngine theo cùng hợp đồng hiện hành. Preview phát WAV hai âm qua worker audio với vòng đời TASK 009 và TASK 010. [Hồ sơ nghiệm thu M04](M04_ACCEPTANCE_REPORT.md)

## Nền tảng M05 — TASK 011

`MonitoringService` gọi `WarningMonitor` trên owner thread và khởi tạo riêng YOLO stride 2 cho monitoring. `WarningMonitor` chuyển kết quả sang audio trước khi báo cho service ghi nhận END. SQLite writer nhận bản ghi qua thao tác enqueue không chờ. Stop đặt yêu cầu kết thúc, đợi owner đóng event và camera, rồi thử flush trong thời hạn cấu hình. Trạng thái SQLite suy giảm được công bố riêng trong snapshot để luồng nhận diện và cảnh báo tiếp tục.

TASK 012 dùng các phương thức start, stop, request calibration, status, latest frame và history của service. [Schema](DATABASE.md) · [API contract](API_SPEC.md)

## REST và MJPEG — TASK 012

Lifespan tạo một `MonitoringService` và một tác vụ JPEG cho ứng dụng. Import module chỉ tạo ứng dụng FastAPI. Stop và truy vấn SQLite chạy ngoài HTTP event loop, còn camera chỉ mở khi service nhận Start. Shutdown đóng stream, yêu cầu service thu hồi monitor, audio và persistence, đồng thời giữ chốt ownership nếu camera chưa xác nhận release.

Tác vụ JPEG lấy frame mới nhất qua service, encode trên thread ngoài inference rồi cập nhật một ô JPEG dùng chung trong RAM. Mỗi client đọc ô hiện tại khi sẵn sàng, nên client chậm có thể bỏ qua frame. Stop hoặc mất frame làm stream kết thúc. [API contract](API_SPEC.md)

M05 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS**. Bằng chứng smoke, giới hạn của lượt thử và hướng bàn giao dashboard nằm trong [hồ sơ nghiệm thu M05](M05_ACCEPTANCE_REPORT.md).

## Dashboard React — TASK 013

Vite phục vụ dashboard trên loopback và chuyển `/api` tới FastAPI cùng origin từ góc nhìn trình duyệt. App dùng một vòng polling trạng thái tuần tự, đợi một giây sau khi request trước hoàn tất. Khi có lệnh điều khiển, app hủy lượt đọc đang chờ, bỏ phản hồi của lượt cũ và đọc lại sau lệnh. Mất kết nối xóa snapshot khỏi màn hình, kiểm tra lại Health trước khi khôi phục polling trạng thái. History tải riêng và có thể thử lại độc lập.

Trang Giám sát đọc MJPEG theo từng part JPEG từ stream M05 và giữ khung hình mới nhất trong bộ nhớ trình duyệt. Khi mất khung hình hoặc rời trang, app xóa frame và giải phóng reader. Trong lúc phiên còn cung cấp nguồn, app thử lại tối đa bốn lần mỗi đợt gián đoạn với thời gian chờ tăng dần. Nút thử lại khởi động một đợt mới. Camera và audio vẫn do monitoring owner tại backend điều phối.

Trang Thống kê dùng thời lượng và số đếm của phiên hiện tại. Trang Cài đặt trình bày các trường trạng thái M05 và cấu hình mặc định đã nghiệm thu ở chế độ chỉ đọc. [API contract](API_SPEC.md) · [Giao diện](UI_UX.md)
