# DriveGuard AI
Đồ án cá nhân: Xây dựng hệ thống AI phát hiện và cảnh báo hành vi mất tập trung của tài xế.

Prototype dùng webcam laptop. M02 đã nghiệm thu POC. M03 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS**, với tín hiệu B01–B04 từng frame và luật B01/B02 của TASK 006.4. Candidate A gốc được giữ làm legacy baseline. [Hồ sơ AI Core M03](docs/M03_ACCEPTANCE_REPORT.md)

M04 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS**, gồm xác nhận theo thời gian, vòng đời event và cảnh báo âm thanh offline. Preview giám sát dùng YOLO stride 2 mặc định. Dùng `--yolo-stride 3` để đối chiếu. Preview bật âm đạt **12,29 FPS** và capture-to-engine p95 **123,07 ms** trong benchmark nghiệm thu ở 640×480. Mục tiêu 15 FPS khi bật âm vẫn bỏ ngỏ. [Hồ sơ nghiệm thu M04](docs/M04_ACCEPTANCE_REPORT.md) · [Bàn giao kỹ thuật](docs/M04_HANDOFF.md)

M05 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS** với REST/MJPEG trên localhost và lịch sử SQLite một bảng. Smoke thủ công xác minh lưu hai event B04 và stream MJPEG sau khi khởi động lại. [Nghiệm thu và bàn giao M05](docs/M05_ACCEPTANCE_REPORT.md) · [Cách chạy backend](docs/SETUP.md#backend-localhost--task-012) · [API contract](docs/API_SPEC.md)

M06 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS**. Dashboard React tiếng Việt gồm Giám sát, Lịch sử, Thống kê phiên và Cài đặt chỉ đọc. Dùng Chrome hoặc Cốc Cốc cho buổi trình diễn. Reviewer đã xác minh camera trên Cốc Cốc, hiệu chỉnh và cập nhật trạng thái. Safari chưa hiển thị camera. Lỗi âm báo và reset B01/B02 cùng ca Stop → Start lại trên Cốc Cốc được bàn giao cho M07. [Nghiệm thu M06](docs/M06_ACCEPTANCE_REPORT.md) · [Bàn giao M07](docs/M07_HANDOFF.md) · [Cách chạy](docs/SETUP.md#dashboard-localhost--task-013)

Đọc [AGENTS.md](AGENTS.md), [TASKS.md](TASKS.md) và tài liệu trước khi triển khai. Kết quả nhận diện hiện tại được xác minh trong mô phỏng tại bàn, chưa được xác minh trong điều kiện lái xe thực tế. Chỉ thử nghiệm khi xe đỗ hoặc trong mô phỏng.
