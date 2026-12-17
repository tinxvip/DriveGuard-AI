# SRS
## Functional requirements
- FR01: Khởi động camera
- FR02: Dừng camera
- FR03: Video trực tiếp
- FR04: Trạng thái camera
- FR05: Xử lý lỗi camera
- FR06: B01
- FR07: B02
- FR08: B03
- FR09: B04
- FR10: Overlay AI
- FR11: Thời gian duy trì
- FR12: Trạng thái giám sát
- FR13: Âm thanh
- FR14: Cảnh báo hình ảnh
- FR15: Loại hành vi
- FR16: Chống lặp
- FR17: Bật/tắt âm thanh
- FR18: Lưu sự kiện
- FR19: Danh sách lịch sử
- FR20–FR23: Bộ lọc, chi tiết và xóa lịch sử chờ phạm vi riêng.
- FR24: Số event và alert intent của phiên hiện tại trong bộ nhớ.
- FR25–FR26: Thống kê nhiều phiên theo loại và ngày chờ phạm vi riêng.
- FR27: Thời gian giám sát của phiên hiện tại.
- FR28: Biểu đồ phân tích chờ phạm vi riêng.
- FR29–FR30: Áp dụng ngưỡng xác nhận và cooldown đã nghiệm thu.
- FR31–FR32: Cấu hình detector và reset settings chờ phạm vi riêng.
## NFR
CPU 10–15 FPS mục tiêu; F1 >=0.85 mục tiêu; latency xử lý <500ms không gồm ngưỡng xác nhận. Local-only, dễ dùng, module hóa, xử lý lỗi, tương thích Intel, không API trả phí. Không cam kết hiệu năng trước benchmark.
## Business rules
B01/B02 2s, B03 3s, B04 1.5s; cooldown 5s. B02 ưu tiên B01; các hành vi khác có thể đồng thời. Một event cho một đợt liên tục. Đếm intent nhắc lại trong bộ nhớ phiên. Mất dữ liệu chuyển UNKNOWN và kết thúc/reset chuỗi xác nhận; không suy diễn từ frame cũ. Dừng giải phóng camera và đóng phiên/event. SQLite chỉ lưu event đã xác nhận và đã có END. Lỗi ghi lịch sử không dừng nhận diện hoặc cảnh báo. Ngưỡng thử nghiệm, không phải chuẩn an toàn.

## Giới hạn vùng quan sát

FR06–FR07 áp dụng với bằng chứng nhìn thấy trong vùng khuôn mặt và tay của tài xế. Điện thoại ở yên ngựa hoặc ngoài vùng quan sát là ngoài phạm vi. Điều chỉnh này giới hạn yêu cầu nghiệm thu. Các kiểm tra chống báo nhầm trong vùng quan sát và trạng thái UNKNOWN khi thiếu dữ liệu vẫn áp dụng.
