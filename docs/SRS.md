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
- FR20: Lọc loại
- FR21: Lọc thời gian
- FR22: Chi tiết
- FR23: Xóa lịch sử có xác nhận
- FR24: Tổng sự kiện
- FR25: Theo loại
- FR26: Theo ngày
- FR27: Thời gian giám sát
- FR28: Biểu đồ
- FR29: Ngưỡng thời gian
- FR30: Cooldown
- FR31: Bật/tắt từng detector
- FR32: Reset cấu hình
## NFR
CPU 10–15 FPS mục tiêu; F1 >=0.85 mục tiêu; latency xử lý <500ms không gồm ngưỡng xác nhận. Local-only, dễ dùng, module hóa, xử lý lỗi, tương thích Intel, không API trả phí. Không cam kết hiệu năng trước benchmark.
## Business rules
B01/B02 2s, B03 3s, B04 1.5s; cooldown 5s. B02 ưu tiên B01; các hành vi khác có thể đồng thời. Một event cho một đợt liên tục, tăng alert_count khi nhắc lại. Mất dữ liệu chuyển UNKNOWN và kết thúc/reset chuỗi xác nhận; không suy diễn từ frame cũ. Dừng giải phóng camera và đóng phiên/event. Ngưỡng thử nghiệm, không phải chuẩn an toàn.

## Giới hạn vùng quan sát

FR06–FR07 áp dụng với bằng chứng nhìn thấy trong vùng khuôn mặt và tay của tài xế. Điện thoại ở yên ngựa hoặc ngoài vùng quan sát là ngoài phạm vi. Điều chỉnh này giới hạn yêu cầu nghiệm thu. Các kiểm tra chống báo nhầm trong vùng quan sát và trạng thái UNKNOWN khi thiếu dữ liệu vẫn áp dụng.
