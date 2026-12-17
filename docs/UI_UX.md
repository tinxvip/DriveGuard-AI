# UI/UX

Dashboard tiếng Việt dùng nền Automotive Dark navy theo ảnh đã duyệt cho TASK 013. Sidebar desktop cố định, rộng 200–224 px. Panel chính dùng khoảng cách 10–16 px và bo góc nhẹ. Font Inter nếu có trên máy, sau đó đến font hệ thống. Màu đi kèm nhãn chữ. Điều hướng hỗ trợ bàn phím và trạng thái focus.

## Giám sát /monitoring

Header hiển thị kết nối backend. Khối camera và trạng thái tài xế chia khoảng 60:40. Camera giữ tỷ lệ gốc bằng `object-fit: contain`. Panel bên phải chứa trạng thái tổng hợp và bốn thẻ B01–B04, với trạng thái theo thời gian và tín hiệu thô riêng. NORMAL xanh, SUSPECTED vàng, CONFIRMED đỏ và UNKNOWN xám.

Panel thông tin phiên nằm dưới cả hai cột, gồm thời lượng, hiệu chỉnh, audio, số sự kiện đã xác nhận và ba nút Bắt đầu, Dừng, Hiệu chỉnh. Có trạng thái chờ camera, đang mở, đang dừng, lỗi nguồn và mất kết nối. Cảnh báo lưu lịch sử suy giảm tách khỏi cảnh báo hành vi.

## Lịch sử /history

Danh sách tối đa 50 sự kiện đã hoàn tất, mới nhất trước, gồm hành vi, giờ địa phương và thời lượng. Có trạng thái đang tải, rỗng, lỗi và thao tác tải lại.

## Thống kê /statistics

Thời gian giám sát, số sự kiện đã xác nhận, số sự kiện đã kết thúc và số yêu cầu cảnh báo lấy từ snapshot của phiên hiện tại.

## Cài đặt /settings

Thông tin backend, nguồn camera, audio, lưu lịch sử và cấu hình mặc định đã nghiệm thu. Các trường hiển thị ở chế độ chỉ đọc.
