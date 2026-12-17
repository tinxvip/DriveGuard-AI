# Phạm vi
B01 sử dụng điện thoại; B02 điện thoại gần tai; B03 hướng đầu lệch kéo dài; B04 nhắm mắt kéo dài. B05 ăn uống và B06 rời tay vô lăng đã loại bỏ. Phạm vi hiện tại gồm camera realtime, cảnh báo, thống kê phiên đang chạy và lịch sử event đã kết thúc qua SQLite. Phiên, audio và số đếm chỉ ở bộ nhớ. Không đăng nhập, đội xe, GPS, cloud bắt buộc, mobile, lưu video, nhận dạng danh tính, điều khiển xe. Trạng thái idle/loading/normal/suspected/warning/unknown/error. Normal chỉ nghĩa là chưa phát hiện bất thường khi đủ dữ liệu.

## Vùng quan sát tài xế

Camera tập trung vào tài xế, khuôn mặt và vùng tay quan sát được. Điện thoại đặt ở yên ngựa hoặc ngoài vùng quan sát nằm ngoài phạm vi giám sát. Dự án giữ B01–B04 và không yêu cầu bao phủ mọi vị trí trong cabin. TC01–TC02 vẫn được giữ làm negative regression, ngoài bộ ca bắt buộc nghiệm thu.
