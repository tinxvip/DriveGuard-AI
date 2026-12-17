# M06 — Nghiệm thu Dashboard

Reviewer chốt **COMPLETED WITH KNOWN LIMITATIONS** tại TASK 014. Bản nghiệm thu giữ TASK 013 và TASK 013.1. Chrome và Cốc Cốc, cùng nền Chromium, là môi trường trình diễn chính thức. Kế hoạch TASK 013.2 đã hủy.

## Bằng chứng do Project Owner cung cấp

| Hạng mục | Kết quả |
| --- | --- |
| Giao diện bốn trang | Reviewer đã duyệt thiết kế. |
| Dashboard trên Cốc Cốc | Camera hiển thị. Hiệu chỉnh và cập nhật trạng thái nhận diện hoạt động. |
| MJPEG trực tiếp qua backend, cổng 8000 | HTTP 200, **3.107.546 bytes / 5 giây**. |
| MJPEG qua frontend, cổng 5173 | HTTP 200, **4.207.124 bytes / 5 giây**. |

Hai số đo MJPEG xác nhận endpoint truyền dữ liệu. Lượt này không đo FPS, độ trễ hoặc mức ổn định khi chạy liên tục.

## Giới hạn còn mở

- **BUG-01** — B01/B02 có lúc hiển thị cảnh báo nhưng người dùng không nghe âm báo. Chưa xác định nguyên nhân trong lượt nghiệm thu.
- **BUG-02** — Thời gian nhận diện B01/B02 có lúc reset. Chưa xác định nguyên nhân hoặc tần suất.
- **BUG-03** — Safari vẫn không hiển thị camera. Hoãn theo quyết định closeout.
- **Stop → Start lại trên Cốc Cốc** — Chưa nghiệm thu đầy đủ, dù đã có regression và smoke kỹ thuật cho vòng đời MJPEG.

## Kiểm chứng kỹ thuật

TASK 013.1 xác minh hai cổng nhận JPEG hợp lệ trên camera thật. Lượt mở nguội vượt 4 giây trả 503, rồi nhận JPEG khi kết nối lại trong cùng phiên. Lần Start sau Stop nhận JPEG ngay ở request đầu trên cả hai cổng. Lượt này dùng loopback IPv6 và độc lập với nghiệm thu thủ công trên Cốc Cốc.

Closeout đạt **130/130 backend tests**, **14/14 frontend tests**, production build và `git diff --check`. Các bài kiểm thử thủ công đã hoàn thành được giữ làm bằng chứng. Phạm vi nghiệm thu là prototype thử nghiệm tại bàn. [Cách tái hiện](TEST_PLAN.md#task-013--dashboard-frontend) · [Bàn giao M07](M07_HANDOFF.md)
