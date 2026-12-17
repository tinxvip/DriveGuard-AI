# Bàn giao kỹ thuật M04

M03 đã được nghiệm thu **COMPLETED WITH KNOWN LIMITATIONS**. Hồ sơ này sẵn sàng cho kế hoạch triển khai Warning Engine của M04. Nguồn tín hiệu là FrameResult của AI Core với các signal YES, NO, UNKNOWN, reason và metadata freshness.

## Đầu vào sau promotion TASK 007

AIPipeline mặc định cung cấp grip robustness và điều kiện cùng bbox, cùng bên tai của TASK 006.4. B02 vẫn ưu tiên B01 khi đủ evidence. Consumer dùng raw YES/NO/UNKNOWN và tuyệt đối giữ UNKNOWN gián đoạn chuỗi xác nhận. Diagnostic đối chiếu và kết quả legacy chỉ phục vụ kiểm thử. Các giới hạn phone nằm ngang, nhầm gần má và tín hiệu thoáng ở ca tay gần tai được ghi trong [hồ sơ M03](M03_ACCEPTANCE_REPORT.md). Giữ ngưỡng 2/2/3/1,5 giây và cooldown 5 giây theo hành vi.

## Interface và hợp đồng

- Đề xuất TemporalEngine.accept(frame_result) trả snapshot B01–B04, event transitions và alert intents. tick(now) dùng cho hạn nguồn hoặc observation. interrupt(now) kết thúc phiên quan sát và vô hiệu hóa kết quả cũ. Inject một monotonic clock chung với AI Core.
- Snapshot cho mỗi hành vi gồm state NORMAL, SUSPECTED, CONFIRMED hoặc UNKNOWN, evidence timestamp, thời điểm bắt đầu chuỗi và event ID nullable. Event transition chứa event ID, behavior, thời điểm mở/đóng monotonic và close reason. ID cần duy nhất qua các phiên, còn persistence thuộc mốc riêng.
- AlertIntent mang ID idempotent, behavior, event ID, thời điểm phát và policy cooldown. Warning delivery tiêu thụ intent độc lập và báo lỗi phát. Event lifecycle do TemporalEngine quản lý.
- Caller chuyển thẳng output của AIPipeline.process sang accept. Khi camera mất frame hoặc nguồn thay đổi, gọi AIPipeline.interrupt và chuyển kết quả UNKNOWN. Đổi độ phân giải qua reset cũng cần tạo ranh giới phiên trong tích hợp tương lai. Đảm bảo xử lý tuần tự và từ chối kết quả lặp, đi lùi hoặc thuộc phiên cũ.

## Xác nhận, kết thúc và cooldown

| Hành vi | Thời gian YES liên tục |
|---|---:|
| B01 | 2 giây |
| B02 | 2 giây |
| B03 | 3 giây |
| B04 | 1,5 giây |

YES bắt đầu SUSPECTED và chỉ tích lũy thời gian có bằng chứng hợp lệ. Qua ngưỡng tạo một event và chuyển CONFIRMED. NO chấm dứt chuỗi, đóng event nếu đang mở và chuyển NORMAL. UNKNOWN hoặc evidence hết hạn reset nghi ngờ và đóng event với lý do mất quan sát, sau đó chuyển UNKNOWN. Khoảng cách giữa các frame bị gián đoạn không được bù bằng một YES đến muộn.

TTL và giới hạn im lặng của nguồn phải được áp dụng cả khi không có frame kế tiếp. Suy ra thời điểm hết hạn từ timestamp đánh giá, tuổi observation và TTL của bằng chứng bắt buộc. Reason và dependency của từng signal quyết định bằng chứng nào bắt buộc. Khi thiếu metadata cần thiết, xử lý UNKNOWN. Caller gửi tín hiệu gián đoạn hoặc gọi tick theo hạn để đóng event đúng lúc. Mốc timestamp dùng cho duration là monotonic. Thời gian UTC nếu cần hiển thị hoặc lưu trữ sẽ được ánh xạ ở tầng khác.

B02 ưu tiên B01. Khi chuyển B01 → B02, đóng B01 với lý do thay thế và bắt đầu xác nhận B02 từ đầu. Một hành vi liên tục có một event. Cooldown mặc định 5 giây theo từng hành vi, điều khiển việc phát alert và có thể nhắc trên cùng event theo policy được duyệt. Việc phát, nhắc, thất bại hoặc bị chặn bởi cooldown không đổi thời điểm mở/đóng event.

## Kiểm thử bằng fake clock và rủi ro

- Test ngay trước, tại và sau ngưỡng 2/2/3/1,5 giây. Che mặt hoặc mất tay ở giữa SUSPECTED, mất evidence trong CONFIRMED, NO rồi YES lại, nguồn im lặng qua deadline, reset phiên và frame gửi trễ.
- Test B02 thay B01, không tích lũy đồng thời từ cùng bằng chứng. Kiểm tra nhiều hành vi độc lập, alert nhắc với cùng event ID, cooldown khác hành vi, lỗi phát và tính idempotent khi caller retry.
- Chốt policy duplicate frame, mức gap cho nguồn im lặng và ý nghĩa validity khi signal dùng tập bằng chứng khác nhau. Các rủi ro gồm camera fallback/reset, drift calibration, rung tín hiệu near-threshold, độ trễ dispatch và việc nhầm lẫn timestamps UTC với monotonic.

## Foundation TASK 008

Tầng tích hợp tạo `TemporalEngine(clock=..., ai_config=...)` với cùng clock monotonic và cấu hình TTL của AIPipeline. Caller chuyển `FrameResult` qua `accept` theo thứ tự. Engine trả `EngineResult` chứa snapshot, event transitions và alert intents. `rejected_reason` giúp caller nhận biết frame bị bỏ qua. Duplicate và frame bị từ chối giữ nguyên snapshot, deadline và lịch phát intent.

- **Tính thời gian.** Continuity tối đa 250 ms dựa trên timestamp đánh giá. Engine kiểm tra hạn tại thời điểm nhận frame. Deadline mỗi hành vi là mốc sớm hơn giữa thời gian đánh giá cộng 250 ms và thời điểm hết TTL của evidence bắt buộc. TTL lấy từ cấu hình AI Core. Age đã tính tại frame đánh giá, bao gồm tuổi cache. B01 grip cần phone, face và hand. B02 cần phone và face. B03/B04 cần face. Trường hợp phone empty hợp lệ không cần hand. B02 priority cần raw B02 YES còn hạn. Metadata thiếu làm trạng thái trở thành UNKNOWN.
- **Biên deadline.** Tại đúng deadline, observation còn hợp lệ dù `tick` gọi trước `accept`. Sau deadline, engine chuyển UNKNOWN và phát END tại deadline nếu event đang mở. Frame đến muộn với timestamp đánh giá thuộc đoạn đã hết hạn không khôi phục chuỗi đó. `tick` chỉ xử lý hết hạn. Xác nhận cần frame YES hợp lệ ở hoặc sau ngưỡng tính từ lần đánh giá YES đầu tiên.
- **Event và alert.** START và UPDATE được ghi ở mốc monotonic xử lý. END mang reason và timestamp kết thúc. Mỗi event giữ nguyên một ID. Cooldown 5 giây tính từ mốc phát intent gần nhất của từng hành vi. Event vẫn mở khi intent bị chặn. Frame YES hợp lệ đầu tiên tại hoặc sau hạn cooldown có thể phát intent tiếp theo trên cùng event. Tầng phát cảnh báo dùng intent ID để xử lý retry. UPDATE là hợp đồng in-memory. Việc lưu sự kiện thuộc task tích hợp.
- **Gián đoạn và stop.** Caller chuyển `FrameResult` có reason `source_interrupted` hoặc gọi `interrupt()` khi nguồn mất hay đổi. Cả hai đóng event, xóa chuỗi và cho phép sequence khởi động lại, giữ cooldown trong cùng phiên giám sát. `end_session()` xóa cả cooldown. Frame chụp tại hoặc trước ranh giới nguồn bị từ chối. Đổi độ phân giải cần báo gián đoạn trước khi chuyển frame thuộc nguồn mới. Caller gọi `tick` định kỳ kể cả khi camera im lặng.
