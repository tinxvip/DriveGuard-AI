# Bàn giao kỹ thuật M04

M03 và M04 đã hoàn thành **COMPLETED WITH KNOWN LIMITATIONS**. M04 dùng `FrameResult` của AI Core với các signal YES, NO, UNKNOWN, reason và metadata freshness. Xem [hồ sơ nghiệm thu M04](M04_ACCEPTANCE_REPORT.md) để biết kết quả bench và giới hạn khi bàn giao.

## Đầu vào sau promotion TASK 007

AIPipeline mặc định cung cấp grip robustness và điều kiện cùng bbox, cùng bên tai của TASK 006.4. B02 vẫn ưu tiên B01 khi đủ evidence. Consumer dùng raw YES/NO/UNKNOWN và tuyệt đối giữ UNKNOWN gián đoạn chuỗi xác nhận. Diagnostic đối chiếu và kết quả legacy chỉ phục vụ kiểm thử. Các giới hạn phone nằm ngang, nhầm gần má và tín hiệu thoáng ở ca tay gần tai được ghi trong [hồ sơ M03](M03_ACCEPTANCE_REPORT.md). Giữ ngưỡng 2/2/3/1,5 giây và cooldown 5 giây theo hành vi.

## Interface và hợp đồng

- `TemporalEngine.accept(frame_result)` trả snapshot B01–B04, event transitions và alert intents. `tick(now)` xử lý hết hạn nguồn hoặc observation. `interrupt(now)` đặt ranh giới nguồn và vô hiệu hóa kết quả cũ. Dùng chung monotonic clock với AI Core.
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

## Tích hợp và audio offline TASK 009

`WarningMonitor` gọi AI Core và TemporalEngine tuần tự. `MonitoringUpdate` mang `EngineResult`, raw result của frame chụp cuối, frame mới nếu có và thời gian từ capture đến lúc có kết quả engine. Preview phân biệt raw cuối với trạng thái temporal hiện tại khi mất nguồn. `Camera.poll()` chờ tối đa 25 ms mỗi lượt ở preview. M02/M03 vẫn dùng `Camera.next()` với timeout 12 giây và cùng cách báo lỗi. Khi camera lỗi hoặc im lặng 12 giây, caller báo gián đoạn, đóng camera cũ rồi thử mở lại một lần trong phiên. Nếu worker cũ không join được, caller kết thúc phiên. Đổi độ phân giải đặt lại nguồn và calibration. Frame chụp tại hoặc trước ranh giới bị bỏ trước khi gọi AI Core.

Audio dùng `/usr/bin/afplay` và `/System/Library/Sounds/Tink.aiff` trên macOS. Mặc định mute. Worker nhận `START` và `END` để theo dõi event còn mở. Tối đa một player và hai intent chờ theo FIFO. Khi queue đầy, intent mới bị bỏ. Worker deduplicate theo intent ID trong phiên và kiểm tra lại event còn mở cùng tuổi intent trước launch. Intent tới mốc 1 giây hết hạn, player còn chạy ở mốc 2 giây bị dừng. `END` hủy intent chờ và dừng player thuộc event đó. Mute hủy mọi intent chờ và player đang phát. Unmute chỉ áp dụng cho intent mới.

`AudioSnapshot` cung cấp trạng thái `queued`, `playing`, `completed`, `muted`, `dropped`, `failed` cùng lý do khi có. Player launch latency đo từ khi engine phát intent tới khi worker nhận process handle. Độ trễ tới lúc nghe được âm cần kiểm tra tại máy. Audio worker thu hồi process do nó tạo, các kết quả phát không tác động vòng đời event. Khi capture bị chặn, preview vẫn gọi tick trong các lượt poll. Native inference chạy đồng bộ nên một lượt inference kéo dài có thể trì hoãn lần tick kế tiếp.

## Diagnostic và âm báo TASK 010

Preview có `--diagnostic --trial <nhãn>` để ghi reset, frame bị từ chối, alert intent và các trạng thái audio quan sát được. Engine ghi trạng thái và deadline trước khi xóa chuỗi YES. Record có thể cho thấy chuỗi cũ kết thúc và chuỗi mới bắt đầu ở cùng một `accept()`. Phân biệt `accept`, `tick`, gián đoạn nguồn và kết thúc phiên. Thời điểm reset theo chính sách và thời điểm engine phát hiện reset được ghi riêng. Raw signal, reason, nguồn detector, freshness và tuổi evidence của frame trước và frame hiện tại giúp đối chiếu. Khi không có frame mới, trường frame hiện tại để trống.

Preview dùng WAV PCM mono tạm với hai âm 880/1.046 Hz, mỗi âm 0,22 giây, nghỉ 0,18 giây và fade 10 ms. Worker vẫn dùng afplay, queue và chính sách vòng đời của TASK 009. File WAV được dọn sau khi worker đã thu hồi player. Ghi chú về Tink ở phần TASK 009 mô tả lượt kiểm thử trước đó.

Benchmark ghi p50/p95 theo công đoạn và đếm intent, lần launch player, frame xử lý và frame preview. Chế độ `--no-render` đo processing FPS trong cấu hình mute. Định nghĩa số đo và lệnh đối chứng nằm trong [Test plan](TEST_PLAN.md#task-010--diagnostic-reset-cooldown-và-benchmark-đối-chứng).

## Đối chứng stride 2 TASK 010.1

TASK 010.1 bổ sung `--yolo-stride {2,3}` và dùng stride 3 làm mặc định trong giai đoạn đối chứng. Stride chỉ chọn nhịp YOLO trên frame xử lý. AI Core mặc định của M03, metadata nguồn, TTL, continuity, ngưỡng xác nhận, cooldown và audio giữ nguyên.

Diagnostic ghi `session_summary` với chuỗi YES liên tục hợp lệ dài nhất, intent, reset theo reason và raw signal/reason theo hành vi. Benchmark ghi độ phân giải thực nhận, số lượt YOLO thực sự được gọi, inference FPS, khoảng refresh tính giữa hai capture nguồn YOLO, capture-to-engine của frame YOLO và CPU của tiến trình preview theo phần trăm một lõi. `--require-resolution` kiểm tra kích thước capture thực nhận. Thông số này không yêu cầu camera thay đổi mode. [Quy trình đối chứng TASK 010.1](TEST_PLAN.md#task-0101--đối-chứng-yolo-stride-2-và-3)

## Bàn giao sau TASK 010.2

YOLO stride 2 là mặc định của preview giám sát M04. Dùng `--yolo-stride 3` để đối chiếu với lịch M03. AI Core M03 trực tiếp vẫn dùng `AIConfig()` với stride 3. Khi tích hợp monitoring ở milestone tiếp theo, tầng gọi chọn cấu hình stride 2 tường minh và dùng chung monotonic clock với engine.

TTL phone/face/hand 350/250/250 ms, continuity 250 ms, ngưỡng B01/B02/B03/B04 2/2/3/1,5 giây và cooldown 5 giây theo hành vi vẫn áp dụng. Khi event đóng sớm, audio worker có thể hủy WAV hai âm đang phát theo chính sách. Preview bật âm đã đạt sàn 10 FPS và p95 dưới 500 ms, còn mục tiêu 15 FPS chưa đạt. [Chi tiết và known limitations](M04_ACCEPTANCE_REPORT.md)
