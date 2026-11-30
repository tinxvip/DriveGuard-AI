# TASK 005 — Behavior Detection và AI Pipeline

## Audit và phạm vi

Git khởi đầu sạch trên main tại 219fdc5. Foundation đạt 10/10 trước sửa. Giữ nguyên M02, models và dependency lock. README đã được cập nhật. Tổng quan AI design mô tả cả cảnh báo theo thời gian ở thiết kế sản phẩm. TASK 005 triển khai phần tín hiệu raw, các trạng thái thời gian thuộc M04.

## Module và quy tắc

| Module | Vai trò |
|---|---|
| phone_geometry.py | Bbox xyxy, khoảng cách point-to-box, vùng tay giao bbox và grip với ngón cái/ngón xa đối diện. Bbox thuôn dài kiểm tra theo trục ngắn. Khoảng cách tay/lòng bàn tay/tai chuẩn hóa theo bề rộng mặt. |
| face_geometry.py | EAR trái/phải theo chỉ số M02, kiểm tra điểm trong ảnh và mẫu số, rotation qua SVD và yaw/pitch/roll qua RQDecomp3x3. |
| calibration.py | Baseline độc lập. Chỉ nhận rotation hợp lệ còn TTL, lưu bản sao và áp dụng baseline.T @ rotation. Reset rõ ràng. |
| behaviors.py | B01 grip, B02 vùng tai hai frame, B03 pose tương đối vượt góc và B04 EAR dưới ngưỡng. |
| freshness.py, pipeline.py | Observation, clock monotonic, cadence, cache, lỗi, kết quả công khai và vòng đời phiên. |

B01 dương khi có grip hợp lệ, âm khi đủ dữ liệu loại trừ và UNKNOWN khi thiếu dữ liệu quyết định. B02 dương khi cùng một bbox gần tai trên frame YOLO và frame hiện tại, vẫn hoạt động khi tay bị che. Với nhiều bbox, chỉ cần một bbox thỏa B02 và B02 ưu tiên trên B01 toàn frame. Nếu B02 UNKNOWN vì thiếu tai nguồn khi phone đang gần tai, B01 cũng UNKNOWN. B03 so sánh góc thực với abs(yaw) > 25 hoặc abs(pitch) > 20, bỏ roll trong quyết định. B04 lấy trung bình EAR hai mắt < 0,20. Chớp có thể tạo YES tức thời.

## Interface, freshness và lỗi

- initialize hoặc context manager mở detector. process(FrameInput) trả FrameResult gồm bốn BehaviorResult, timestamp đánh giá, reason code ổn định, metrics nullable và metadata bằng chứng. Confidence YOLO có tên phone_confidence. last_debug có dữ liệu nội bộ cho harness. Chỉ serialize FrameResult, ví dụ json.dumps(asdict(result), allow_nan=False).
- Face mỗi frame xử lý, Hand/YOLO theo stride 1/3 mặc định và chạy ngay frame hợp lệ đầu. Capture sequence có thể nhảy do dropped frame. Cache giữ timestamp nguồn. Mỗi lần inference hợp lệ rỗng hoặc lỗi thay cache cũ, không dùng bbox/landmark cũ thay lỗi mới.
- TTL inclusive tại now == capture + TTL. Sau deadline là STALE. Timestamp tương lai hoặc frame sequence không tăng/capture đi lùi bị từ chối và trả UNKNOWN. Observation lệch metadata nguồn là INVALID. Lỗi một detector chỉ làm mất các tín hiệu cần detector đó.
- calibrate() yêu cầu face rotation còn hạn và hợp lệ, giữ baseline cũ nếu yêu cầu lỗi. reset_calibration() xóa baseline. reset(), interrupt() và đổi độ phân giải bỏ cache/calibration và giải phóng session VIDEO. Phiên tiếp theo load lại một bộ model. Caller báo interrupt ngay khi mất dữ liệu để công bố UNKNOWN thay snapshot cũ. Caller cũng báo reset khi đổi nguồn mà giữ cùng độ phân giải. Pipeline dành cho một caller đồng bộ.
- So với M02, đầu vào bị lỗi được phân loại rõ, dữ liệu phi hữu hạn hoặc ngoài ảnh bị loại trong geometry, TTL biên được xử lý inclusive một cách tường minh và public contract loại dữ liệu thô. M02 vẫn là tham chiếu cho quyết định ở đầu vào hợp lệ.

## Kết quả thực thi

- Foundation trước sửa 10/10. Sau triển khai **19/19 unittest** trên .venv, bao gồm kiểm thử geometry, calibration, cả bốn luật, cadence theo processing frame, reset độ phân giải, interrupted source, sai sequence/clock, TTL, INVALID/FAILED và JSON allow_nan=False.
- Đối chiếu model thật VIDEO trên **15 frame** từ ảnh công khai và mẫu trống tổng hợp. Cùng model, kích thước, cấu hình, calibration và capture timestamp. **60/60 tín hiệu B01–B04 khớp** với M02. Có 3 frame B02 ưu tiên, 9 frame YOLO cache rỗng và 7 frame cả bốn tín hiệu UNKNOWN. Đối chiếu bbox, confidence, mặt, tay, EAR, raw/relative pose và các khoảng cách đạt tolerance 0,001 pixel cho tọa độ, 0,00001 cho phần còn lại. Ba SHA-256 khớp M02.
- Harness chạy webcam thật **640×480 AVFoundation** trong **15,05 giây**, debug bật. Preview **19,74 FPS**, phone/face/hand **6,58/19,74/19,74 FPS**, processing p95 **87,37 ms**. Panel render ở 640×480 và 1280×720 trên ảnh tổng hợp. Webcam thật chỉ được đo ở 640×480 trong task này. Kết quả là smoke, chưa thay benchmark tích hợp TASK 006.

## Tái lập

```sh
export MPLCONFIGDIR="$PWD/.m03-runtime/main-matplotlib"
.venv/bin/python -B -m unittest discover -s backend/tests -v
.venv/bin/python -B -m backend.tests.smoke_ai_pipeline
.venv/bin/python -B experiments/m03/debug_harness.py --debug --seconds 15
```

## Giới hạn và quyết định

TC06 điện thoại nghiêng vẫn là giới hạn baseline. Calibration thực có thể lệch 6–7° khi nhìn thẳng, hình học 2D chỉ gợi ý tiếp xúc và B03 đo hướng đầu. Tín hiệu B04 tức thời chưa kết luận buồn ngủ. Preview và độ trễ có thể khác theo ánh sáng, người trong khung, camera fallback và tải hệ thống. Nghiệm thu TC01–TC14, 3 × 60 giây và xác minh thao tác calibration trực tiếp thuộc TASK 006. Đề xuất GO sau review TASK 005. M03 vẫn mở.
