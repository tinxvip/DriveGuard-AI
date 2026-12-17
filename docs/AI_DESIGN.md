# AI design

Đoạn tổng quan dưới đây mô tả cả mục tiêu sản phẩm. Ngưỡng thời gian, cảnh báo và cooldown thuộc M04. TASK 005 chỉ phát tín hiệu từng frame.

OpenCV webcam 640x480; YOLO11n pretrained COCO chạy ONNX Runtime CPU để tìm cell phone, imgsz 480, mỗi 3 frame. MediaPipe Face Landmarker và Hand Landmarker xác định vùng mặt, tay; tai chỉ ước lượng từ vùng bên mặt. B02 phone gần vùng tai ưu tiên B01 có dấu hiệu cầm phone; chuẩn hóa khoảng cách theo kích thước mặt, hiệu chỉnh bằng dữ liệu thử. B03 head pose bằng solvePnP hoặc ma trận face transform đã kiểm chứng, hiệu chỉnh nhìn thẳng, |yaw|>25 hoặc |pitch|>20 độ trong 3s. Không phải gaze tracking. B04 EAR=(d(p2,p6)+d(p3,p5))/(2*d(p1,p4)); trung bình hai mắt khi landmark hợp lệ, ngưỡng thử 0.20 trong 1.5s. Không kết luận buồn ngủ y khoa. Không thấy mắt/mặt/tay cần thiết → detector unknown. Dùng monotonic timestamps, giới hạn tuổi kết quả, reset khi mất quan sát; NORMAL→SUSPECTED→CONFIRMED→WARNING/COOLDOWN→NORMAL. Nhắc lại sau 5s nhưng không tạo event mới khi hành vi liên tục. Đo FPS inference riêng FPS stream.

## Hình học và dữ liệu POC M02

YOLO dùng letterbox, RGB CHW FP32, scale 1/255 và NMS ngoài graph. Class điện thoại lấy từ metadata. EAR dùng điểm ảnh được quy đổi từ cả chiều rộng và chiều cao frame. Pose lấy ma trận facial transformation, trích thành phần quay rồi tính yaw/pitch/roll tương đối so với tư thế nhìn thẳng đã hiệu chỉnh. Khoảng cách từ bbox điện thoại đến điểm bàn tay/vùng má bên được chia cho bề rộng mặt. Ngưỡng gần tai là 0,28 lần bề rộng mặt. B01 dùng bằng chứng hình học cầm phone theo quy tắc bên dưới. B02 ưu tiên B01. Ngưỡng EAR, pose và khoảng cách được hiệu chỉnh qua diễn tập.

POC dùng tuổi kết quả tối đa 350 ms cho YOLO, 250 ms cho face và hand. Kết quả thiếu hoặc cũ chuyển tín hiệu phụ thuộc sang UNKNOWN. M02 hiển thị tín hiệu tức thời của B01–B04. Engine duy trì thời gian và cảnh báo thuộc các mốc tiếp theo.

## Chẩn đoán TASK 003.1

Bật debug bằng `--debug` hoặc phím D. Overlay cho biết bbox và confidence phone, điểm tay, vùng gần tai ước lượng, chiều rộng mặt, khoảng cách chuẩn hóa, tuổi từng kết quả và lý do B01/B02. Khoảng cách đo từ điểm tới bbox gần nhất trong mặt phẳng ảnh. Điểm tay che khuất có thể bị mất hoặc bị model ước lượng. Kiểm tra biên ảnh chỉ xác minh tọa độ. Bề rộng mặt có thể co khi quay đầu, nên không dùng các lần đổi yaw để suy ra chất lượng association nếu chưa quan sát các số đo.

Pose hiển thị raw và góc tương đối sau C. MediaPipe dùng hệ tay phải với camera nhìn theo −Z. Kiểm thử ma trận xác nhận quay quanh X cho pitch có dấu, Y cho yaw và Z cho roll, cùng phép hiệu chỉnh `baseline.T @ rotation`. Đối chiếu cúi/ngẩng trực tiếp cần ghi cả raw, góc tương đối và tình trạng landmark. Giữ |pitch| > 20°, |yaw| > 25° và EAR 0,20 trong đợt này.


## Giảm báo nhầm TASK 003.2

- **B01.** Vùng bao các điểm tay hợp lệ phải giao bbox điện thoại. Ngón cái và ít nhất một điểm xa của ngón khác cần gần bbox ở hai phía đối diện. Bbox thuôn dài yêu cầu đối diện theo trục ngắn. Margin tiếp xúc thử nghiệm bằng giá trị nhỏ hơn giữa 20% cạnh ngắn của bbox và 4% bề rộng mặt. Khoảng cách gần nhất từ tay và tâm lòng bàn tay được chuẩn hóa để chẩn đoán. Lòng bàn tay lấy trung bình cổ tay và các khớp gốc còn quan sát được, cần ít nhất ba điểm. Thiếu điểm quyết định chuyển B01 sang UNKNOWN. Tay gần hoặc dọc một cạnh không đủ bằng chứng.
- **B02.** Cùng một bbox phone hợp lệ cần gần vùng tai trên frame YOLO và vẫn khớp với mặt ở ảnh mới nhất. Các điểm tay chỉ phục vụ B01 và chẩn đoán. Một lần YOLO trả danh sách rỗng thay thế bbox cũ ngay. Bbox quá hạn hoặc thiếu mặt hợp lệ không tạo YES. Điện thoại bị YOLO nhận nhầm vẫn có thể đi qua quy tắc hình học.
- **Giới hạn.** Các điểm 2D và vùng bao tay chỉ gợi ý tư thế cầm. Hình chiếu khi tay lơ lửng trước điện thoại hoặc khi cầm một tay với ngón cái bị che có thể giống ca đối lập. Các tín hiệu vẫn dùng cho diễn tập POC từng frame.

## Baseline nghiệm thu M02

YOLO11n ONNX FP32 tĩnh 480×480, confidence 0,25, ORT CPU 2 threads, YOLO mỗi ba frame và Hand mỗi frame. Camera yêu cầu 640×480 và có thể trả 1280×720 sau recovery. Điều kiện pose so sánh giá trị thực theo abs(yaw) > 25 hoặc abs(pitch) > 20. Theo dõi neutral pitch 6–7° và ca sát ngưỡng trong M03. [Nghiệm thu M02](M02_POC_REPORT.md#task-0033--nghiệm-thu-cuối-m02)

## Hợp đồng foundation TASK 004

Detector nhận BGR uint8 H×W×3, sequence và thời gian capture monotonic tính bằng giây. Bbox xyxy dùng pixel của ảnh nguồn sau loại padding. Landmark pixel giữ NaN cho điểm tay ngoài frame hoặc không hợp lệ. Pose tương lai dùng độ theo thứ tự yaw, pitch, roll. MediaPipe nhận millisecond tăng nghiêm ngặt, còn freshness vẫn dựa trên timestamp capture nguyên bản. Observation VALID có thể rỗng. INVALID, FAILED và STALE có ý nghĩa riêng. Raw signal YES/NO/UNKNOWN tách khỏi temporal state ở M04. BehaviorResult chỉ có trạng thái, lý do và metrics nullable. [Báo cáo TASK 004](M03_FOUNDATION_REPORT.md)

## Raw signals TASK 005

### Luật B01/B02 mặc định sau TASK 007

AIPipeline mặc định dùng luật TASK 006.4. B01 xét grip đối diện của Candidate A trước. Khi nhánh đó chưa xác nhận nhưng tay và bbox giao nhau, bằng chứng thay thế cần hai chuỗi ngón khác nhau. Mỗi chuỗi có đoạn nối từ vùng gần bbox vào vùng trong co 12% theo mỗi cạnh. Margin gần bbox giữ công thức nhỏ hơn giữa 20% cạnh ngắn và 4% bề rộng mặt. Điểm cổ tay, gốc ngón giữa và ngón cái có thể vắng ở nhánh thay thế. Thiếu hai chuỗi có đoạn quan sát được dẫn tới UNKNOWN ở cặp đó.

B02 giữ khoảng cách gần tai dưới 0,28 bề rộng mặt. Tâm bbox phải lệch về bên tai hơn một phần tư bề rộng mặt tính từ trung điểm hai landmark bên mặt, và bbox phải giao dải tai vuông góc với trục hai điểm, với nửa dải bằng nửa bán kính gần tai. Cùng bbox từ nguồn YOLO phải thỏa điều kiện ở cùng bên tai tại frame nguồn và frame hiện tại. B02 YES ưu tiên B01. Khi điều kiện vị trí hoặc cùng bên bị từ chối, B01 tiếp tục đánh giá grip. Phone nằm ngang và phone gần má vẫn có giới hạn quan sát 2D.

Candidate A gốc có thể chọn bằng `AIPipeline(legacy_phone_rules=True)`. So sánh debug giữ cả hai kết quả trên cùng observation và nhãn phiên bản luật. Detector, cadence, TTL và hợp đồng FrameResult dùng chung. Valid empty thay cache cũ ngay. Khi thiếu face scale, hai tín hiệu phone vẫn UNKNOWN theo thứ tự kiểm tra hiện có.

EAR dùng bộ điểm và công thức M02 với trung bình hai mắt < 0,20. B03 dùng góc chưa làm tròn và chỉ so yaw/pitch sau hiệu chỉnh. Calibration yêu cầu mặt còn hạn, không ghi đè baseline bằng mẫu lỗi. [Báo cáo triển khai](M03_PIPELINE_REPORT.md)

## Điều tra B01 TASK 006.1

Giữ quy tắc grip, TTL, cadence, confidence và ưu tiên B02. Với cùng landmark, thay đổi nhẹ bbox ở biên aspect ratio 1,25 có thể chuyển từ kiểm tra hai trục sang chỉ kiểm tra trục ngắn. Mẫu tổng hợp tái hiện điểm này và ca mất ngón cái, nhưng chưa xác định nguyên nhân của lần chập chờn trên webcam.

Harness hỗ trợ --diagnose-b01. Console in signal/reason, validity và tuổi từng detector, confidence phone, số bbox/tay, giao vùng tay–phone và lý do từng cặp grip khi nhóm bằng chứng thay đổi. Khoảng cách chuẩn hóa dựa trên bề rộng mặt. Danh sách phone rỗng chỉ cho biết không có bbox sau lọc, chưa phân biệt model không thấy vật thể với điểm dưới ngưỡng hoặc class khác. Số liệu độ ổn định chỉ dùng để thử nghiệm. Chuỗi YES kết thúc khi có NO/UNKNOWN hoặc khoảng trống mẫu vượt 250 ms. [Phạm vi quan sát](PROJECT_SCOPE.md) · [Trạng thái nghiệm thu](M03_ACCEPTANCE_REPORT.md)
