# Báo cáo thực nghiệm Transfer Learning — Mini Pilot V1

**Trạng thái Reviewer: COMPLETED — NOT ADOPTED.** Chuẩn bị dữ liệu, huấn luyện Colab, chạy ONNX cục bộ và hiệu năng thời gian thực đạt. Nhận diện trên webcam mục tiêu không đạt. AI Core chính thức giữ nguyên và M03 vẫn PENDING MANUAL VERIFICATION.

## Mục tiêu và dữ liệu

Thử nghiệm khả năng của YOLO11n-cls pretrained trong phân biệt ba lớp `no_phone_activity`, `using_phone` (B01) và `talking_on_phone` (B02). Classifier được thử độc lập trên webcam laptop, ngoài đường B03/B04 và Warning Engine.

Sử dụng duy nhất bản Mendeley Data v1 của Arafat Sahin Afridi, Arafath Kafy, Ms. Nazmun Nessa Moon và Md. Shahriar Shakil, DOI `10.17632/mzb4b6dff3.1`, CC BY 4.0, tải ngày 30/11/2026. ZIP có 7.286 file, 7.276 ảnh đọc được và 10 file lỗi. Kiểm toán phát hiện 34 ảnh có trường GPS. Bản xuất áp dụng EXIF orientation trước khi mã hóa lại, bỏ metadata nhận dạng và giữ ảnh gốc. Người trong pixel vẫn có thể được nhận dạng. [Record Mendeley](https://data.mendeley.com/datasets/mzb4b6dff3/1) · [Giấy phép](https://creativecommons.org/licenses/by/4.0/) · [Kiểm toán dữ liệu](DATASET_RESEARCH.md)

Reviewer rà và chấp nhận 213 ảnh gồm 82 no phone, 70 using và 61 talking, với 0 ảnh loại trong đợt review. Hoàn tất 36 quyết định cặp gồm 18 near-identical, 16 giống bối cảnh và 2 probable augmentation. Không có nhóm đã xác nhận nào chứa hai ảnh accepted. Kiểm tra SHA-256 không thấy ảnh accepted trùng byte. Trong 22.578 cặp accepted, pHash tìm 18 ứng viên. Giữ các cặp này cùng split như biện pháp phòng leakage. Điểm thumbnail không xác nhận quan hệ duplicate. Không có ảnh tạm hoãn.

| Nhãn | Train | Val | Held-out |
| --- | ---: | ---: | ---: |
| no_phone_activity | 58 | 12 | 12 |
| using_phone | 49 | 11 | 10 |
| talking_on_phone | 43 | 9 | 9 |
| Tổng | 150 | 32 | 31 |

Seed 6031 tạo split theo nhóm thăm dò. Archive không cung cấp driver/session ID đáng tin cậy. Người hoặc cảnh có thể xuất hiện ở nhiều split. ZIP Colab chỉ có train/val. Held-out giữ riêng cục bộ và chưa được đánh giá.

## Training và validation

Colab chạy Tesla T4, YOLO11n-cls pretrained, 5 epoch, input 224×224, batch 16, seed 6031 và AdamW. Train loss giảm 1,15223 → 0,31787, val loss giảm 0,97461 → 0,72363. Validation Top-1 lần lượt là 53,125%, 62,5%, 71,875%, 78,125% và 75%. Epoch 4 cao nhất và khớp kết quả validation best checkpoint, 25/32. Macro-F1 là 0,7795.

| Lớp | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| no_phone_activity | 83,33% | 83,33% | 83,33% | 12 |
| talking_on_phone | 77,78% | 77,78% | 77,78% | 9 |
| using_phone | 72,73% | 72,73% | 72,73% | 11 |

Ma trận validation, hàng là nhãn thật và cột là dự đoán:

| Lớp | No phone | Talking | Using |
| --- | ---: | ---: | ---: |
| No phone | 10 | 1 | 1 |
| Talking | 0 | 7 | 2 |
| Using | 2 | 1 | 8 |

B01 bị nhầm thành B02 một lần và B02 bị nhầm thành B01 hai lần. Hai ảnh âm bị gán hoạt động phone. Mỗi ảnh chiếm 3,125 điểm phần trăm Top-1 trong validation. Các số này chỉ áp dụng cho 32 ảnh validation.

## ONNX và tái lập local

`best.onnx` dùng IR 8, opset 17, FP32 tĩnh batch 1, input `images` [1,3,224,224] và output [1,3] xác suất. Mapping là 0 no phone, 1 talking, 2 using. Tiền xử lý BGR→RGB, Pillow bilinear giữ tỷ lệ, pad giữa bằng 114 và chia 255. Đường webcam trên Mac Intel, Python 3.11.18, ONNX Runtime 1.22.1 CPU tái lập đúng từng ô ma trận Colab trên chính 32 ảnh validation. Hai phiên bản preprocessing khớp tensor và xác suất trên bộ validation khi dùng cùng ORT local. ZIP không lưu giá trị parity PyTorch–ONNX để đối chiếu độc lập. Benchmark ảnh tổng hợp ở ORT intra/inter 2/1 cho p95 ONNX 3,748 ms và preprocessing + inference 7,462 ms trong lượt kiểm tra tương thích.

## Webcam mục tiêu

Hai lượt chạy classifier độc lập ở 1280×720. Các ca tĩnh TC01–TC09 có kỳ vọng do người thực hiện đặt. TC10 chuyển tư thế và không chấm accuracy.

| Chỉ số | Ban đầu | Closeout |
| --- | ---: | ---: |
| Thời lượng phiên (giây) | 277,398 | 202,634 |
| Frame phiên | 7.911 | 5.845 |
| Preview FPS | 28,519 | 28,845 |
| Classifier p95 (ms) | 10,891 | 9,657 |
| Frame khớp kỳ vọng TC01–TC09 | 1.080/2.612 | 756/1.767 |
| No Phone | 833/853 | 661/664 |
| B01 Using | 4/1.171 | 16/756 |
| B02 Talking | 243/588 | 79/347 |
| Chuỗi B01 đúng dài nhất (giây) | 0,108 | 0,241 |
| Chuỗi B02 đúng dài nhất (giây) | 3,271 | 0,690 |
| TC10 dự đoán No Phone | 456/456 | 312/312 |

Tất cả frame B01 đúng ở cả hai lượt xuất hiện trong ca phone nằm ngang. B01 không đạt 2 giây liên tục ở bất kỳ ca dương nào. Ở lượt đầu, B02 đúng 1/303 bên trái và 242/285 bên phải. Ở lượt closeout, B02 đúng 0/181 trái và 79/166 phải. Các frame liên tiếp tương quan và số đếm chỉ mô tả hai buổi thử. Log tại `training_runs/mini-pilot-v1/webcam-20261130-131838-59921.log` và `training_runs/mini-pilot-v1/webcam-close-20261130-133157.log`.

## Đánh giá và quyết định

Khác biệt đã xác minh gồm nguồn ảnh Mendeley chụp trong xe và webcam mô phỏng tại bàn. Validation có 19 ảnh dọc, 11 ảnh 4:3 và 2 ảnh ngang gần 16:9. Webcam 1280×720 còn nội dung 224×126 trên canvas, nên kích thước phone sau resize có thể là yếu tố. Log số liệu thiếu bbox phone và thông tin góc máy, tay, vị trí người và nền. Các yếu tố đó, mất cân bằng tư thế hoặc tính đại diện của nhãn vẫn là giả thuyết. Domain shift có thể đóng góp vào thất bại. Dữ liệu hiện có chưa tách được đóng góp của từng nguyên nhân.

Baseline geometry có giới hạn B01 khi phone nghiêng hoặc ngón bị che. Checkpoint baseline có A chính thức và B diagnostic. Chưa có phép so sánh classifier và geometry trên cùng frame có nhãn. Latency classifier-only và latency toàn AI Core đo hai phạm vi khác nhau. Giữ baseline vì B01/B02 webcam chưa đạt và chưa có bằng chứng thay thế an toàn. Thực nghiệm được lưu để tham khảo, không tích hợp classifier vào AI Core.

Nếu nghiên cứu tiếp, ưu tiên một lượt đối chiếu cách đóng khung giữ nguyên model, chỉ ghi số liệu. Khảo sát dữ liệu gần webcam mục tiêu sau khi xác minh quyền xử lý và split. Xem xét detector fine-tune khi có evidence detector bỏ sót phone nhỏ hoặc bị che và có bbox được cấp phép. Chưa có căn cứ mở rộng Mendeley hoặc tăng epoch. Quay lại manual A/B geometry theo [quy trình M03](TEST_PLAN.md#a-b-b01--task-0062), rồi đưa kết quả cho Reviewer trước khi chọn thuật toán và chuẩn bị closeout M03.

## Bảo toàn artifact

Ảnh, archive, weights, log và CSV riêng giữ ngoài Git. `training_runs/mini-pilot-v1/RESEARCH_SHA256SUMS` dùng đường dẫn tương đối từ gốc repo. Manifest bao gồm ZIP Mendeley, ZIP train/val, ZIP Colab, CSV, ảnh đã xuất, artifact giải nén, hai log và bản notebook byte-identical trong thư mục ignored. Chạy `shasum -a 256 -c training_runs/mini-pilot-v1/RESEARCH_SHA256SUMS` từ gốc repo. Đây là bảo toàn tại ổ đĩa hiện tại. Chưa có bản sao lưu độc lập.
