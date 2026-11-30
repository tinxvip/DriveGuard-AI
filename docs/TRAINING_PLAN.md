# Pilot B01/B02 với YOLO11n-cls

Checkpoint `baseline/m03-pre-training` lưu đường B01/B02 hiện tại, B03/B04 và thử nghiệm geometry A/B. M03 vẫn PENDING MANUAL VERIFICATION. Model chính thức và runtime lock giữ nguyên.

## Điều kiện trước pilot

1. Hoàn tất review nhãn và xác minh quan hệ driver, session, ảnh gốc và ảnh biến đổi theo [kiểm toán dataset](DATASET_RESEARCH.md). Điền mapping hoặc lý do loại cho từng mẫu đã rà.
2. Khóa split theo driver nếu có ID đáng tin cậy, sau đó mới xét session. Nếu không có hai loại ID, dùng split theo nhóm ảnh đã review cho pilot thăm dò. Ghi rõ hạn chế về cùng tài xế ở nhiều split. Bắt đầu với 70/15/15 và điều chỉnh theo nhóm để mỗi lớp có đủ mẫu. Nhóm duplicate hoặc ảnh biến đổi chỉ xuất hiện trong một split. Nhóm còn xung đột nhãn phải được giải quyết hoặc loại trước khi khóa.
3. Xuất cấu trúc `train`, `val`, `test`, mỗi thư mục có `no_phone_activity`, `using_phone`, `talking_on_phone`. Ưu tiên hard link cho bản kiểm tra cục bộ khi cùng filesystem và chỉ đọc file nguồn. Bản đưa lên Colab cần bỏ GPS/EXIF nhận dạng, chuẩn hóa chiều ảnh trước khi bỏ orientation và ghi hash của artifact đã xử lý. Giữ ảnh gốc cục bộ. Đối chiếu SHA-256 và phân bố lớp trước/sau. Lưu mapping ID thực tế từ Ultralytics và đối chiếu với metadata ONNX. Thứ tự logic dự án không quyết định thứ tự chỉ số của model.
4. Reviewer duyệt manifest, phân bố và cấu hình trước khi mở pilot. Test giữ riêng và chỉ dùng cho đánh giá cuối sau khi chốt checkpoint và ngưỡng bằng validation.

## Colab

- Dùng Colab GPU miễn phí nếu được cấp. Xác minh CUDA và thử một batch. Pin Python, PyTorch, Ultralytics và exporter sau khi thử tương thích trong môi trường train riêng.
- Dùng `yolo11n-cls.pt` pretrained, input 224, batch 32 nếu đủ VRAM, seed cố định, pilot 5 epoch. Lượt full sau review có tối đa 50 epoch và patience 8.
- Dùng resize giữ tỷ lệ kèm padding. Kiểm tra vùng tay, phone và tai sau transform. Giữ cùng quy ước màu và chuẩn hóa trong validation, test và ONNX Runtime. Chỉ áp dụng augmentation trên train.
- Lưu `best.pt`, `last.pt`, manifest hash và config ngoài Git. Export ONNX FP32 tĩnh, batch 1. Đối chiếu điểm, thứ tự lớp và quyết định giữa PyTorch và ONNX trên validation.
- Báo precision/recall/F1 từng lớp, macro-F1, confusion B01/B02, false positive ở hard negatives, coverage và UNKNOWN. Đo FPS/p95 trên Mac Intel và kiểm tra webcam mục tiêu cục bộ. Macro-F1 0,85 là mục tiêu nghiên cứu. Training và đánh giá held-out chưa chạy trong T03.

## T03.1 — Rà Batch 1 tại máy

Hàng đợi đã tạo với seed 6031. Dùng Terminal macOS trong phiên desktop. Từ thư mục repo, chạy:

```sh
data=datasets/mendeley-mzb4b6dff3-v1
.venv/bin/python -B experiments/training/scripts/review_pilot_labels.py \
  "$data/audit" "$data/pilot" --mode pairs
.venv/bin/python -B experiments/training/scripts/review_pilot_labels.py \
  "$data/audit" "$data/pilot" --target 150
```

Trong chế độ cặp, dùng 1 cho exact duplicate, 2 cho probable augmentation, 3 cho near-identical frame, 4 cho similar scene và 5 cho unresolved. Dùng mũi tên trái/phải để xem lại và Q để thoát. Bắt đầu từ các cặp khác lớp và xem mẫu ở cả ba dải khoảng cách. Không xác nhận quan hệ chỉ dựa vào điểm hash.

Trong chế độ ảnh, Space xác nhận gợi ý đang hiển thị. Dùng 1 cho no_phone_activity, 2 cho using_phone, 3 cho talking_on_phone, 4 cho loại hoặc chưa rõ. Trái để quay lại sửa, phải để đi tiếp và giữ nguyên trạng thái chưa rà. Q thoát. Mỗi quyết định ghi ngay vào CSV bằng thay thế nguyên tử. Khi mở lại, tool đến ảnh chưa rà đầu tiên. Dùng một phiên công cụ cho mỗi loại CSV tại một thời điểm.

Batch 1 nhắm tới khoảng 50 ảnh accepted mỗi lớp. Hàng chính chạy trước và reserve theo sau trong cùng hàng đợi. Nguồn turning và other_activities không có gợi ý negative. Chỉ dùng phím 1 nếu vùng quan sát đủ để loại trừ cả hai hành vi phone. Với các batch tiếp theo, đổi `--target 150` thành `--target 450` hoặc `--target 900`. Cả ba mốc dùng chung `review.csv`.

Sau khi hoàn tất review, chốt file `reviewed_splits.csv` với hai cột `image_id,split` cho toàn bộ ảnh đã accepted. Tỷ lệ mục tiêu train/val/test là 70/15/15, điều chỉnh theo nhóm và phân bố thật. Chỉ chạy lệnh sau khi Reviewer duyệt split:

```sh
data=datasets/mendeley-mzb4b6dff3-v1
.venv/bin/python -B experiments/training/scripts/prepare_pilot_dataset.py \
  "$data/audit" "$data/pilot" "$data/pilot/reviewed_splits.csv" "$data/pilot/export"
```

Bước xuất kiểm tra split theo SHA-256 và cặp liên quan đã xác nhận, chỉ xuất ảnh accepted, áp dụng EXIF orientation trước khi mã hóa JPEG mới và kiểm tra metadata đầu ra. Việc gỡ metadata không làm ẩn danh khuôn mặt trong pixel ảnh. Trước khi đưa lên Colab, Project Owner cần xác nhận phạm vi quyền xử lý cloud và quyền riêng tư phù hợp với record nguồn. Pilot exploratory vẫn cần ghi rõ giới hạn do chưa có mã tài xế hoặc session.

## T03.2 — Mini pilot 213 ảnh

[Notebook mini pilot](../experiments/training/notebooks/mini_pilot_training.ipynb) có 15 bước chạy độc lập. Batch mặc định 16, pretrained YOLO11n-cls, input 224, 5 epoch, seed 6031, optimizer auto. Notebook kiểm tra CUDA, ghi dependency versions, pad giữ toàn bộ khung ảnh trước khi ghi PNG trung gian và dùng ToTensor cho cả trainer train và val. Kiểm thử ONNX dùng tensor validation giống trainer. Notebook mặc định khóa cell training bằng cờ `APPROVE_TRAINING = False`.

Sau khi Reviewer cho phép xử lý cloud và training, import notebook vào Colab free, chọn GPU, chạy cell 1–3 rồi đặt ZIP sau vào `/content/mini-pilot-train-val.zip` hoặc cập nhật `ZIP_PATH` tới Drive đã duyệt. Chạy cell 4–9 và xem preview. Chỉ khi được phép train thì đổi cờ ở cell 10 rồi chạy lần lượt 10–15. Tải về `mini-pilot-artifacts.zip` và kiểm tra `shasum -a 256 -c SHA256SUMS` sau khi giải nén. Giữ test cục bộ và đóng.

- Train/val ZIP: `datasets/mendeley-mzb4b6dff3-v1/pilot/mini-v1/mini-pilot-train-val.zip`.
- SHA-256: `e6a3325deb811ebee5fc4b9b34d6d0dfdf621ca30f30c5421a244c2b0f7f740a`.
- Held-out: `datasets/mendeley-mzb4b6dff3-v1/pilot/mini-v1/export/test/`. ZIP có 182 ảnh train/val, attribution và checksum thành viên.
- Giữ nội dung ảnh ở phiên Colab riêng được duyệt. Rà quyền riêng tư của người trong ảnh, điều khoản xử lý cloud và chính sách chia sẻ trước upload. Loại EXIF/GPS không làm mất thông tin nhận dạng trong pixel. Giữ attribution và ghi rõ thay đổi dữ liệu theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Kiểm tra chỉ đọc các cell 5–8 tại Mac không thay thế cho xác minh runtime GPU, cài dependency, training hoặc ONNX parity thực tế trên Colab.

## T04.1 — Classifier webcam độc lập

Chạy trong Terminal macOS trên desktop. Dùng artifact Mini Pilot V1 đã xác minh và Terminal có quyền camera. Chỉ mô phỏng tại bàn.

```sh
cd /Users/macintoshihd/Developer/DriveGuard-AI
.venv/bin/python -B experiments/training/classifier_webcam.py \
  --artifacts training_runs/mini-pilot-v1 --camera 0 --warmup 3 --diagnostic \
  | tee "training_runs/mini-pilot-v1/webcam-$(date +%Y%m%d-%H%M%S)-$$.log"
```

Bỏ `--diagnostic` nếu chỉ cần preview và số đo chung. Trong cửa sổ preview, đợi warm-up 3 giây. Chuẩn bị tư thế rồi nhấn **R** để bắt đầu ca đang hiển thị. Giữ mỗi tư thế tĩnh khoảng 10 giây. Nhấn **R** lần nữa để kết thúc trước khi đổi tư thế. `trial_summary` chỉ tính timestamp capture trong trial. **Q** kết thúc phiên và in summary, kể cả trial đang mở. File log chỉ nhận JSON số liệu. Tool giữ ảnh trong bộ nhớ và không ghi video.

| Ca | Tư thế | Nhãn kỳ vọng |
| --- | --- | --- |
| TC01 | Không điện thoại | no_phone_activity |
| TC02 | Cầm phone thẳng | using_phone |
| TC03 | Cầm phone hơi nghiêng | using_phone |
| TC04 | Cầm phone nằm ngang | using_phone |
| TC05 | Cầm phone che một phần ngón tay | using_phone |
| TC06 | Phone gần tai trái | talking_on_phone |
| TC07 | Phone gần tai phải | talking_on_phone |
| TC08 | Tay gần tai, không có phone | no_phone_activity |
| TC09 | Phone trên bàn, tay gần nhưng không cầm | no_phone_activity |
| TC10 | Chuyển giữa cầm phone, phone gần tai và không có phone | Không chấm chuỗi đúng, quan sát transitions |

Preview hiển thị raw argmax và cả ba xác suất từ ONNX. Không áp lại softmax, ngưỡng UNKNOWN hoặc làm mượt theo thời gian. Confidence cao vẫn cần đối chiếu với tư thế thực tế.

Camera FPS ước lượng từ chênh sequence và timestamp capture. Processing FPS đo số frame đã xử lý trên thời gian thực. Preview FPS đo lượt hiển thị hoàn tất sau warm-up. Hai chỉ số có thể gần nhau vì dùng chung vòng lặp. Latency tách preprocessing, ONNX inference và toàn bộ classifier. Latency toàn bộ classifier gồm kiểm tra và giải mã xác suất, ngoài capture và preview. ORT chạy CPU với intra/inter threads 2/1. Summary ghi độ phân giải frame thực tế và p50/p95. Chuỗi đúng tính trên mẫu quan sát và ngắt nếu khoảng trống vượt 250 ms.

Sau TC10, thoát bằng Q và mở lại để kiểm tra giải phóng camera. Rà lỗi B01↔B02, dự đoán phone ở ca âm và dao động khi đổi tư thế. Các trial nhỏ chỉ kiểm tra hành vi trên webcam mục tiêu trong buổi thử. Phép đo classifier-only có phạm vi riêng với AI Core. Không diễn tập khi lái xe thật.
