# Kiểm toán Multi-Class Driver Behavior Image Dataset

Nguồn duy nhất được duyệt cho T03 là [Mendeley Data v1](https://data.mendeley.com/datasets/mzb4b6dff3/1), DOI `10.17632/mzb4b6dff3.1`, CC BY 4.0. Tác giả là Arafat Sahin Afridi, Arafath Kafy, Ms. Nazmun Nessa Moon và Md. Shahriar Shakil. RECORD metadata và checksum thuộc đúng bản Mendeley, không suy từ bản tải ở kho khác.

[Bài báo](https://pmc.ncbi.nlm.nih.gov/articles/PMC12019831/) công bố 7.286 ảnh, 178 tài xế, nhiều góc camera điện thoại, ánh sáng và loại xe. Bài báo mô tả cả augmentation online và biến thể lưu chung thư mục, do đó cần xác minh nhóm ảnh gốc và biến thể. Bố cục xe buýt/xe cá nhân và camera điện thoại cần đối chiếu riêng với webcam laptop của dự án.

## Mapping chờ review ảnh

| Lớp nguồn | Mapping khi đủ evidence |
| --- | --- |
| `texting_phone` | `using_phone` nếu thấy đang thao tác phone. |
| `talking_phone` | `talking_on_phone` nếu phone gần tai. Định nghĩa nguồn rộng hơn B02 và gồm cả cầm điện thoại khi gọi. |
| `safe_driving` | `no_phone_activity` nếu vùng cần quan sát đủ rõ để loại trừ B01 và B02. |
| `turning`, `other_activities` | Chỉ gán `no_phone_activity` khi đã rà. Giữ các ca phone trên bàn, tay gần phone, nói với hành khách hoặc tay gần tai làm ca âm khó khi loại trừ được phone activity. |

Manifest gốc ghi đường dẫn tương đối với thư mục `original`, nguồn, DOI phiên bản, lớp nguồn, lớp đích, driver/session ID, nhóm trùng, split, SHA-256 và lý do loại. Các mẫu chưa rà có lý do chờ review. Không suy diễn driver/session từ tên ảnh, số thứ tự hoặc khuôn mặt. Giữ manifest và mọi ảnh ngoài Git.

## Tái hiện kiểm toán

```sh
.venv/bin/python -B experiments/training/scripts/audit_mendeley_v1.py \
  datasets/mendeley-mzb4b6dff3-v1/archive.zip \
  datasets/mendeley-mzb4b6dff3-v1/audit-review \
  --download-date 2026-11-30
```

Dùng một thư mục output mới nếu chạy lại. Script kiểm tra checksum, đường dẫn và ngân sách ổ đĩa trước khi giải nén. SHA-256 phát hiện ảnh trùng byte. pHash DCT 63 bit với khoảng cách Hamming tối đa 6 tìm cặp ứng viên cùng bố cục, gồm một số ảnh đổi kích thước, lật, xoay 90° và crop trung tâm. Hash chịu được một số thay đổi sáng. Phương pháp có thể bỏ sót crop lệch, xoay góc nhỏ, thay đổi phối cảnh hoặc ảnh cùng session. Cặp gần giống và nhóm nối chuỗi cần review trước khi dùng làm split.

## Review trước khi khóa split

Rà nhóm khác lớp trước. Xem từng ảnh cùng các ảnh liên quan trong máy cục bộ. Nếu chưa phân biệt được ảnh trùng có nhãn sai với nhiều frame liên tiếp của cùng thao tác, giữ cả nhóm ngoài pilot cho đến khi xác minh. Sau đó rà positive theo tiêu chí phone gần tai hoặc thao tác màn hình, rồi rà negative và loại mẫu không quan sát đủ. Khi xác nhận biến thể có cùng ảnh nguồn, gán cùng nhóm. Không lấy biến thể có sẵn làm bằng chứng độc lập cho test.

Khi không có driver/session ID, có thể hỏi tác giả manifest ánh xạ mẫu sang mã ẩn danh và ảnh nguồn. Nếu chỉ làm thử nghiệm thăm dò, giữ từng nhóm ảnh đã review trong một split và ghi rõ rủi ro cùng tài xế, cùng xe hoặc cùng phiên chụp vẫn xuất hiện ở nhiều split. Kết quả thăm dò chưa đủ để thay baseline.

## Kết quả T03 ngày 30/11/2026

- ZIP Mendeley v1 có 2.556.850.881 byte, SHA-256 `427fec9d689a22856c51c7773adc6024158d5b228e36b2c9b58a13ce9af41c8c` khớp nguồn. Giải nén 2.559.284.886 byte và giữ nguyên byte ảnh gốc. ZIP có một thư mục gốc, năm thư mục lớp và không có file sidecar driver/session.
- Có 7.286 file theo phần mở rộng, khớp tổng và từng lớp trong bài báo. OpenCV giải mã được 7.276 ảnh, phổ biến nhất là 640×480 (6.629 ảnh). Có 7.076 JPEG và 200 PNG theo chữ ký file. 10 file đuôi JPG không có chữ ký JPEG/PNG và không giải mã được. Loại 6 file ở `other_activities` và 4 ở `turning` khỏi tập train dự kiến.
- Không có nhóm trùng byte. pHash trả 122.398 cặp ứng viên, nối thành 113 nhóm gồm 6.819 ảnh. Có 53 nhóm khác lớp và nhóm lớn nhất có 3.637 ảnh. Đây là nhóm sàng lọc rộng. Hiện tượng nối chuỗi qua các frame có bố cục giống nhau có thể gom ảnh không cùng nguồn. Chưa dùng các nhóm này làm split hoặc coi chúng là bằng chứng xác nhận augmentation.
- Trong 7.276 ảnh đọc được, 436 có timestamp EXIF và 34 có trường GPS. Không dùng timestamp thay mã session, không ghi tọa độ vào báo cáo. Chưa xác minh được 178 tài xế từ nội dung archive. Bản dùng trên Colab cần bỏ metadata nhận dạng và xử lý chiều ảnh trước.
- Manifest có 7.286 dòng. Có 10 file hỏng, 6.551 ảnh chờ review nhóm khác lớp và 725 ảnh chờ review nhãn. Chưa có ảnh nào gán nhãn đích hoặc split. Chất lượng nhãn phone gần tai, tỷ lệ phone nhìn thấy, che tay, góc nhìn và hard negatives cần review ảnh cục bộ trước khi khóa dataset.

## T03.1 — Hàng đợi xác minh near-duplicate

Phép thử chỉ đọc trên 240 ảnh lấy bằng seed 6031 từ nhóm lớn nhất cho 47, 144 và 347 cặp pHash có biến thể ở ngưỡng tối đa 2, 4 và 6. Số cặp khác lớp nguồn tương ứng là 9, 49 và 180. Với pHash gốc, tổng tương ứng là 47, 144 và 346. Cả ngưỡng lẫn chaining đều cần kiểm tra. Một cặp không khớp nhãn nguồn có thể là ảnh gần giống nhưng khác hành vi.

Pilot giữ tối đa 36 cặp, chia theo khoảng cách 0–2, 3–4 và 5–6, với mẫu cùng lớp và khác lớp. Điểm tương đồng trên thumbnail đã căn chỉnh bổ sung thông tin cho người rà. Cả hai điểm số chỉ gợi ý cặp. Trong chế độ cặp ảnh, phím 1 chỉ nhận khi SHA-256 giống nhau. Phím 2 và 3 dùng khi người rà xác nhận quan hệ biến đổi hoặc gần như cùng frame. Phím 4 giữ nhận xét giống bối cảnh. Phím 5 dành cho cặp chưa rõ.

Bước xuất chỉ gom SHA-256 giống nhau và các liên kết được xác nhận bằng quyết định 1–3. Liên kết đã xác nhận qua ảnh trung gian vẫn buộc cùng split. Cặp 4 không gom. Cặp 5 và cặp mẫu chưa rà chặn xuất nếu chạm test. Hàng đợi cặp là mẫu chẩn đoán, còn ảnh ngoài mẫu có thể vẫn liên quan. Tiếp tục rà ảnh sát nhau trước khi khóa split.

### Email nháp gửi tác giả

**Subject: Request for anonymized split metadata for Mendeley dataset v1**

Dear authors,

I am preparing a small academic pilot using the Multi-Class Driver Behavior Image Dataset, DOI 10.17632/mzb4b6dff3.1. Could you share an anonymized image-to-driver and image-to-session manifest, if available? Could you also confirm whether v1 contains offline-augmented images and, if so, provide the mapping from each variant to its original image? An official split or annotation guidance for Talking Phone would also help. No names, locations or personal identifiers are needed.

Thank you,
DriveGuard-AI Project Owner

## T03.2 — Audit cuối cho 213 ảnh accepted

Bốn CSV gốc giữ nguyên. Xác nhận 213 accepted, 0 excluded, 36/36 quyết định cặp. Không có hai ảnh accepted nào nối qua nhóm đã xác nhận. Cả 213 file khớp SHA-256 nguồn và giải mã được. pHash trực tiếp trên 22.578 cặp phát hiện 18 cặp có Hamming ≤ 6, gồm 14 cặp khác nhãn đích. Điểm tương đồng thumbnail lớn nhất trong các cặp khác nhãn là 0,971893. Không cặp nào chạm ngưỡng rà lại/xử lý bảo thủ 0,98 và không phát hiện xung đột trên nhóm đã xác nhận. Điểm 0,98 là ngưỡng vận hành của audit, chưa được hiệu chuẩn như phép xác nhận duplicate. Tất cả 18 cặp còn chưa xác nhận được giữ cùng split để hạn chế leakage. Không cần thêm lượt rà bắt buộc cho pilot. Chưa xác minh quan hệ của các ảnh ngoài dải hash.

Seed 6031 tạo 195 nhóm phân bổ, gồm 178 ảnh đơn, 16 nhóm hai ảnh và một nhóm ba ảnh. Các nhóm này bao gồm ràng buộc phòng leakage. Tỷ lệ 150/32/31 là exploratory group-based. Không có driver/session ID để xác minh tách tài xế độc lập.

| Nhãn | Train | Val | Test |
| --- | ---: | ---: | ---: |
| no_phone_activity | 58 | 12 | 12 |
| using_phone | 49 | 11 | 10 |
| talking_on_phone | 43 | 9 | 9 |

Audit và manifest nằm tại `datasets/mendeley-mzb4b6dff3-v1/pilot/mini-v1/`. [Nguồn Mendeley v1](https://data.mendeley.com/datasets/mzb4b6dff3/1)
