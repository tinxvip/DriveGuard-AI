# Nguồn, phiên bản và giấy phép model M02

Weights ở `model_weights/` và ảnh mẫu ở `.m02/fixtures/`. Hai thư mục được Git ignore.

| Artifact | Phiên bản và nguồn | SHA-256 kiểm tra ngày 29/11/2026 |
|---|---|---|
| `yolo11n.pt` | [Checkpoint COCO của Ultralytics, assets v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `yolo11n.onnx` | Export cục bộ từ checkpoint trên bằng Ultralytics 8.3.40, Torch 2.2.2, ONNX 1.17.0 | `02b0de307a513b76bdf8325e7dad6fb6400d450810896ccea97fc8de06df665a` |
| `face_landmarker.task` | [Google MediaPipe, float16/1](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `hand_landmarker.task` | [Google MediaPipe, float16/1](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |

YOLO11 dùng AGPL-3.0 hoặc Enterprise theo nhà phát hành. Metadata artifact ONNX khai báo AGPL-3.0. Model card của FaceMesh, BlazeFace, Blendshape và Hand Tracking ghi Apache-2.0. Cần đối chiếu điều khoản cho toàn bộ bundle và các thông báo đi kèm trước khi phân phối. [YOLO11](https://docs.ultralytics.com/models/yolo11) · [FaceMesh v2](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) · [BlazeFace](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf) · [Blendshape v2](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf) · [Hand Tracking](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20%28Lite_Full%29%20with%20Fairness%20Oct%202021.pdf)

Export YOLO dùng `320×320`, batch 1, CPU, FP32, hình dạng tĩnh, opset 17 và `simplify=False`. Exporter ONNX của Ultralytics 8.3.40 xuất head trực tiếp. Script kiểm tra graph không chứa node `NonMaxSuppression`. Metadata có ngày export, nên hash của bản export lại có thể thay đổi. Hai bundle MediaPipe được tải nguyên bản và dùng delegate CPU.

Ảnh thử công khai gồm COCO val2017 ID 1296 và 343706, ảnh demo bus của Ultralytics và hai fixture thử MediaPipe, lưu riêng ngoài Git. Xem URL chính xác trong [script chuẩn bị](../experiments/m02/prepare.py). Giấy phép ảnh COCO theo ảnh gốc, do đó việc thử cục bộ không gộp ảnh vào sản phẩm. [COCO Terms of Use](https://cocodataset.org/#termsofuse) · [Google Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [Google Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)

Host ảnh COCO cũ trả lỗi xác minh tên chứng chỉ TLS trong phiên thử. Script dùng HTTPS của bucket COCO trên S3 và giữ kiểm tra TLS mặc định.

## ONNX tĩnh cho TASK 003.1

Hai bản thử nghiệm xuất từ cùng checkpoint YOLO11n, cùng chế độ CPU FP32, batch 1, opset 17, không nhúng NMS. ONNX checker đã chạy khi export.

| Artifact | Input | Output | SHA-256 |
|---|---|---|---|
| `yolo11n-480.onnx` | `[1,3,480,480]` | `[1,84,4725]` | `ef2ced6574ccc4ef734e2bd20c5449d1d4965342489b1c8145b378ff406eae47` |
| `yolo11n-640.onnx` | `[1,3,640,640]` | `[1,84,8400]` | `e4ef811b66098f05790ac99198b8e89cb5b001659d0194c8a7df9aca4ced4a8f` |

Trình chạy xác thực shape và dtype trước khi gọi ONNX Runtime. `prepare.py export --size 480` và `--size 640` tạo các file có hậu tố riêng.

## Artifact baseline nghiệm thu

POC đã nghiệm thu dùng yolo11n-480.onnx trong bảng trên cùng hai bundle MediaPipe gốc. Bản 320 và 640 thuộc đối chiếu M02. Giữ prepare.py và equivalence.py trong experiments/m02 để tái tạo, đối chiếu artifact. Model và fixture nằm trong các thư mục đã ignore.
