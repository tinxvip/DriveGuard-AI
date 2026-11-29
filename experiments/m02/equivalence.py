"""Compare original PyTorch and ONNX on identical public fixture inputs."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from prepare import FIXTURES, ROOT, WEIGHTS, digest
from yolo_onnx import Detection, PhoneDetector, decode, preprocess


def baseline(images: list[Path], artifact: Path, size: int) -> None:
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import non_max_suppression

    torch.set_num_threads(2)
    checkpoint = WEIGHTS / "yolo11n.pt"
    digest(checkpoint, checkpoint.name)
    model = YOLO(str(checkpoint)).model.eval().fuse()
    outputs = {"fixtures": [sha256(path.read_bytes()).hexdigest() for path in images]}
    for index, path in enumerate(images):
        frame = load(path)
        tensor, _ = preprocess(frame, size)
        expected = LetterBox(new_shape=(size, size))(image=frame)
        expected = expected[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        np.testing.assert_array_equal(tensor, expected)
        with torch.inference_mode():
            raw = model(torch.from_numpy(tensor))[0]
            (boxes,) = non_max_suppression(raw, conf_thres=0.25, iou_thres=0.45, in_place=False)
        outputs[f"raw{index}"] = raw.numpy()
        outputs[f"boxes{index}"] = boxes.numpy()
    np.savez(artifact, **outputs)


def load(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    return frame


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    area = lambda x, y: float(np.maximum(y - x, 0).prod())
    intersection = area(np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:]))
    return intersection / max(area(a[:2], a[2:]) + area(b[:2], b[2:]) - intersection, 1e-9)


def compare(images: list[Path], artifact: Path, size: int) -> None:
    model = "yolo11n.onnx" if size == 320 else f"yolo11n-{size}.onnx"
    detector = PhoneDetector(WEIGHTS / model, 2, size)
    print("Class ID", detector.phone_id)
    phone_count = 0
    with np.load(artifact) as saved:
        if saved["fixtures"].tolist() != [sha256(path.read_bytes()).hexdigest() for path in images]:
            raise ValueError("The PyTorch baseline used different fixtures or ordering")
        for index, path in enumerate(images):
            tensor, mapping = preprocess(load(path), size)
            observed = detector.raw(tensor)
            expected = saved[f"raw{index}"]
            np.testing.assert_allclose(observed[:, :4], expected[:, :4], atol=0.01, rtol=1e-4)
            np.testing.assert_allclose(observed[:, 4:], expected[:, 4:], atol=1e-4, rtol=1e-4)
            predictions = decode(observed, mapping, len(detector.names), None)
            ground_truth = saved[f"boxes{index}"]
            assert len(ground_truth) == len(predictions), (path, len(ground_truth), len(predictions))
            unmatched: list[Detection] = predictions.copy()
            min_iou, max_score = 1.0, 0.0
            for x1, y1, x2, y2, score, cls in ground_truth:
                offset = np.asarray([mapping.left, mapping.top] * 2)
                box = np.clip((np.array([x1, y1, x2, y2]) - offset) / mapping.gain,
                              0, [mapping.width, mapping.height] * 2)
                candidates = [item for item in unmatched if item.class_id == int(cls)]
                assert candidates, (path, int(cls), "class mismatch")
                match = max(candidates, key=lambda item: overlap(box, np.asarray(item.box)))
                unmatched.remove(match)
                min_iou = min(min_iou, overlap(box, np.asarray(match.box)))
                max_score = max(max_score, abs(float(score) - match.score))
            assert min_iou >= 0.99 and max_score <= 1e-4, (path, min_iou, max_score)
            filtered = decode(observed, mapping, len(detector.names), detector.phone_id)
            assert filtered == [item for item in predictions if item.class_id == detector.phone_id]
            phones = len(filtered)
            phone_count += phones
            error = np.abs(observed - expected)
            print(f"{path.name} boxes={len(predictions)} phones={phones} min_iou={min_iou:.7f} "
                  f"max_score_delta={max_score:.8f} raw_box_delta={error[:, :4].max():.6f} "
                  f"raw_score_delta={error[:, 4:].max():.8f}")
    if phone_count == 0:
        raise SystemExit("No positive phone detection; supply an additional valid fixture")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "compare"))
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--size", type=int, choices=(320, 480, 640), default=320)
    args = parser.parse_args()
    images = args.images or [FIXTURES / name for name in ("phone-positive.jpg", "phone.jpg", "bus.jpg")]
    artifact = ROOT / f".m02/equivalence-baseline-{args.size}.npz"
    (baseline if args.action == "baseline" else compare)(images, artifact, args.size)


if __name__ == "__main__":
    main()
