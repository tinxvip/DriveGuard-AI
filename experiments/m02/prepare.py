"""Download pinned upstream assets and export the FP32 YOLO model."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "model_weights"
FIXTURES = ROOT / ".m02/fixtures"
GOOGLE = "https://storage.googleapis.com"
ASSETS = {
    WEIGHTS / "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    WEIGHTS / "face_landmarker.task": f"{GOOGLE}/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    WEIGHTS / "hand_landmarker.task": f"{GOOGLE}/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    FIXTURES / "portrait.jpg": f"{GOOGLE}/mediapipe-assets/portrait.jpg",
    FIXTURES / "thumb_up.jpg": f"{GOOGLE}/mediapipe-assets/thumb_up.jpg",
    FIXTURES / "phone.jpg": "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000343706.jpg",
    FIXTURES / "phone-positive.jpg": "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000001296.jpg",
    FIXTURES / "bus.jpg": "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.40/ultralytics/assets/bus.jpg",
}


MODEL_HASHES = {
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}


def digest(path: Path, name: str) -> str:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = MODEL_HASHES.get(name)
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name}: {actual}")
    return actual


def export(size: int) -> None:
    checkpoint = WEIGHTS / "yolo11n.pt"
    digest(checkpoint, checkpoint.name)
    import tempfile

    if size == 320:
        source = checkpoint
        export_model(source, size, checkpoint.with_suffix(".onnx"))
        return
    with tempfile.TemporaryDirectory(dir=WEIGHTS) as temporary:
        source = Path(temporary) / f"yolo11n-{size}.pt"
        source.write_bytes(checkpoint.read_bytes())
        export_model(source, size, WEIGHTS / source.with_suffix(".onnx").name)


def export_model(source: Path, size: int, destination: Path) -> None:
    import onnx
    from ultralytics import YOLO

    path = YOLO(str(source)).export(
        format="onnx", imgsz=size, batch=1, device="cpu", half=False,
        dynamic=False, simplify=False, opset=17,
    )
    model = onnx.load(path)
    onnx.checker.check_model(model)
    if any(node.op_type == "NonMaxSuppression" for node in model.graph.node):
        raise RuntimeError("Unexpected embedded NMS")
    for tensor in (*model.graph.input, *model.graph.output):
        print(tensor.name, onnx.helper.printable_type(tensor.type))
    print("opsets", [(item.domain, item.version) for item in model.opset_import])
    print("metadata", {item.key: item.value for item in model.metadata_props})
    Path(path).replace(destination)
    print("sha256", hashlib.sha256(destination.read_bytes()).hexdigest(), destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "export"))
    parser.add_argument("--size", type=int, choices=(320, 480, 640), default=320)
    args = parser.parse_args()
    if args.action == "export":
        export(args.size)
        return
    for path, url in ASSETS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            partial = path.with_suffix(".part")
            try:
                with urlopen(url, timeout=30) as response, partial.open("wb") as output:
                    copyfileobj(response, output)
                digest(partial, path.name)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        print(digest(path, path.name), path.relative_to(ROOT), url)


if __name__ == "__main__":
    main()
