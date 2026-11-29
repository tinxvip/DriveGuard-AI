"""Validate installed M01 wheels without opening a camera or loading models."""

import argparse
from collections.abc import Callable
from importlib import import_module, metadata


def check_opencv(expected: str) -> None:
    providers = set(metadata.packages_distributions().get("cv2", ()))
    if providers != {expected}:
        raise RuntimeError(f"Expected only {expected} to provide cv2, got {providers}")


def check_torch_numpy() -> None:
    import numpy as np
    import torch

    values = np.array([1, 2], dtype=np.float32)
    tensor = torch.from_numpy(values)
    if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
        raise RuntimeError(f"Unexpected tensor: {tensor}")
    np.testing.assert_array_equal((tensor + 1).numpy(), [2, 3])


def check_cpu_nms() -> None:
    import torch
    from torchvision.ops import nms

    boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.], [20., 20., 30., 30.]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    kept = nms(boxes, scores, 0.5).tolist()
    if kept != [0, 2]:
        raise RuntimeError(f"Unexpected NMS output: {kept}")


def check_tasks() -> None:
    from mediapipe.tasks.python import BaseOptions, vision

    if not all(callable(api) for api in (
        BaseOptions, vision.FaceLandmarker.create_from_options,
        vision.HandLandmarker.create_from_options,
    )):
        raise RuntimeError("Required MediaPipe Tasks API is unavailable")


def check_onnx_cpu() -> None:
    import onnxruntime

    providers = onnxruntime.get_available_providers()
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError(f"CPUExecutionProvider unavailable: {providers}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("yolo", "mediapipe"))
    group = parser.parse_args().group
    checks: dict[str, Callable[[], object]] = {
        "import numpy": lambda: import_module("numpy"),
        "import cv2": lambda: import_module("cv2"),
    }
    if group == "yolo":
        checks.update({
            "import torch": lambda: import_module("torch"),
            "import torchvision": lambda: import_module("torchvision"),
            "import ultralytics": lambda: import_module("ultralytics").YOLO,
            "NumPy to Tensor to NumPy": check_torch_numpy,
            "Torchvision CPU NMS": check_cpu_nms,
            "one cv2 distribution": lambda: check_opencv("opencv-python"),
        })
    else:
        checks.update({
            "import mediapipe": lambda: import_module("mediapipe"),
            "Face/Hand Landmarker Tasks API": check_tasks,
            "ONNX Runtime import and CPU provider": check_onnx_cpu,
            "one cv2 distribution": lambda: check_opencv("opencv-contrib-python"),
        })
    failures = 0
    for name, check in checks.items():
        try:
            check()
        except Exception as error:
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}", flush=True)
        else:
            print(f"PASS {name}", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
