"""Approved M02 defaults and local asset verification."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[3]
BASELINE_HASHES = {
    "phone": "ef2ced6574ccc4ef734e2bd20c5449d1d4965342489b1c8145b378ff406eae47",
    "face": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "hand": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}


@dataclass(frozen=True, slots=True)
class AIConfig:
    phone_model: Path = Path("model_weights/yolo11n-480.onnx")
    face_model: Path = Path("model_weights/face_landmarker.task")
    hand_model: Path = Path("model_weights/hand_landmarker.task")
    input_size: int = 480
    phone_class: int = 67
    confidence: float = 0.25
    nms_iou: float = 0.45
    nms_max_detections: int = 300
    ort_threads: int = 2
    ort_inter_threads: int = 1
    yolo_stride: int = 3
    hand_stride: int = 1
    ear_threshold: float = 0.20
    yaw_threshold: float = 25
    pitch_threshold: float = 20
    phone_ttl: float = 0.35
    face_ttl: float = 0.25
    hand_ttl: float = 0.25
    ear_region_radius: float = 0.28

    def __post_init__(self) -> None:
        if (type(self.input_size) is not int or self.input_size != 480 or
                type(self.phone_class) is not int or self.phone_class != 67):
            raise ValueError("Expected the approved static 480 model and phone class 67")
        for number in (self.ort_threads, self.ort_inter_threads, self.yolo_stride,
                       self.hand_stride, self.nms_max_detections):
            if type(number) is not int or number < 1:
                raise ValueError("Thread counts, stride and detection limit must be positive integers")
        for value in (self.confidence, self.nms_iou, self.ear_threshold, self.ear_region_radius):
            if not 0 < value < 1:
                raise ValueError("Confidence, NMS and geometry fractions must be between 0 and 1")
        if not 0 < self.yaw_threshold <= 180 or not 0 < self.pitch_threshold <= 90:
            raise ValueError("Pose thresholds out of range")
        if any(not math.isfinite(value) or value <= 0 for value in
               (self.phone_ttl, self.face_ttl, self.hand_ttl)):
            raise ValueError("Freshness limits must be finite and positive")
        for path, suffix in ((self.phone_model, ".onnx"), (self.face_model, ".task"), (self.hand_model, ".task")):
            if not isinstance(path, Path) or path.suffix != suffix:
                raise ValueError(f"Expected a pathlib.Path with suffix {suffix}")

    def model_path(self, detector: str) -> Path:
        path = {"phone": self.phone_model, "face": self.face_model, "hand": self.hand_model}[detector]
        resolved = (ROOT / path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        return resolved

    def verify_assets(self) -> dict[str, str]:
        verified = {}
        for detector, expected in BASELINE_HASHES.items():
            with self.model_path(detector).open("rb") as model:
                digest = file_digest(model, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"{detector} model SHA-256 differs from M02")
            verified[detector] = digest
        return verified
