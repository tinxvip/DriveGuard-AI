"""Local ONNX phone inference using the admitted M02 geometry and decoder."""
import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import AIConfig
from ..types import Array, BoundingBox, DetectorMetadata, FrameInput, Observation, PhoneDetection, Validity


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    gain: float
    left: int
    top: int


def preprocess(frame: Array, size: int = 320) -> tuple[Array, Letterbox]:
    height, width = frame.shape[:2]
    gain = min(size / width, size / height)
    w, h = round(width * gain), round(height * gain)
    left, top = round((size - w) / 2 - 0.1), round((size - h) / 2 - 0.1)
    resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized, top, size - h - top, left, size - w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return tensor, Letterbox(width, height, gain, left, top)


def decode(
    output: Array, mapping: Letterbox, class_count: int,
    class_id: int | None, confidence: float = 0.25, iou: float = 0.45, limit: int = 300,
) -> list[PhoneDetection]:
    if output.ndim != 3 or output.shape[:2] != (1, 4 + class_count):
        raise ValueError(f"Expected [1, 4 + classes, anchors], got {output.shape}")
    rows = output[0].T
    # Match Ultralytics single-label NMS: choose the best class before filtering.
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + classes]
    keep = np.isfinite(rows[:, :4]).all(axis=1) & np.isfinite(scores) & (scores > confidence)
    keep &= (rows[:, 2:4] > 0).all(axis=1)
    if class_id is not None:
        keep &= classes == class_id
    rows, scores, classes = rows[keep], scores[keep], classes[keep]
    if not len(rows):
        return []
    center, size = rows[:, :2], rows[:, 2:4]
    corners = center - size / 2
    xywh = np.column_stack((corners, size))
    kept = cv2.dnn.NMSBoxesBatched(
        xywh.tolist(), scores.tolist(), classes.tolist(), confidence, iou, top_k=0,
    )
    detections = []
    offset = np.array([mapping.left, mapping.top] * 2)
    for index in np.asarray(kept, dtype=int).ravel()[:limit]:
        box = np.r_[corners[index], corners[index] + size[index]]
        box = np.clip((box - offset) / mapping.gain, 0, [mapping.width, mapping.height] * 2)
        if np.any(box[2:] <= box[:2]):
            continue
        detections.append(PhoneDetection(BoundingBox(*map(float, box)), float(scores[index]), int(classes[index])))
    return detections



class PhoneDetector:
    def __init__(self, config: AIConfig = AIConfig(), *, session_factory: Callable[[Path], Any] | None = None) -> None:
        path = config.model_path("phone")
        if session_factory is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = config.ort_threads
            options.inter_op_num_threads = config.ort_inter_threads
            session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        else:
            session = session_factory(path)
        self.config = config
        self.session = session
        try:
            (self.input,) = session.get_inputs()
            (self.output,) = session.get_outputs()
            metadata = session.get_modelmeta().custom_metadata_map
            names = ast.literal_eval(metadata["names"])
            if (metadata.get("task") != "detect" or not isinstance(names, dict)
                    or set(names) != set(range(80))
                    or [key for key, name in names.items() if name == "cell phone"] != [config.phone_class]):
                raise ValueError("Unexpected YOLO task or COCO class mapping")
            size = config.input_size
            anchors = sum((size // stride) ** 2 for stride in (8, 16, 32))
            if self.input.shape != [1, 3, size, size] or self.input.type != "tensor(float)":
                raise ValueError("Unexpected ONNX input metadata")
            if self.output.shape != [1, 84, anchors] or self.output.type != "tensor(float)":
                raise ValueError("Unexpected ONNX output metadata")
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise ValueError("Expected only CPUExecutionProvider")
        except Exception:
            self.close()
            raise

    def detect(self, frame: FrameInput) -> Observation[tuple[PhoneDetection, ...]]:
        meta = DetectorMetadata(frame.sequence, frame.captured_monotonic)
        try:
            frame.validate()
        except ValueError as error:
            return Observation(meta, Validity.INVALID, reason=str(error))
        session = self.session
        if session is None:
            return Observation(meta, Validity.FAILED, reason="Phone detector closed")
        try:
            cfg = self.config
            tensor, mapping = preprocess(frame.pixels_bgr, cfg.input_size)
            (output,) = session.run([self.output.name], {self.input.name: tensor})
            if list(output.shape) != self.output.shape or output.dtype != np.float32:
                raise ValueError("Unexpected ONNX output array")
            phones = decode(output, mapping, 80, cfg.phone_class, cfg.confidence, cfg.nms_iou, cfg.nms_max_detections)
            return Observation(meta, Validity.VALID, tuple(phones))
        except Exception as error:
            return Observation(meta, Validity.FAILED, reason=str(error))

    def close(self) -> None:
        session, self.session = self.session, None
        # ORT exposes no public close; releasing the owned reference frees the native session.
        if session is not None and callable(close := getattr(session, "close", None)):
            close()

    def __enter__(self) -> "PhoneDetector":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
