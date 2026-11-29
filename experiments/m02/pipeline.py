"""Latest detector observations, geometry, and frame-level POC signals."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Generic, TypeVar

import cv2
import numpy as np

from landmarks import Face, Faces, HAND_EDGES, Hands, angles
from phone_geometry import distances_to_box, grip_for_phone
from yolo_onnx import Array, Detection, PhoneDetector

T = TypeVar("T")
DETECTORS = ("yolo", "face", "hand")
MAX_AGES = (0.35, 0.25, 0.25)
YAW_THRESHOLD, PITCH_THRESHOLD = 25, 20
YOLO_SIZE, YOLO_CONFIDENCE = 480, 0.25
EAR_REGION_RADIUS = 0.28


@dataclass(frozen=True)
class Observation(Generic[T]):
    captured: float
    value: T


@dataclass(frozen=True)
class Signals:
    phone_usage: bool | None = None
    phone_call: bool | None = None
    looking_away: bool | None = None
    eye_closed: bool | None = None
    hand_distance: float | None = None
    ear_distance: float | None = None
    palm_distance: float | None = None
    phone_reasons: tuple[str, str] = ("waiting for observations", "waiting for observations")


@dataclass(frozen=True)
class Result:
    phones: list[Detection] | None
    face: Face | None
    hands: list[Array] | None
    pose: tuple[float, float, float] | None
    state: Signals
    ages: tuple[float | None, ...]
    pose_status: str


def distance_to_ears(phones: list[Detection], face: Face | None) -> float | None:
    if not phones or face is None or face.ears is None or face.width is None:
        return None
    return min(float(distances_to_box(face.ears, phone.box).min()) for phone in phones) / face.width


def signals(
    phones: list[Detection] | None, face: Face | None, hands: list[Array] | None,
    pose: tuple[float, float, float] | None, *, ear_at_detection: bool | None = True,
) -> Signals:
    away = None if pose is None else abs(pose[0]) > YAW_THRESHOLD or abs(pose[1]) > PITCH_THRESHOLD
    closed = None
    if face is not None and face.right_ear is not None and face.left_ear is not None:
        closed = (face.right_ear + face.left_ear) / 2 < 0.20
    if phones is None:
        return Signals(looking_away=away, eye_closed=closed,
                       phone_reasons=("YOLO unavailable or stale",) * 2)
    if face is None or face.ears is None or face.width is None:
        return Signals(looking_away=away, eye_closed=closed,
                       phone_reasons=("face/ear scale unavailable",) * 2)
    if not phones:
        return Signals(False, False, away, closed, phone_reasons=("no phone above threshold",) * 2)
    ear_distance = distance_to_ears(phones, face)
    assert ear_distance is not None
    evidence = [grip_for_phone(phone, hand, face.width) for hand in (hands or ()) for phone in phones]
    hand_distance = min((item.hand_distance for item in evidence if item.hand_distance is not None), default=None)
    palm_distance = min((item.palm_distance for item in evidence if item.palm_distance is not None), default=None)
    near_ear_now = ear_distance < EAR_REGION_RADIUS
    call = ear_at_detection if near_ear_now else False
    if call is None:
        usage, usage_reason = None, "ear unavailable on YOLO frame"
    elif call:
        usage, usage_reason = False, "B02 takes priority"
    elif any(item.supported is True for item in evidence):
        usage, usage_reason = True, "opposing fingers on phone"
    elif not evidence or any(item.supported is None for item in evidence):
        usage, usage_reason = None, "grip landmarks missing or stale"
    else:
        usage, usage_reason = False, "no opposing contact on phone"
    if call is None:
        call_reason = "ear unavailable on YOLO frame"
    elif near_ear_now:
        call_reason = "phone near ear in both frames" if call else "cached phone did not match ear"
    else:
        call_reason = "phone away from ears"
    return Signals(usage, call, away, closed, hand_distance, ear_distance, palm_distance,
                   (usage_reason, call_reason))


def fresh(observation: Observation[T] | None, now: float, max_age: float) -> T | None:
    return observation.value if observation is not None and 0 <= now - observation.captured <= max_age else None


class Pipeline:
    def __init__(
        self, resources: ExitStack, weights: Path, enabled: tuple[str, ...],
        yolo_stride: int, threads: int, video: bool, *, hand_stride: int = 1,
        size: int = YOLO_SIZE, confidence: float = YOLO_CONFIDENCE,
    ) -> None:
        model = "yolo11n.onnx" if size == 320 else f"yolo11n-{size}.onnx"
        self.phone = PhoneDetector(weights / model, threads, size, confidence) if "yolo" in enabled else None
        self.face = Faces(weights / "face_landmarker.task", video) if "face" in enabled else None
        if self.face is not None:
            resources.callback(self.face.close)
        self.hand = Hands(weights / "hand_landmarker.task", video) if "hand" in enabled else None
        if self.hand is not None:
            resources.callback(self.hand.close)
        self.yolo_stride = yolo_stride
        self.hand_stride = hand_stride
        self.processed = 0
        self.timestamp_ms = -1
        self.baseline: Array | None = None
        self.phones: Observation[list[Detection]] | None = None
        self.ear_candidates: list[Detection] | None = None
        self.faces: Observation[Face | None] | None = None
        self.hands: Observation[list[Array]] | None = None

    def process(self, frame: Array, captured: float) -> dict[str, float]:
        times = {}
        timestamp = max(self.timestamp_ms + 1, int(captured * 1000))
        self.timestamp_ms = timestamp
        if self.phone is not None and self.processed % self.yolo_stride == 0:
            start = monotonic()
            # A successful empty detection replaces the preceding bbox immediately.
            self.phones = Observation(captured, self.phone.detect(frame))
            times["yolo"] = monotonic() - start
        if self.face is not None:
            start = monotonic()
            self.faces = Observation(captured, self.face.detect(frame, timestamp))
            times["face"] = monotonic() - start
        if "yolo" in times and self.phones is not None:
            detected_face = self.faces.value if self.faces is not None and self.faces.captured == captured else None
            if detected_face is None or detected_face.ears is None or detected_face.width is None:
                self.ear_candidates = None
            else:
                self.ear_candidates = [
                    phone for phone in self.phones.value
                    if distances_to_box(detected_face.ears, phone.box).min()
                    < detected_face.width * EAR_REGION_RADIUS
                ]
        if self.hand is not None and self.processed % self.hand_stride == 0:
            start = monotonic()
            self.hands = Observation(captured, self.hand.detect(frame, timestamp))
            times["hand"] = monotonic() - start
        self.processed += 1
        return times

    def observations(self, now: float) -> tuple[list[Detection] | None, Face | None, list[Array] | None]:
        yolo_age, face_age, hand_age = MAX_AGES
        return fresh(self.phones, now, yolo_age), fresh(self.faces, now, face_age), fresh(self.hands, now, hand_age)

    def calibrate(self, now: float) -> bool:
        face = fresh(self.faces, now, 0.25)
        if face is None or face.rotation is None:
            return False
        self.baseline = face.rotation.copy()
        return True

    def evaluate(self, now: float) -> Result:
        phones, face, hands = self.observations(now)
        pose = None
        if face is None or face.rotation is None:
            pose_status = "face pose unavailable"
        elif self.baseline is None:
            pose_status = "look straight and press C"
        else:
            pose = angles(face.rotation, self.baseline)
            pose_status = "calibrated"
        ages = tuple(None if item is None else now - item.captured for item in (self.phones, self.faces, self.hands))
        ear_at_detection = None
        if self.ear_candidates is not None:
            candidate_distance = distance_to_ears(self.ear_candidates, face)
            ear_at_detection = candidate_distance is not None and candidate_distance < EAR_REGION_RADIUS
        state = signals(phones, face, hands, pose, ear_at_detection=ear_at_detection)
        return Result(phones, face, hands, pose, state, ages, pose_status)

    def render(self, frame: Array, result: Result, fps: str, debug: bool = False) -> None:
        phones, face, hands, pose, state = (
            result.phones, result.face, result.hands, result.pose, result.state
        )
        for detection in (phones or ()) if debug else ():
            x1, y1, x2, y2 = map(round, detection.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(frame, f"phone {detection.score:.2f}", (x1, max(15, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        if debug and face is not None:
            if face.ears is not None and face.width is not None:
                for ear in face.ears:
                    cv2.circle(frame, tuple(np.rint(ear).astype(int)), round(face.width * EAR_REGION_RADIUS), (0, 180, 255), 1)
            for point in face.points[np.isfinite(face.points).all(axis=1)]:
                cv2.circle(frame, tuple(np.rint(point).astype(int)), 1, (50, 220, 90), -1)
        if debug:
            for hand in hands or ():
                visible = {i: tuple(np.rint(point).astype(int)) for i, point in enumerate(hand)
                           if np.isfinite(point).all()}
                for a, b in HAND_EDGES:
                    if a in visible and b in visible:
                        cv2.line(frame, visible[a], visible[b], (255, 180, 30), 1)
                for point in visible.values():
                    cv2.circle(frame, point, 2, (255, 180, 30), -1)
        if debug:
            draw_debug_view(frame, result, fps)
        else:
            draw_panel(frame, panel_rows(result, fps, debug=False))


def status(value: bool | None) -> str:
    return "UNKNOWN" if value is None else "YES" if value else "NO"


def panel_rows(result: Result, fps: str, debug: bool) -> list[str]:
    phones, face, hands, pose, state = (
        result.phones, result.face, result.hands, result.pose, result.state
    )

    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    def angle_row(label: str, yaw_pitch_roll: tuple[float, float, float] | None) -> str:
        values = (None, None, None) if yaw_pitch_roll is None else yaw_pitch_roll
        yaw, pitch, roll = map(number, values)
        return f"{label}  Yaw {yaw}  Pitch {pitch}  Roll {roll} deg"

    rows = [fps, "D: debug   C: calibrate   Q: exit"]
    if not debug:
        flags = (state.phone_usage, state.phone_call, state.looking_away, state.eye_closed)
        return rows + ["  ".join(f"B0{i}: {status(flag)}" for i, flag in enumerate(flags, 1))]
    raw = angles(face.rotation) if face and face.rotation is not None else None
    ages = " / ".join(
        "missing" if age is None else f"{age * 1000:.0f}ms{' stale' if age > limit else ''}"
        for age, limit in zip(result.ages, MAX_AGES)
    )
    pose_reason = result.pose_status
    if pose is not None:
        beyond = [axis for axis, value, limit in zip(("yaw", "pitch"), pose, (YAW_THRESHOLD, PITCH_THRESHOLD))
                  if abs(value) > limit]
        pose_reason = " / ".join(beyond) + " over threshold" if beyond else "within thresholds"
    phone_status = None if phones is None else bool(phones)
    hand_status = None if hands is None else bool(hands)
    confidence = max((phone.score for phone in (phones or ())), default=None)
    return rows + [
        "PHONE / HAND",
        f"Phone detected: {status(phone_status)}   Confidence: {number(confidence)}",
        f"Hand detected: {status(hand_status)}   Face width: {number(face.width if face else None)} px",
        f"Distances: hand {number(state.hand_distance)} / palm {number(state.palm_distance)} / ear {number(state.ear_distance)}",
        "Age YOLO/Face/Hand: " + ages,
        f"B01 {status(state.phone_usage)}  {state.phone_reasons[0]}",
        f"B02 {status(state.phone_call)}  {state.phone_reasons[1]}",
        "HEAD POSE / EYES",
        "Calibration: " + result.pose_status,
        angle_row("Raw", raw),
        angle_row("Calibrated", pose),
        f"Thresholds: |Yaw| > {YAW_THRESHOLD} deg   |Pitch| > {PITCH_THRESHOLD} deg",
        f"B03 {status(state.looking_away)}  {pose_reason}",
        f"B04 {status(state.eye_closed)}   EAR left {number(face.left_ear if face else None)} / right {number(face.right_ear if face else None)}",
    ]


def panel_layout(
    rows: list[str], width: int, height: int,
) -> tuple[list[str], float, int] | None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    while scale >= 0.1:
        (_, text_height), baseline = cv2.getTextSize("Pitch", font, scale, 1)
        step = text_height + baseline + 4
        lines = []
        for row in rows:
            line = ""
            for word in row.split():
                candidate = f"{line} {word}" if line else word
                if line and cv2.getTextSize(candidate, font, scale, 1)[0][0] > width - 20:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
        if len(lines) * step <= height - 16 and all(
            cv2.getTextSize(line, font, scale, 1)[0][0] <= width - 20 for line in lines
        ):
            return lines, scale, step
        scale *= 0.9
    return None


def draw_debug_view(frame: Array, result: Result, fps: str) -> None:
    height, width = frame.shape[:2]
    split = round(width * 0.48)
    gain = (width - split) / width
    video = cv2.resize(frame, (round(width * gain), round(height * gain)), interpolation=cv2.INTER_AREA)
    top = (height - video.shape[0]) // 2
    frame[:] = (22, 22, 22)
    frame[top:top + video.shape[0], split:split + video.shape[1]] = video
    draw_panel(frame[:, :split], panel_rows(result, fps, debug=True))


def draw_panel(frame: Array, rows: list[str]) -> None:
    height, width = frame.shape[:2]
    layout = panel_layout(rows, width, height)
    if layout is None:
        return
    rows, scale, step = layout
    font = cv2.FONT_HERSHEY_SIMPLEX
    panel_width = max(cv2.getTextSize(row, font, scale, 1)[0][0] for row in rows) + 20
    cv2.rectangle(frame, (0, 0), (panel_width, len(rows) * step + 8), (22, 22, 22), -1)
    for index, row in enumerate(rows, 1):
        color = (80, 225, 255) if row in ("PHONE / HAND", "HEAD POSE / EYES") else (255, 255, 255)
        cv2.putText(frame, row, (10, index * step), font, scale, color, 1, cv2.LINE_AA)
