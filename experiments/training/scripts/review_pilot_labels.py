"""Review image and duplicate candidates in a local OpenCV window."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from select_pilot_samples import DECISION_FIELDS, read_csv

LABELS = ("no_phone_activity", "using_phone", "talking_on_phone")
IMAGE_CHOICES = (*LABELS, "exclude")
PAIR_CHOICES = ("exact_duplicate", "probable_augmentation", "near_identical_frame",
                "merely_similar_scene", "unresolved")
RELATED = frozenset(PAIR_CHOICES[:3])
LEFT = {2424832, 65361, 63234}
RIGHT = {2555904, 65363, 63235}


def save_decisions(path: Path, decisions: dict[str, tuple[str, str]]) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(DECISION_FIELDS)
            writer.writerows((key, *value) for key, value in sorted(decisions.items()))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def load_decisions(path: Path, valid_ids: set[str], choices: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    decisions = {}
    if path.exists():
        for row in read_csv(path):
            key = row["id"]
            if key in decisions or key not in valid_ids or row["decision"] not in choices:
                raise ValueError("Duplicate, unknown or invalid decision in review CSV")
            decisions[key] = row["decision"], row["reason"]
    return decisions


def image_action(key: int, suggestion: str) -> tuple[str, str] | None:
    if key == ord(" "):
        return (suggestion, "confirmed_suggestion") if suggestion in LABELS else None
    if ord("1") <= key <= ord("4"):
        decision = IMAGE_CHOICES[key - ord("1")]
        return decision, "unclear_or_excluded" if decision == "exclude" else "manual_label"
    return None


def resume_index(ids: list[str], decisions: dict[str, tuple[str, str]]) -> int:
    return next((i for i, identifier in enumerate(ids) if identifier not in decisions), max(0, len(ids) - 1))


def counts(decisions: dict[str, tuple[str, str]]) -> Counter:
    return Counter(label for label, _ in decisions.values())


def read_image(original: Path, relative: str) -> np.ndarray | None:
    path = (original / relative).resolve()
    if not path.is_relative_to(original.resolve()):
        raise ValueError("Image path escapes original directory")
    return cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None


def display_image(image: np.ndarray | None, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 24, np.uint8)
    if image is None:
        cv2.putText(canvas, "Unreadable image", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (230,) * 3, 1)
        return canvas
    h, w = image.shape[:2]
    scale = min(width / w, height / h, 1.)
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    h, w = resized.shape[:2]
    y, x = (height - h) // 2, (width - w) // 2
    canvas[y:y+h, x:x+w] = resized
    return canvas


def panel(images: list[np.ndarray | None], lines: list[str]) -> np.ndarray:
    width = 1080
    header = np.full((28 * len(lines) + 10, width, 3), 24, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(header, line, (12, 24 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, .56, (240,) * 3, 1, cv2.LINE_AA)
    return np.vstack((header, np.hstack([display_image(img, width // len(images), 520) for img in images])))


def review(original: Path, pilot: Path, mode: str, target: int) -> None:
    queue = read_csv(pilot / "queue.csv")
    images = {row["image_id"]: row for row in queue}
    pair_mode = mode == "pairs"
    rows = read_csv(pilot / "pairs.csv") if pair_mode else queue
    id_field = "pair_id" if pair_mode else "image_id"
    ids = [row[id_field] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate review queue")
    path = pilot / ("pair_review.csv" if pair_mode else "review.csv")
    decisions = load_decisions(path, set(ids), PAIR_CHOICES if pair_mode else IMAGE_CHOICES)
    index = resume_index(ids, decisions)
    name = "DriveGuard Pilot Review"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 1080, 700)
    try:
        while True:
            row, key_id = rows[index], ids[index]
            current = decisions.get(key_id, ("unreviewed", ""))[0]
            if pair_mode:
                left, right = (images[row[field]] for field in ("left_id", "right_id"))
                shown = [read_image(original, item["relative_path"]) for item in (left, right)]
                lines = [
                    f"{index+1}/{len(rows)}  Pair {key_id}  pHash {row['distance']}  similarity {row['aligned_similarity']}",
                    f"Left: {left['source_class']} / {left['image_id']}    Right: {right['source_class']} / {right['image_id']}",
                    f"Decision: {current}    Reviewed: {len(decisions)}/{len(rows)}",
                    "1 Exact  2 Probable augmentation  3 Near-identical frame  4 Similar scene  5 Unresolved",
                    "Left/Right Navigate  |  Q Quit",
                ]
            else:
                shown = [read_image(original, row["relative_path"])]
                if shown[0] is None:
                    skipped = (key_id in decisions and decisions[key_id] == ("exclude", "corrupt_image"))
                    if not skipped:
                        decisions[key_id] = ("exclude", "corrupt_image")
                        save_decisions(path, decisions)
                    pending = next((i for i in range(index + 1, len(ids)) if ids[i] not in decisions), None)
                    if pending is not None and not skipped:
                        index = pending
                        continue
                    current = "exclude (corrupt image)"
                stats = counts(decisions)
                accepted = sum(stats[label] for label in LABELS)
                class_goal = target // 3
                lines = [
                    f"Image {index+1}/{len(rows)}  {key_id}  {row['pool']}  Source: {row['source_class']}",
                    f"Suggested: {row['suggested_class'] or '(none)'}  |  Current: {current}",
                    f"Reviewed: {len(decisions)}  Accepted: {accepted}  Excluded: {stats['exclude']}  Remaining to {target}: {max(0, target-accepted)}",
                    "Accepted / remaining: " + "   ".join(
                        f"{label} {stats[label]}/{max(0, class_goal-stats[label])}" for label in LABELS),
                    "Space Confirm suggestion  |  1 No phone  2 Using  3 Talking  4 Exclude  |  Left/Right  Q",
                ]
            cv2.imshow(name, panel(shown, lines))
            key = cv2.waitKeyEx(100)
            if key == -1:
                if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                    return
                continue
            if key in (ord("q"), ord("Q"), 27):
                return
            if key in LEFT or key in RIGHT:
                index = min(max(index + (-1 if key in LEFT else 1), 0), len(rows) - 1)
                continue
            if pair_mode:
                choice = (PAIR_CHOICES[key - ord("1")], "manual_pair_review") if ord("1") <= key <= ord("5") else None
                if choice and (any(image is None for image in shown) or
                               (choice[0] == "exact_duplicate" and left["sha256"] != right["sha256"])):
                    choice = None
            else:
                choice = image_action(key, row["suggested_class"]) if shown[0] is not None else None
            if choice is not None:
                decisions[key_id] = choice
                save_decisions(path, decisions)
                index = min(index + 1, len(rows) - 1)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--mode", choices=("images", "pairs"), default="images")
    parser.add_argument("--target", choices=(150, 450, 900), type=int, default=150)
    args = parser.parse_args()
    review(args.audit / "original", args.pilot, args.mode, args.target)
