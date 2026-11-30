"""Build a reproducible image queue and a bounded duplicate-review queue."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
from pathlib import Path
import random

import cv2
import numpy as np

from audit_mendeley_v1 import phash, variants

SEED = 6031
SUGGESTED = {
    "safe_driving": "no_phone_activity",
    "texting_phone": "using_phone",
    "talking_phone": "talking_on_phone",
}
LIMITS = {"safe_driving": 360, "texting_phone": 380, "talking_phone": 380,
          "turning": 60, "other_activities": 60}
PRIMARY = {"safe_driving": 60, "texting_phone": 65, "talking_phone": 65,
           "turning": 10, "other_activities": 10}
QUEUE_FIELDS = ("image_id", "relative_path", "source_class", "suggested_class", "sha256", "pool")
PAIR_FIELDS = ("pair_id", "left_id", "right_id", "distance", "aligned_similarity", "cross_class")
DECISION_FIELDS = ("id", "decision", "reason")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def image_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode()).hexdigest()[:16]


def select(rows: list[dict[str, str]], seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    classes = defaultdict(list)
    seen = set()
    for row in sorted(rows, key=lambda item: item["relative_path"]):
        label = row["original_class"]
        if row["exclusion_reason"] == "corrupt_image" or label not in LIMITS or row["sha256"] in seen:
            continue
        seen.add(row["sha256"])
        classes[label].append(row)
    primary, reserve = [], []
    for label, limit in LIMITS.items():
        eligible = classes[label]
        rng.shuffle(eligible)
        # Interleave the broad T03 groups within each class without treating them as duplicates.
        groups = defaultdict(list)
        for row in eligible:
            groups[row["duplicate_group"] or row["relative_path"]].append(row)
        ordered = []
        while groups and len(ordered) < limit:
            for key in list(groups):
                ordered.append(groups[key].pop())
                if not groups[key]:
                    del groups[key]
                if len(ordered) == limit:
                    break
        for index, row in enumerate(ordered):
            pool = "primary" if index < PRIMARY[label] else "reserve"
            target = primary if pool == "primary" else reserve
            target.append({"image_id": image_id(row["relative_path"]), "relative_path": row["relative_path"],
                           "source_class": label, "suggested_class": SUGGESTED.get(label, ""),
                           "sha256": row["sha256"], "pool": pool})
    rng.shuffle(primary)
    rng.shuffle(reserve)
    return primary + reserve


def normalized_thumbnail(image: np.ndarray) -> np.ndarray:
    values = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    values -= values.mean()
    norm = np.linalg.norm(values)
    return values / norm if norm else values


def pair_candidates(queue: list[dict[str, str]], original: Path, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cv2.setNumThreads(1)
    hashes, transforms, thumbnails = [], [], []
    ids, labels = [], []
    for row in queue:
        gray = cv2.imread(str(original / row["relative_path"]), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if gray is None:
            continue
        hashes.append(phash(gray))
        transforms.append(variants(gray))
        thumbnails.append(normalized_thumbnail(gray))
        ids.append(row["image_id"])
        labels.append(row["source_class"])

    buckets: dict[tuple[int, bool], list[tuple[int, int, int, bool]]] = defaultdict(list)
    seen = Counter()
    for left, right in combinations(range(len(ids)), 2):
        distance = min(
            min((value ^ hashes[right]).bit_count() for value in transforms[left]),
            min((value ^ hashes[left]).bit_count() for value in transforms[right]),
        )
        if distance > 6:
            continue
        cross = labels[left] != labels[right]
        band = 0 if distance <= 2 else 1 if distance <= 4 else 2
        key = band, cross
        seen[key] += 1
        examples = buckets[key]
        candidate = (left, right, distance, cross)
        if len(examples) < 6:
            examples.append(candidate)
        elif (index := rng.randrange(seen[key])) < 6:
            examples[index] = candidate

    pairs = []
    for key in sorted(buckets):
        for left, right, distance, cross in buckets[key]:
            a, b = thumbnails[left], thumbnails[right]
            similarity = max(float(np.sum(a * image)) for turn in range(4)
                             for rotated in (np.rot90(b, turn),) for image in (rotated, np.fliplr(rotated)))
            pair_id = hashlib.sha256(":".join(sorted((ids[left], ids[right]))).encode()).hexdigest()[:16]
            pairs.append({"pair_id": pair_id, "left_id": ids[left], "right_id": ids[right],
                          "distance": distance, "aligned_similarity": round(similarity, 4),
                          "cross_class": int(cross)})
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    queue = select(read_csv(args.audit / "manifest.csv"), args.seed)
    pairs = pair_candidates(queue, args.audit / "original", args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "queue.csv", QUEUE_FIELDS, queue)
    write_csv(args.output / "pairs.csv", PAIR_FIELDS, pairs)
    for filename in ("review.csv", "pair_review.csv"):
        write_csv(args.output / filename, DECISION_FIELDS, [])
    print("Queue:", dict(sorted(Counter((r["pool"], r["source_class"]) for r in queue).items())))
    print("Pair examples:", len(pairs))


if __name__ == "__main__":
    main()
