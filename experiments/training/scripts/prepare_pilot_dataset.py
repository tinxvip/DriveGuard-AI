"""Export only explicitly accepted and split-assigned pilot images."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from review_pilot_labels import IMAGE_CHOICES, LABELS, PAIR_CHOICES, RELATED, load_decisions
from select_pilot_samples import read_csv, write_csv

SPLITS = {"train", "val", "test"}


def validate_assignments(queue: list[dict[str, str]], decisions: dict[str, tuple[str, str]],
                         pairs: list[dict[str, str]], pair_review: dict[str, tuple[str, str]],
                         assignments: list[dict[str, str]]) -> dict[str, str]:
    images = {row["image_id"]: row for row in queue}
    if len(images) != len(queue):
        raise ValueError("Duplicate queue ID")
    accepted = {key for key, (label, _) in decisions.items() if label in LABELS}
    splits = {row["image_id"]: row["split"] for row in assignments}
    if (not accepted or len(splits) != len(assignments) or set(splits) != accepted
            or set(splits.values()) != SPLITS):
        raise ValueError("Assign each accepted image exactly once using train, val and test")
    labels_by_split = defaultdict(set)
    for key, split in splits.items():
        labels_by_split[split].add(decisions[key][0])
    if any(labels_by_split[split] != set(LABELS) for split in SPLITS):
        raise ValueError("Each split must contain all three target classes")

    parent = dict.fromkeys(images)
    for key in parent:
        parent[key] = key

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    by_digest = {}
    for key, row in images.items():
        first = by_digest.setdefault(row["sha256"], key)
        parent[find(key)] = find(first)
    for pair in pairs:
        left, right = pair["left_id"], pair["right_id"]
        decision = pair_review.get(pair["pair_id"], ("unresolved", ""))[0]
        if decision == "exact_duplicate" and images[left]["sha256"] != images[right]["sha256"]:
            raise ValueError("Exact duplicate decision must match SHA-256")
        if decision in RELATED:
            parent[find(left)] = find(right)
        elif decision == "unresolved" and ("test" in (splits.get(left), splits.get(right))):
            raise ValueError("Resolve sampled pairs touching held-out before export")
    by_group = defaultdict(set)
    for key, split in splits.items():
        by_group[find(key)].add(split)
    if any(len(parts) > 1 for parts in by_group.values()):
        raise ValueError("Confirmed duplicate group spans splits")
    return splits


def export_image(source: Path, target: Path) -> None:
    with Image.open(source) as original:
        oriented = ImageOps.exif_transpose(original).convert("RGB")
        clean = Image.new("RGB", oriented.size)
        clean.paste(oriented)
        clean.save(target, format="JPEG", quality=95)
    with Image.open(target) as result:
        if result.getexif() or set(result.info) - {"jfif", "jfif_version", "jfif_unit", "jfif_density"}:
            raise ValueError("Unexpected metadata in exported image")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(original: Path, pilot: Path, split_file: Path, output: Path) -> None:
    queue, pairs = (read_csv(pilot / filename) for filename in ("queue.csv", "pairs.csv"))
    decisions = load_decisions(pilot / "review.csv", {row["image_id"] for row in queue}, IMAGE_CHOICES)
    pair_review = load_decisions(pilot / "pair_review.csv", {row["pair_id"] for row in pairs}, PAIR_CHOICES)
    splits = validate_assignments(queue, decisions, pairs, pair_review, read_csv(split_file))
    if output.exists():
        raise FileExistsError(output)
    records, counts = [], Counter()
    with TemporaryDirectory(prefix=".pilot-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        for row in queue:
            key = row["image_id"]
            if key not in splits:
                continue
            if len(key) != 16 or any(character not in "0123456789abcdef" for character in key):
                raise ValueError("Invalid image ID")
            source = (original / row["relative_path"]).resolve()
            if not source.is_relative_to(original.resolve()) or digest(source) != row["sha256"]:
                raise ValueError("Source path or SHA-256 differs from review queue")
            label, split = decisions[key][0], splits[key]
            relative = Path(split) / label / f"{key}.jpg"
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            export_image(source, target)
            records.append({"image_id": key, "split": split, "mapped_class": label,
                            "relative_path": relative.as_posix(), "sha256": digest(target)})
            counts[split, label] += 1
        write_csv(staged / "export_manifest.csv",
                  ("image_id", "split", "mapped_class", "relative_path", "sha256"), records)
        staged.rename(output)
    print("Exported distribution:", dict(sorted(counts.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("reviewed_splits", type=Path, help="Reviewer-approved CSV with image_id,split")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.audit / "original", args.pilot, args.reviewed_splits, args.output)
