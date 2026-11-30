"""Finalize the reviewed Mendeley mini pilot and package train/val only."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import random
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile
import hashlib

import cv2
import numpy as np
from PIL import Image, ImageOps

from audit_mendeley_v1 import phash
from prepare_pilot_dataset import digest, prepare
from review_pilot_labels import IMAGE_CHOICES, LABELS, PAIR_CHOICES, RELATED, load_decisions
from select_pilot_samples import DECISION_FIELDS, SEED, normalized_thumbnail, read_csv, write_csv

SPLITS = ("train", "val", "test")
RATIOS = (.70, .15, .15)
ATTRIBUTION = """Multi-Class Driver Behavior Image Dataset, Mendeley Data v1.
Arafat Sahin Afridi, Arafath Kafy, Ms. Nazmun Nessa Moon, Md. Shahriar Shakil.
DOI: 10.17632/mzb4b6dff3.1
Source: https://data.mendeley.com/datasets/mzb4b6dff3/1
License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Changes: selected and manually remapped labels, grouped into exploratory splits,
EXIF orientation applied, metadata stripped, JPEG re-encoded.
This package contains train and validation only.
"""


def components(ids, edges):
    groups = {key: {key} for key in ids}
    for a, b in edges:
        if groups[a] is not groups[b]:
            joined = groups[a] | groups[b]
            for key in joined:
                groups[key] = joined
    return sorted({tuple(sorted(value)) for value in groups.values()})


def split_groups(groups, labels, seed=SEED):
    """Greedily place intact groups closest to stratified target counts."""
    rng = random.Random(seed)
    order = sorted(tuple(sorted(group)) for group in groups)
    rng.shuffle(order)
    order.sort(key=len, reverse=True)
    totals = Counter(labels.values())
    counts = {split: Counter() for split in SPLITS}
    result = {}
    for group in order:
        change = Counter(labels[key] for key in group)

        def cost(index):
            current = counts[SPLITS[index]]
            ratio = RATIOS[index]
            return sum((2 * (current[label] - totals[label] * ratio) * n + n * n)
                       / totals[label] for label, n in change.items())

        split = SPLITS[min(range(len(SPLITS)), key=cost)]
        counts[split].update(change)
        result.update(dict.fromkeys(group, split))
    if any(set(counts[split]) != set(LABELS) for split in SPLITS):
        raise ValueError("Could not represent all classes without cutting groups")
    return result


def audit_candidates(original, images, labels):
    cv2.setNumThreads(1)
    hashes, thumbs = {}, {}
    for key in sorted(labels):
        row = images[key]
        path = (original / row["relative_path"]).resolve()
        if not path.is_relative_to(original.resolve()) or digest(path) != row["sha256"]:
            raise ValueError("Unexpected source path or hash")
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Accepted image is unreadable")
        hashes[key], thumbs[key] = phash(gray), normalized_thumbnail(gray)
    results = []
    for a, b in combinations(hashes, 2):
        distance = (hashes[a] ^ hashes[b]).bit_count()
        if distance > 6:
            continue
        alignment = max(float(np.sum(thumbs[a] * image)) for turn in range(4)
                        for rotated in (np.rot90(thumbs[b], turn),)
                        for image in (rotated, np.fliplr(rotated)))
        conflict = labels[a] != labels[b]
        # A high thumbnail score is a quarantine rule, not a duplicate verdict.
        action = "defer_label_conflict" if conflict and alignment >= .98 else "keep_together_precaution"
        results.append({"left_id": a, "right_id": b, "distance": distance,
                        "aligned_similarity": round(alignment, 6),
                        "different_target_labels": int(conflict), "action": action})
    return results


def package(export, archive):
    rows = read_csv(export / "export_manifest.csv")
    paths = set()
    for row in rows:
        relative = PurePosixPath(row["relative_path"])
        if (relative.is_absolute() or len(relative.parts) != 3 or
                relative.parts[:2] != (row["split"], row["mapped_class"]) or
                row["split"] not in SPLITS or row["mapped_class"] not in LABELS or
                relative.suffix != ".jpg" or relative.as_posix() in paths):
            raise ValueError("Invalid export manifest")
        paths.add(relative.as_posix())
        path = export / relative
        if digest(path) != row["sha256"]:
            raise ValueError("Export hash mismatch")
        with Image.open(path) as image:
            image.load()
            if image.format != "JPEG" or image.mode != "RGB" or image.getexif() or set(image.info) - {
                "jfif", "jfif_version", "jfif_unit", "jfif_density"
            }:
                raise ValueError("Invalid exported image or metadata")
    train_val = {row["relative_path"]: row["sha256"] for row in rows if row["split"] != "test"}
    with ZipFile(archive, "x", compression=ZIP_STORED) as output:
        for path in sorted(train_val):
            output.write(export / path, path)
        output.writestr("SHA256SUMS", "".join(f"{sha}  {path}\n" for path, sha in sorted(train_val.items())))
        output.writestr("ATTRIBUTION.txt", ATTRIBUTION)
    with ZipFile(archive) as output:
        if output.testzip() or sorted(output.namelist()) != sorted([*train_val, "SHA256SUMS", "ATTRIBUTION.txt"]):
            raise ValueError("Unexpected ZIP contents or CRC")
        for path, sha in train_val.items():
            if hashlib.sha256(output.read(path)).hexdigest() != sha:
                raise ValueError("ZIP member hash mismatch")
    return rows


def finalize(audit, pilot, output):
    queue, pairs = (read_csv(pilot / name) for name in ("queue.csv", "pairs.csv"))
    images = {row["image_id"]: row for row in queue}
    review = load_decisions(pilot / "review.csv", set(images), IMAGE_CHOICES)
    pair_review = load_decisions(pilot / "pair_review.csv", {row["pair_id"] for row in pairs}, PAIR_CHOICES)
    labels = {key: label for key, (label, _) in review.items() if label in LABELS}
    if len(labels) != 213 or len(pair_review) != 36 or any(d == "unresolved" for d, _ in pair_review.values()):
        raise ValueError("Input differs from the reviewed mini pilot")
    candidates = audit_candidates(audit / "original", images, labels)
    deferred = {row[key] for row in candidates if row["action"] == "defer_label_conflict"
                for key in ("left_id", "right_id")}
    edges = [(row["left_id"], row["right_id"]) for row in pairs if pair_review[row["pair_id"]][0] in RELATED]
    by_hash = {}
    for key in sorted(labels):
        sha = images[key]["sha256"]
        edges.append((by_hash.setdefault(sha, key), key))
    confirmed = components(images, edges)
    for group in confirmed:
        if len({labels[key] for key in group if key in labels}) > 1:
            deferred.update(group)
    retained = {key: label for key, label in labels.items() if key not in deferred}
    edges.extend((row["left_id"], row["right_id"]) for row in candidates
                 if row["action"] == "keep_together_precaution")
    groups = [tuple(key for key in group if key in retained) for group in components(images, edges)]
    groups = [group for group in groups if group]
    splits = split_groups(groups, retained)
    group_id = {key: group[0] for group in groups for key in group}
    output.mkdir(exist_ok=False)
    write_csv(output / "duplicate_audit.csv", (
        "left_id", "right_id", "distance", "aligned_similarity", "different_target_labels", "action"), candidates)
    assignments = [{"image_id": key, "split": splits[key]} for key in sorted(splits)]
    write_csv(output / "reviewed_splits.csv", ("image_id", "split"), assignments)
    write_csv(output / "mini_pilot_manifest.csv", ("image_id", "label", "split", "group", "seed", "status"), [
        {"image_id": key, "label": labels[key], "split": splits.get(key, ""), "group": group_id.get(key, ""),
         "seed": SEED, "status": "exported" if key in retained else "deferred_possible_label_conflict"}
        for key in sorted(labels)
    ])
    # Give the approved exporter a derived decision CSV. The human reviews stay intact.
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        for name in ("queue.csv", "pairs.csv", "pair_review.csv"):
            (staging / name).write_bytes((pilot / name).read_bytes())
        write_csv(staging / "review.csv", DECISION_FIELDS, [
            {"id": key, "decision": label, "reason": review[key][1]} for key, label in sorted(retained.items())
        ])
        prepare(audit / "original", staging, output / "reviewed_splits.csv", output / "export")
    archive = output / "mini-pilot-train-val.zip"
    rows = package(output / "export", archive)
    if {row["image_id"] for row in rows} != set(retained) or len(rows) != len(retained):
        raise ValueError("Export differs from accepted subset")
    summary = {
        "seed": SEED, "accepted": len(labels), "exported": len(rows), "deferred": len(deferred),
        "candidate_pairs": len(candidates), "groups_by_size": dict(Counter(map(len, groups))),
        "groups_by_split": dict(Counter(splits[group[0]] for group in groups)),
        "distribution": {split: dict(Counter(retained[key] for key in splits if splits[key] == split))
                         for split in SPLITS},
        "zip_bytes": archive.stat().st_size, "zip_sha256": digest(archive),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "pilot", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    finalize(args.audit, args.pilot, args.output)
