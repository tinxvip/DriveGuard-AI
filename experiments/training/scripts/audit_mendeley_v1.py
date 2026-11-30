"""Validate and inventory the approved Mendeley v1 ZIP without remapping labels."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import stat
import unicodedata
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

SOURCE = "Multi-Class Driver Behavior Image Dataset"
VERSION = "10.17632/mzb4b6dff3.1"
ARCHIVE_SHA256 = "427fec9d689a22856c51c7773adc6024158d5b228e36b2c9b58a13ce9af41c8c"
CLASSES = {"safe_driving", "turning", "other_activities", "texting_phone", "talking_phone"}
MIN_FREE = 20 * 2**30
FIELDS = (
    "relative_path", "source_dataset", "source_version", "original_class", "mapped_class",
    "driver_id", "session_id", "duplicate_group", "split", "sha256", "exclusion_reason",
)


def verified_entries(archive: ZipFile) -> list[ZipInfo]:
    names = set()
    files = []
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        key = unicodedata.normalize("NFC", entry.filename.rstrip("/")).casefold()
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                or ":" in entry.filename or entry.flag_bits & 1 or key in names
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise ValueError("Unsafe or colliding ZIP entry")
        names.add(key)
        if entry.is_dir():
            continue
        if (len(path.parts) != 3 or path.parts[0] != SOURCE or path.parts[1] not in CLASSES
                or path.suffix.lower() not in (".jpg", ".png")):
            raise ValueError("Unexpected ZIP structure")
        files.append(entry)
    if not files:
        raise ValueError("Empty ZIP")
    return files


def phash(image: np.ndarray) -> int:
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    values = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(values > np.median(values)).tobytes(), "big")


def variants(gray: np.ndarray) -> set[int]:
    base = [np.rot90(gray, turns) for turns in range(4)]
    height, width = gray.shape
    inset_y, inset_x = height // 10, width // 10
    crop = gray[inset_y:height - inset_y, inset_x:width - inset_x]
    return {phash(image) for part in [*base, crop] for image in (part, np.fliplr(part))}


def audit(archive_path: Path, output: Path, download_date: str) -> None:
    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Archive SHA-256 differs from Mendeley v1")
    cv2.setNumThreads(1)
    rows = []
    dimensions: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    signatures: Counter[str] = Counter()
    exact: dict[str, list[int]] = defaultdict(list)
    near_pairs: set[tuple[int, int]] = set()
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    with ZipFile(archive_path) as archive:
        entries = verified_entries(archive)
        extracted_bytes = sum(entry.file_size for entry in entries)
        disk = subprocess.check_output(["df", "-Pk", str(output.parent)], text=True)
        free = int(disk.splitlines()[-1].split()[3]) * 1024
        if free - extracted_bytes - len(entries) * 8192 - 64 * 2**20 < MIN_FREE:
            raise ValueError("Extraction budget would breach 20 GiB free")
        output.mkdir(exist_ok=False)
        raw = output / "original"
        for entry in entries:
            path = PurePosixPath(entry.filename)
            data = archive.read(entry)
            digest = hashlib.sha256(data).hexdigest()
            gray = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            index = len(rows)
            parent.append(index)
            exact[digest].append(index)
            if len(exact[digest]) > 1:
                parent[index] = find(exact[digest][0])
            row = dict.fromkeys(FIELDS, "")
            row.update(relative_path=path.as_posix(), source_dataset=SOURCE, source_version=VERSION,
                       original_class=path.parts[1], sha256=digest,
                       exclusion_reason="corrupt_image" if gray is None else "pending_semantic_review")
            rows.append(row)
            target = raw.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as destination:
                destination.write(data)
            formats[path.suffix.lower()] += 1
            if data.startswith(b"\xff\xd8\xff"):
                signatures["jpeg"] += 1
            elif data.startswith(b"\x89PNG\r\n\x1a\n"):
                signatures["png"] += 1
            else:
                signatures["other"] += 1
            if gray is None:
                continue
            dimensions[f"{gray.shape[1]}x{gray.shape[0]}"] += 1
            original = phash(gray)
            # Seven chunks guarantee a common chunk for hashes within six bit flips.
            matches = set()
            for value in variants(gray):
                for chunk in range(7):
                    for other, prior in buckets[chunk, (value >> (9 * chunk)) & 511]:
                        if (value ^ prior).bit_count() <= 6:
                            matches.add(other)
            for other in matches:
                if rows[other]["sha256"] != digest:
                    near_pairs.add((other, index))
                parent[find(index)] = find(other)
            # Store the original hash for queries from later images.
            for chunk in range(7):
                buckets[chunk, (original >> (9 * chunk)) & 511].append((index, original))

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    conflicts = 0
    for members in groups.values():
        if len(members) == 1:
            continue
        conflict = len({rows[i]["original_class"] for i in members}) > 1
        conflicts += conflict
        for i in members:
            rows[i]["duplicate_group"] = f"group-{members[0] + 1:05d}"
            if conflict and rows[i]["exclusion_reason"] == "pending_semantic_review":
                rows[i]["exclusion_reason"] = "pending_cross_class_group_review"
    with (output / "manifest.csv").open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "source": SOURCE, "version": VERSION, "license": "CC BY 4.0",
        "source_url": "https://data.mendeley.com/datasets/mzb4b6dff3/1",
        "authors": ["Arafat Sahin Afridi", "Arafath Kafy", "Ms. Nazmun Nessa Moon", "Md. Shahriar Shakil"],
        "download_date": download_date, "archive_sha256": ARCHIVE_SHA256,
        "archive_bytes": archive_path.stat().st_size, "extracted_bytes": extracted_bytes,
        "source_classes": Counter(row["original_class"] for row in rows),
        "suffix_counts": formats, "file_signatures": signatures, "decoded_dimensions": dimensions,
        "corrupt": sum(row["exclusion_reason"] == "corrupt_image" for row in rows),
        "exact_duplicate_groups": sum(len(items) > 1 for items in exact.values()),
        "exact_cross_class_groups": sum(
            len({rows[i]["original_class"] for i in items}) > 1 for items in exact.values()),
        "near_duplicate_candidate_pairs": len(near_pairs),
        "group_candidates": sum(len(items) > 1 for items in groups.values()),
        "images_in_group_candidates": sum(len(items) for items in groups.values() if len(items) > 1),
        "largest_group_candidate": max(map(len, groups.values())),
        "cross_class_group_candidates": conflicts,
        "pending_or_excluded": Counter(row["exclusion_reason"] for row in rows),
        "perceptual_method": "63-bit DCT pHash, distance <= 6, right rotations, flips and center crop",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download-date", required=True)
    args = parser.parse_args()
    audit(args.archive, args.output, args.download_date)
