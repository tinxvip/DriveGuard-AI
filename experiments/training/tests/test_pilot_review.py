import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_pilot_dataset import export_image, validate_assignments
from review_pilot_labels import IMAGE_CHOICES, LABELS, counts, image_action, load_decisions, read_image, resume_index, review, save_decisions
from select_pilot_samples import QUEUE_FIELDS, select, write_csv


class PilotReviewTest(unittest.TestCase):
    def test_sampling_reproducible_and_corrupt_and_exact_excluded(self):
        rows = [
            dict(relative_path=str(i), original_class="safe_driving", sha256=str(i // 2),
                 duplicate_group="", exclusion_reason="corrupt_image" if i < 2 else "")
            for i in range(40)
        ]
        queue = select(rows, 6031)
        self.assertEqual(queue, select(rows[::-1], 6031))
        self.assertNotEqual(queue, select(rows, 6032))
        self.assertEqual(len(queue), 19)
        self.assertTrue(all(row["suggested_class"] == LABELS[0] for row in queue))

    def test_explicit_confirmation_and_skip(self):
        for key, label in zip("1234", IMAGE_CHOICES):
            self.assertEqual(image_action(ord(key), "")[0], label)
        self.assertEqual(image_action(ord(" "), LABELS[1]), (LABELS[1], "confirmed_suggestion"))
        self.assertIsNone(image_action(ord(" "), ""))
        self.assertIsNone(image_action(63235, LABELS[0]))

    def test_save_edit_counts_resume_and_failed_replace(self):
        ids = ["a", "b", "c"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            decisions = {"a": (LABELS[0], "manual_label"), "c": ("exclude", "unclear_or_excluded")}
            save_decisions(path, decisions)
            self.assertEqual(resume_index(ids, load_decisions(path, set(ids), IMAGE_CHOICES)), 1)
            before = path.read_bytes()
            decisions["a"] = (LABELS[2], "manual_label")
            with patch("review_pilot_labels.os.replace", side_effect=OSError):
                with self.assertRaises(OSError):
                    save_decisions(path, decisions)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            save_decisions(path, decisions)
            edited = load_decisions(path, set(ids), IMAGE_CHOICES)
            self.assertEqual(counts(edited), {LABELS[2]: 1, "exclude": 1})
            with path.open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_corrupt_image_reader(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corrupt.jpg").write_bytes(b"invalid bytes")
            self.assertIsNone(read_image(root, "corrupt.jpg"))
            self.assertIsNone(read_image(root, "missing.jpg"))

    def test_review_session_skips_corrupt_and_resumes_without_auto_accept(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = [
                dict(image_id=key, relative_path=key, source_class="safe_driving",
                     suggested_class=LABELS[0], sha256=key, pool="primary")
                for key in ("a", "broken", "c", "d")
            ]
            write_csv(root / "queue.csv", QUEUE_FIELDS, queue)
            image = np.zeros((4, 4, 3), np.uint8)

            def session(keys):
                with (patch("review_pilot_labels.read_image",
                            side_effect=lambda _, path: None if path == "broken" else image),
                      patch("review_pilot_labels.cv2.namedWindow"),
                      patch("review_pilot_labels.cv2.resizeWindow"),
                      patch("review_pilot_labels.cv2.imshow"),
                      patch("review_pilot_labels.cv2.destroyAllWindows"),
                      patch("review_pilot_labels.cv2.waitKeyEx", side_effect=keys)):
                    review(root, root, "images", 150)

            session([ord(" "), 63235, ord("q")])
            path = root / "review.csv"
            ids = {"a", "broken", "c", "d"}
            self.assertEqual(load_decisions(path, ids, IMAGE_CHOICES), {
                "a": (LABELS[0], "confirmed_suggestion"), "broken": ("exclude", "corrupt_image"),
            })
            session([63234, 63234, ord("3"), 63235, ord("2"), ord("q")])
            self.assertEqual(load_decisions(path, ids, IMAGE_CHOICES), {
                "a": (LABELS[2], "manual_label"), "broken": ("exclude", "corrupt_image"),
                "c": (LABELS[1], "manual_label"),
            })

    def test_group_leakage_and_unreviewed_assignment(self):
        ids = [str(i) for i in range(11)]
        queue = [{"image_id": key, "sha256": key} for key in ids]
        decisions = {str(i): (LABELS[i % 3], "manual_label") for i in range(9)}
        decisions["9"] = ("exclude", "unclear")
        assignments = [{"image_id": str(i), "split": ("train", "val", "test")[i // 3]} for i in range(9)]
        pairs = [{"pair_id": "a", "left_id": "0", "right_id": "9"},
                 {"pair_id": "b", "left_id": "9", "right_id": "3"}]
        weak = {"a": ("merely_similar_scene", ""), "b": ("merely_similar_scene", "")}
        self.assertEqual(len(validate_assignments(queue, decisions, pairs, weak, assignments)), 9)
        for key in ("9", "10"):
            with self.assertRaisesRegex(ValueError, "each accepted"):
                validate_assignments(queue, decisions, pairs, weak, assignments + [{"image_id": key, "split": "train"}])
        strong = dict.fromkeys(("a", "b"), ("near_identical_frame", ""))
        with self.assertRaisesRegex(ValueError, "spans splits"):
            validate_assignments(queue, decisions, pairs, strong, assignments)
        pairs[1]["right_id"] = "6"
        with self.assertRaisesRegex(ValueError, "held-out"):
            validate_assignments(queue, decisions, pairs, {}, assignments)
        queue[3]["sha256"] = queue[0]["sha256"]
        with self.assertRaisesRegex(ValueError, "spans splits"):
            validate_assignments(queue, decisions, [], {}, assignments)

    def test_export_applies_orientation_and_removes_metadata(self):
        with TemporaryDirectory() as tmp:
            source, target = [Path(tmp) / name for name in ("original.jpg", "export.jpg")]
            img = Image.new("RGB", (40, 24), (240, 0, 0))
            img.paste((0, 0, 240), (0, 0, 20, 24))
            exif = img.getexif()
            exif[274], exif[315], exif[34853] = 6, "private", {1: "N"}
            img.save(source, exif=exif)
            before = source.read_bytes()
            export_image(source, target)
            with Image.open(target) as exported:
                self.assertEqual(exported.size, (24, 40))
                self.assertFalse(exported.getexif())
                self.assertGreater(exported.getpixel((12, 5))[2], 180)
            self.assertEqual(source.read_bytes(), before)
