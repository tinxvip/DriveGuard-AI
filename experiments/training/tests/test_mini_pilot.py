import ast
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image, UnidentifiedImageError

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING / "scripts"))
from finalize_mini_pilot import components, package, split_groups
from prepare_pilot_dataset import digest
from review_pilot_labels import LABELS
from select_pilot_samples import write_csv


class MiniPilotTest(unittest.TestCase):
    def test_reproducible_intact_groups_and_classes(self):
        labels = {f"{i:03}": LABELS[i % 3] for i in range(213)}
        edges = [("000", "001"), ("001", "002"), ("009", "012")]
        groups = components(labels, edges)
        splits = split_groups(groups, labels)
        self.assertEqual(splits, split_groups(groups[::-1], dict(reversed(list(labels.items())))))
        self.assertEqual(set(splits), set(labels))
        self.assertEqual(len({splits[key] for key in ("000", "001", "002")}), 1)
        for split in ("train", "val", "test"):
            self.assertEqual({labels[key] for key in labels if splits[key] == split}, set(LABELS))
        self.assertEqual(sum(Counter(splits.values()).values()), 213)

    def test_zip_integrity_and_held_out_isolation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for split in ("train", "val", "test"):
                relative = f"{split}/{LABELS[0]}/test-image.jpg"
                path = root / relative
                path.parent.mkdir(parents=True)
                Image.new("RGB", (4, 3)).save(path)
                rows.append(dict(split=split, mapped_class=LABELS[0], relative_path=relative, sha256=digest(path)))
            fields = ("split", "mapped_class", "relative_path", "sha256")
            manifest = root / "export_manifest.csv"
            write_csv(manifest, fields, rows)
            package(root, root / "pilot.zip")
            with ZipFile(root / "pilot.zip") as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()), {
                    rows[0]["relative_path"], rows[1]["relative_path"], "SHA256SUMS", "ATTRIBUTION.txt"
                })
                self.assertIn(rows[0]["sha256"], archive.read("SHA256SUMS").decode())
            held_out = root / rows[-1]["relative_path"]
            held_out.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                package(root, root / "bad-hash.zip")
            rows[-1]["sha256"] = digest(held_out)
            manifest.unlink()
            write_csv(manifest, fields, rows)
            with self.assertRaises(UnidentifiedImageError):
                package(root, root / "bad-image.zip")

    def test_notebook_syntax_and_config(self):
        notebook = json.loads((TRAINING / "notebooks/mini_pilot_training.ipynb").read_text())
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(code), 15)
        trees = [ast.parse(source) for source in code]
        config = next(node.value for node in trees[1].body if isinstance(node, ast.Assign)
                      and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "CONFIG")
        self.assertEqual({arg.arg: ast.literal_eval(arg.value) for arg in config.keywords},
                         dict(model="yolo11n-cls.pt", imgsz=224, epochs=5, seed=6031, batch=16,
                              pretrained=True, optimizer="auto", device=0))
        self.assertIn("APPROVE_TRAINING = False", code[9])
        self.assertIn("Compose([ToTensor()])", code[8])
        self.assertIn("dynamic=False, half=False", code[13])
        self.assertTrue(all(cell["outputs"] == [] and cell["execution_count"] is None
                            for cell in notebook["cells"] if cell["cell_type"] == "code"))
