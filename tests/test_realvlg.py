import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from evaluation.run import box_metrics, grasp_metrics, parse
from evaluation.visualize import render, save_preview
from scripts.annotation_patch import create_patch, restore
from scripts.clean_realvlg import build, check, pairs
from scripts.verify_realvlg import verify


G = [10, 10, 30, 10, 30, 50, 10, 50]
C = [30, 30, 10, 30]


def png(array):
    return cv2.imencode(".png", array)[1].tobytes()


class TestClean(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((64, 64), np.uint8)
        self.mask[10:50, 10:30] = 2
        self.row = dict(
            description="red box",
            object_id="2",
            image_size_hw=[64, 64],
            bbox=[9, 11, 30, 50],
            grasps=[G, G],
            contact_points=[C, [11, 12, 11, 13]],
            image_path="a.png",
            mask_path="m.png",
        )

    def test_instance(self):
        self.mask[:, 40:] = 3
        self.assertEqual(check(self.row, self.mask.shape, png(self.mask), True, Counter()), "kept")
        self.assertEqual(self.row["bbox"], [10, 10, 30, 50])
        self.assertEqual(self.row["contact_points"], [C])
        self.assertEqual(self.row["grasps"], [G])
        self.row["object_id"] = "3"
        self.assertEqual(check(self.row, self.mask.shape, png(self.mask), True, Counter()), "bbox_mask_iou")

    def test_failures(self):
        for changes, reason in [
            ({"description": "  "}, "instruction"),
            ({"bbox": [-1, 0, 30, 50]}, "bbox_bounds"),
            ({"contact_points": []}, "unaligned"),
            ({"object_id": "1"}, "empty_mask"),
        ]:
            self.assertEqual(
                check(dict(self.row, **changes), self.mask.shape, png(self.mask), True, Counter()), reason
            )
        self.assertFalse(pairs([[1] * 8, G], [C, [float("nan")] * 4], self.mask))
        self.assertEqual(pairs([G], [C[2:] + C[:2]], self.mask), [0])
        self.mask[30, 20] = 0
        self.assertFalse(pairs([G], [C], self.mask))

    def test_archive(self):
        from multiprocessing.pool import ThreadPool

        with TemporaryDirectory() as tmp, ThreadPool(1) as pool:
            root = Path(tmp)
            with ZipFile(root / "OCID_VLG.zip", "w") as z:
                z.writestr("metadata/01.json", json.dumps([self.row]))
                z.writestr("metadata/02.json", "[]")
                z.writestr("metadata_filter/01.json", "[]")
                z.writestr("a.png", png(np.zeros((64, 64, 3), np.uint8)))
                z.writestr("m.png", png(self.mask))
            build(root, root, "OCID", pool)
            path = root / "OCID_VLG/OCID.zip"
            with ZipFile(root / "OCID_VLG.zip") as source, ZipFile(path) as cleaned:
                counts = verify(path, source=source)["counts"]
                with ZipFile(root / "annotations.patch", "w") as patch:
                    create_patch(source, cleaned, patch)
                with ZipFile(root / "annotations.patch") as patch:
                    restore(source, patch, root / "new", "OCID_VLG")
                for frame in ("01", "02"):
                    key = f"OCID_VLG/metadata/{frame}.json"
                    self.assertEqual((root / "new" / key).read_bytes(), cleaned.read(key))
            self.assertEqual((counts["kept"], counts["frames"], counts["pairs_kept"]), (1, 2, 1))


class TestMetrics(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("bbox", "<answer>(1,2),(3,4)</answer>"), [1, 2, 3, 4])
        self.assertEqual(parse("grasp", "<answer>(1,2,-30,4)</answer>"), [1, 2, -30, 4])
        for text in ("(1,2),(3,4)", "<answer>(1,2),(nan,4)</answer>", "<answer>(3,4),(1,2)</answer>"):
            self.assertIsNone(parse("bbox", text))

    def test_geometry(self):
        self.assertEqual(box_metrics([1, 2, 3, 4], [1, 2, 3, 4])["giou"], 1)
        self.assertEqual(grasp_metrics("contact", C, dict(contact_points=[C[2:] + C[:2]]))["gacc"], 1)
        self.assertEqual(grasp_metrics("grasp", [20.0, 30.0, 180.0, 20.0], dict(grasps=[G]))["gacc"], 1)


class TestVisualization(unittest.TestCase):
    def test_overlays(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "input.png"
            src.write_bytes(png(np.zeros((90, 120, 3), np.uint8)))
            mask = np.zeros((90, 120), bool)
            mask[10:60, 20:90] = True
            for task, pred in [
                ("bbox", [20, 10, 90, 60]),
                ("sam", [20, 10, 90, 60]),
                ("grasp", [60, 45, 30, 50]),
                ("contact", [30, 45, 85, 42]),
            ]:
                path = Path(tmp) / "out" / (task + ".png")
                save_preview(dict(image_path=src), task, pred, mask if task == "sam" else None, path)
                image = cv2.imread(str(path))
                self.assertEqual(image.shape, (90, 120, 3))
                self.assertGreater(image.max(), 0)
                if task == "sam":
                    self.assertTrue(image[35, 55].any())
            self.assertFalse(cv2.imread(str(src)).any())
            with self.assertRaises(ValueError):
                render(src, "sam", [1, 2, 3, 4], mask.T)
