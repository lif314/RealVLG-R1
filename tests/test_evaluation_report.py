import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from evaluation.compare_labels import rescore
from evaluation.qwen_infer import ImageFeatureCache
from evaluation.report import audit
from evaluation.run import grasp_metrics
from evaluation.suite import complete


class TestEvaluationAudit(unittest.TestCase):
    def test_rescore_older_metrics(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = dict(
                image_path="scenes/scene_0100/kinect/rgb/0000.png",
                object_id="1",
                description="box",
                grasps=[[30, 30, 70, 30, 70, 70, 30, 70]],
            )
            pred = [50, 50, 0, 40]
            metrics = grasp_metrics("grasp", pred, row)
            metrics.pop("gacc_best_iou_legacy")
            (folder / "seen.json").write_text(json.dumps(dict(task="grasp", camera="kinect", count=1, valid=1)))
            (folder / "seen.jsonl").write_text(json.dumps(dict(row, prediction=pred, metrics=metrics)) + "\n")
            with ZipFile(folder / "original.zip", "w") as archive:
                archive.writestr("metadata/kinect/scene_0100/0000.json", json.dumps([row]))
            with ZipFile(folder / "original.zip") as archive:
                result = rescore(archive, folder, "seen")
            self.assertEqual(result["original"], metrics)
            self.assertEqual(result["clean"], metrics)

    def test_image_cache_order_and_invalidation(self):
        import torch

        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            a.write_bytes(b"a")
            b.write_bytes(b"b")
            calls = []

            def encode(pixels, grid):
                calls.append(grid.tolist())
                return (pixels * 10,)

            cache = ImageFeatureCache(encode)
            cache.paths = [a, a, b]
            pixels = torch.tensor([[1.0], [2.0], [1.0], [2.0], [3.0], [4.0]])
            grid = torch.tensor([[1, 1, 2]] * 3)
            actual = torch.cat(cache(pixels, grid))
            self.assertTrue(torch.equal(actual, pixels * 10))
            self.assertEqual(len(calls), 2)
            cache(pixels, grid)
            self.assertEqual(len(calls), 2)
            a.write_bytes(b"changed")
            cache(pixels, grid)
            self.assertEqual(len(calls), 3)
            cache.paths = []
            with self.assertRaises(ValueError):
                cache(pixels, grid)

    def test_legacy_matching_is_separate(self):
        import numpy as np

        corners = np.array([[30, 30], [70, 30], [70, 70], [30, 70]], dtype=float)
        rotation = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        angled = (corners - 50) @ rotation.T + 50
        shifted = corners + [10, 0]
        scores = grasp_metrics("grasp", [50, 50, 0, 40], {"grasps": [angled.ravel(), shifted.ravel()]})
        self.assertEqual(scores["gacc"], 1)
        self.assertEqual(scores["gacc_best_iou_legacy"], 0)

    def test_invalid_denominators_and_tampering(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = [
                dict(
                    image_path="scenes/scene_0100/kinect/rgb/0000.png",
                    object_id=str(index),
                    description="object " + str(index),
                    bbox=[1, 2, 3, 4],
                )
                for index in range(2)
            ]
            metrics = dict(iou=1.0, giou=1.0, ciou_legacy=1.0)
            records = [
                dict(rows[0], prediction=[1, 2, 3, 4], metrics=metrics, response="<answer>(1,2),(3,4)</answer>"),
                dict(rows[1], prediction=None, metrics={}, response="unparseable"),
            ]
            summary = dict(
                task="bbox",
                camera="kinect",
                count=2,
                valid=1,
                valid_rate=0.5,
                batch_size=6,
                max_new_tokens=512,
                vision_cache=True,
                limit=None,
                iou=0.5,
                giou=0.5,
                ciou_legacy=0.5,
                valid_only=metrics,
            )

            def save():
                (folder / "seen.json").write_text(json.dumps(summary))
                (folder / "seen.jsonl").write_text("\n".join(map(json.dumps, records)) + "\n")

            save()
            audit(folder, "bbox", "seen", rows)
            self.assertTrue(complete(folder, {"seen": rows}, 6, 512))
            self.assertFalse(complete(folder, {"seen": rows}, 4, 512))
            with ZipFile(folder / "original.zip", "w") as archive:
                archive.writestr("metadata/kinect/scene_0100/0000.json", json.dumps(rows))
            with ZipFile(folder / "original.zip") as archive:
                result = rescore(archive, folder, "seen")
            self.assertEqual(result["original"]["giou"], 0.5)
            self.assertEqual(result["valid"], 1)
            summary["giou"] = 1.0  # Accidentally reporting valid-only as all-row score.
            save()
            with self.assertRaises(ValueError):
                audit(folder, "bbox", "seen", rows)
            summary["giou"] = 0.5
            records[0]["response"] = "<answer>(1,2),(4,5)</answer>"
            save()
            with self.assertRaises(ValueError):
                audit(folder, "bbox", "seen", rows)
            records.reverse()
            save()
            self.assertFalse(complete(folder, {"seen": rows}, 6, 512))
            with self.assertRaises(ValueError):
                audit(folder, "bbox", "seen", rows)
