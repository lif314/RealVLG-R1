"""Rescore identical clean-split predictions against their original annotations."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from evaluation.run import box_metrics, grasp_metrics


def rescore(archive, folder, split):
    summary = json.loads((folder / f"{split}.json").read_bytes())
    task = summary["task"]
    if task not in ("bbox", "grasp", "contact"):
        raise ValueError(task)

    @lru_cache(maxsize=4)
    def original(scene, camera, frame):
        return json.loads(archive.read(f"metadata/{camera}/{scene}/{frame}.json"))

    clean, raw = Counter(), Counter()
    count = valid = 0
    with (folder / f"{split}.jsonl").open() as stream:
        for line in stream:
            result = json.loads(line)
            scene, camera, kind, image = Path(result["image_path"]).parts[-4:]
            if kind != "rgb" or camera != summary["camera"]:
                raise ValueError(result["image_path"])
            matches = [
                row
                for row in original(scene, camera, Path(image).stem)
                if row["object_id"] == result["object_id"] and row["description"].strip() == result["description"]
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected a unique match for {scene}, object {result['object_id']}")
            count += 1
            pred = result["prediction"]
            if pred is None:
                continue
            valid += 1
            row = matches[0]
            metrics = box_metrics(pred, row["bbox"]) if task == "bbox" else grasp_metrics(task, pred, row)
            # Older prediction files do not have the separate legacy gAcc.
            # Rescore exactly the metrics present in the saved clean results.
            raw.update({key: metrics[key] for key in result["metrics"]})
            clean.update(result["metrics"])
    if count != summary["count"] or valid != summary["valid"]:
        raise ValueError("Incomplete or inconsistent prediction file")
    return dict(
        task=task,
        split=split,
        count=count,
        valid=valid,
        original={k: v / count for k, v in raw.items()},
        clean={k: v / count for k, v in clean.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original GraspNet_VLG.zip")
    parser.add_argument("folders", nargs="+", type=Path, help="Directories containing split JSON and JSONL")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        results = [
            rescore(archive, folder, split) for folder in args.folders for split in ("seen", "similar", "novel")
        ]
    print(json.dumps(results, indent=2))
