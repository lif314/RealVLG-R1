"""Evaluate every released checkpoint, then segment its saved box predictions.

Run independent sizes on separate GPUs with CUDA_VISIBLE_DEVICES. Completed
splits are reused only after checking their sample identities and run settings.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from evaluation.dataset import GraspNetVLGDataset


SPLITS = ("seen", "similar", "novel")


def identity(row):
    return ("/".join(Path(row["image_path"]).parts[-4:]), row["object_id"], row["description"])


def complete(folder, rows, batch_size, max_new_tokens):
    try:
        for split, samples in rows.items():
            summary = json.loads((folder / f"{split}.json").read_text())
            records = [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()]
            if (
                summary.get("batch_size") != batch_size
                or summary.get("max_new_tokens") != max_new_tokens
                or summary.get("vision_cache") is not True
                or summary.get("limit") is not None
                or summary["count"] != len(samples)
                or [identity(r) for r in records] != [identity(r) for r in samples]
                or any("response" not in r for r in records)
            ):
                return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def segment_saved(model, args, rows):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from evaluation.run import segment

    predictor = SAM2ImagePredictor(
        build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(args.sam_checkpoint), device="cuda")
    )
    folder = args.output / model.name
    dest = folder / "sam" / "kinect"
    dest.mkdir(parents=True, exist_ok=True)
    # Cache the image encoder embedding while evaluating objects in one frame.
    original_set_image = predictor.set_image
    last_image = None

    def cached_set_image(image):
        nonlocal last_image
        if current_image != last_image:
            original_set_image(image)
            last_image = current_image

    predictor.set_image = cached_set_image
    with torch.inference_mode():
        for split, samples in rows.items():
            records = [
                json.loads(line) for line in (folder / "bbox/kinect" / f"{split}.jsonl").read_text().splitlines()
            ]
            if [identity(r) for r in records] != [identity(r) for r in samples]:
                raise ValueError(f"Box predictions do not match dataset: {model.name}/{split}")
            sums = dict(iou=0.0, f1=0.0)
            valid = 0
            with (dest / f"{split}.jsonl").open("w") as stream:
                for row, record in zip(samples, records, strict=True):
                    current_image = row["image_path"]
                    metrics = {}
                    if record["prediction"] is not None:
                        metrics, _ = segment(predictor, row, record["prediction"], None)
                        valid += 1
                        for key, value in metrics.items():
                            sums[key] += value
                    result = {k: record[k] for k in ("image_path", "object_id", "description", "prediction")}
                    result["metrics"] = metrics
                    stream.write(json.dumps(result) + "\n")
            summary = dict(
                model=str(model),
                task="sam",
                camera="kinect",
                split=split,
                count=len(records),
                valid=valid,
                valid_rate=valid / len(records),
                sam_checkpoint=str(args.sam_checkpoint),
                source="saved bbox predictions",
                completed_at=datetime.now(timezone.utc).isoformat(),
                **{k: v / len(records) for k, v in sums.items()},
                valid_only={k: v / valid if valid else None for k, v in sums.items()},
            )
            (dest / f"{split}.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/all_clean"))
    parser.add_argument("--size", choices=("3B", "7B"), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-only", action="store_true")
    args = parser.parse_args()
    rows = {split: GraspNetVLGDataset(args.root, "kinect", split) for split in SPLITS}
    models = sorted(args.weights.glob(f"*RealVLG_GraspNet10P_*_{args.size}"))
    if len(models) != 6:
        raise ValueError(f"Expected six released checkpoints for {args.size}, found {len(models)}")
    for model in models:
        task = model.name.split("_")[-2].lower()
        folder = args.output / model.name / task / "kinect"
        if not args.segmentation_only and not complete(folder, rows, args.batch_size, args.max_new_tokens):
            command = [
                sys.executable,
                "-m",
                "evaluation.run",
                "--root",
                str(args.root),
                "--model",
                str(model),
                "--task",
                task,
                "--batch-size",
                str(args.batch_size),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--output",
                str(args.output),
                "--vision-cache",
            ]
            print("Running:", command, flush=True)
            subprocess.run(command, check=True)
    for model in models:
        if "_Bbox_" in model.name:
            segment_saved(model, args, rows)


if __name__ == "__main__":
    main()
