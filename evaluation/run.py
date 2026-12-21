"""Single-image inference and split evaluation for RealVLG-R1."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


FORMATS = {"bbox": "(x_min,y_min),(x_max,y_max)", "contact": "(x1,y1),(x2,y2)", "grasp": "(x, y, theta, width)"}
TASKS = {
    "bbox": "the bounding box of the referred object in the image",
    "grasp": "a stable 2D rectangular grasp pose for the target object",
    "contact": "one stable two-finger grasp contact pair (two 2D coordinates) for the target object",
}


def prompt(task, description):
    task = "bbox" if task == "sam" else task
    return (
        f'Predict {TASKS[task]} based on the instruction: "{description.strip()}". '
        "First output the thinking process in <think></think> tags and then "
        "output the final answer in <answer></answer> tags. "
        f"Follow the format: <think>thinking</think>\n<answer>{FORMATS[task]}</answer>"
    )


def parse(task, text):
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if len(matches) != 1:
        return None
    content = matches[0].strip().translate(str.maketrans("，[]", ",()"))
    pattern = r"\(([^()]+)\)" if task == "grasp" else r"\(([^()]+)\)\s*,\s*\(([^()]+)\)"
    match = re.fullmatch(pattern, content)
    if not match:
        return None
    try:
        groups = [[float(x) for x in group.split(",")] for group in match.groups()]
    except ValueError:
        return None
    if any(len(g) != 4 // len(groups) for g in groups):
        return None
    values = sum(groups, [])
    if not np.isfinite(values).all() or max(map(abs, values)) > 1e6:
        return None
    x, y, z, w = values
    if task in ("bbox", "sam") and (z <= x or w <= y):
        return None
    if task == "contact" and (x, y) == (z, w):
        return None
    if task == "grasp" and w <= 0:
        return None
    return values


def box_metrics(pred, gt):
    a, b = np.array(pred), np.array(gt)

    def sizes(x, y):
        return np.prod(np.maximum(y - x, 0))

    inter = sizes(np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:]))
    union = sizes(a[:2], a[2:]) + sizes(b[:2], b[2:]) - inter
    extent = np.maximum(a[2:], b[2:]) - np.minimum(a[:2], b[:2])
    delta = (a[:2] + a[2:] - b[:2] - b[2:]) / 2
    iou = inter / union
    return {
        "iou": float(iou),
        "giou": float(iou - 1 + union / extent.prod()),
        "ciou_legacy": float(iou - delta @ delta / (extent @ extent)),
    }


def geometry(values):
    if len(values) == 8:
        corners = np.array(values, np.float32).reshape(4, 2)
        dx, dy = corners[1] - corners[0]
        return corners, float(np.degrees(np.arctan2(dy, dx)))
    x1, y1, x2, y2 = values
    theta = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
    return cv2.boxPoints((((x1 + x2) / 2, (y1 + y2) / 2), (float(np.hypot(x2 - x1, y2 - y1)), 80), theta)), theta


def grasp_metrics(task, pred, row):
    if task == "grasp":
        x, y, angle, width = pred
        poly = cv2.boxPoints(((x, y), (width, 40), angle))
        targets = row["grasps"]
    else:
        poly, angle = geometry(pred)
        targets = row["contact_points"]
    best, success, legacy_angle = 0.0, False, 999.0
    for target in targets:
        other, theta = geometry(target)
        inter, _ = cv2.intersectConvexConvex(poly, other)
        union = cv2.contourArea(poly) + cv2.contourArea(other) - inter
        iou = max(0.0, min(1.0, inter / union)) if union > 0 else 0.0
        if iou > best:
            best = iou
            # Preserve the original scripts' best-IoU matching and automatic
            # radians heuristic as a separate, explicitly named legacy metric.
            legacy_pred, legacy_gt = angle, theta
            if abs(angle) <= np.pi and abs(theta) <= np.pi:
                legacy_pred, legacy_gt = np.degrees(angle), np.degrees(theta)
            legacy_angle = abs((legacy_pred - legacy_gt + 90) % 180 - 90)
        success |= iou > 0.25 and abs((angle - theta + 90) % 180 - 90) < 30
    return {"iou": best, "gacc": int(success), "gacc_best_iou_legacy": int(best > 0.25 and legacy_angle < 30)}


def samples(args):
    if args.image:
        yield "single", [dict(image_path=args.image, description=args.instruction)]
        return
    if args.split == "all-frames":

        def records():
            for file in sorted((args.root / "metadata").rglob("*.json")):
                for obj in json.loads(file.read_bytes()):
                    if obj.get("grasps"):
                        yield dict(
                            obj,
                            image_path=str(args.root / obj["image_path"]),
                            mask_path=str(args.root / obj["mask_path"]),
                        )

        yield args.split, records()
        return
    from evaluation.dataset import GraspNetVLGDataset

    for split in ["seen", "similar", "novel"] if args.split == "all" else [args.split]:
        yield split, GraspNetVLGDataset(args.root, args.camera, split)


def segment(sam, row, pred, path):
    from PIL import Image

    with Image.open(row["image_path"]) as image:
        sam.set_image(image.convert("RGB"))
    masks, _, _ = sam.predict(box=np.asarray(pred, dtype=np.float32), multimask_output=False)
    mask = masks[0]
    mask = mask.astype(bool)
    if path:
        if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
            raise OSError(path)
        return {}, mask
    raw = cv2.imread(row["mask_path"], cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != mask.shape:
        raise ValueError(row["mask_path"])
    gt = raw == int(row["object_id"]) if "seg_mask_instances_combi" in row["mask_path"] else raw > 0
    inter = int((mask & gt).sum())
    return {
        "iou": float(inter / max(1, (gt | mask).sum())),
        "f1": float(2 * inter / max(1, gt.sum() + mask.sum())),
    }, mask


def main():
    from itertools import islice

    from evaluation.qwen_infer import Qwen2_5VL_Infer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True, choices=[*TASKS, "sam"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--root", type=Path)
    parser.add_argument("--instruction")
    parser.add_argument(
        "--visualize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Save prediction overlays (default on for single images)",
    )
    parser.add_argument("--show", action="store_true", help="Open the single-image preview in the local viewer")
    parser.add_argument("--sam-checkpoint")
    parser.add_argument("--device")
    parser.add_argument("--camera", choices=["kinect", "realsense"], default="kinect")
    parser.add_argument("--split", choices=["all", "seen", "similar", "novel", "all-frames"], default="all")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--vision-cache", action="store_true", help="Reuse independent image features across instructions"
    )
    args = parser.parse_args()
    if args.show and (not args.image or args.visualize is False):
        parser.error("--show requires --image and visualization enabled")
    visualize = bool(args.image) if args.visualize is None else args.visualize
    if args.image and not args.instruction:
        parser.error("--image requires --instruction")
    if args.task == "sam" and not args.sam_checkpoint:
        parser.error("--sam-checkpoint required")
    if min(args.batch_size, args.max_new_tokens, 1 if args.limit is None else args.limit) < 1:
        parser.error("batch size, limit and token count must be positive")
    dest = args.output / Path(args.model).name / args.task / args.camera
    dest.mkdir(parents=True, exist_ok=True)
    model = Qwen2_5VL_Infer(args.model, args.device, args.max_new_tokens, args.vision_cache)
    if args.task == "sam":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam = SAM2ImagePredictor(
            build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", args.sam_checkpoint, device=model.device)
        )
    for split, rows in samples(args):
        rows = islice(rows, args.limit)
        count = valid = 0
        sums = dict.fromkeys(
            {"bbox": ["iou", "giou", "ciou_legacy"], "sam": ["iou", "f1"]}.get(
                args.task, ["iou", "gacc", "gacc_best_iou_legacy"]
            ),
            0.0,
        )
        with (dest / f"{split}.jsonl").open("w") as out:
            while batch := list(islice(rows, args.batch_size)):
                outputs = model.batch([(r["image_path"], prompt(args.task, r["description"])) for r in batch])
                for row, text in zip(batch, outputs, strict=True):
                    count += 1
                    pred = parse(args.task, text)
                    metrics = {}
                    mask = None
                    if pred:
                        valid += 1
                        if args.task == "sam":
                            metrics, mask = segment(sam, row, pred, dest / "mask.png" if args.image else None)
                        elif not args.image:
                            metrics = (
                                box_metrics(pred, row["bbox"])
                                if args.task == "bbox"
                                else grasp_metrics(args.task, pred, row)
                            )
                    for key, val in metrics.items():
                        sums[key] += val
                    result = {k: row.get(k) for k in ("image_path", "description", "object_id")}
                    result.update(prediction=pred, metrics=metrics, response=text)
                    if pred and visualize:
                        from evaluation.visualize import save_preview

                        path = (
                            dest / f"{Path(args.image).stem}_prediction.png"
                            if args.image
                            else dest / "previews" / split / f"{count:06}.png"
                        )
                        result["preview"] = save_preview(row, args.task, pred, mask, path, args.show)
                    print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
                    if args.image:
                        print(result)
        if not count:
            raise ValueError(f"No samples in {split}")
        if args.image and not valid:
            raise ValueError("No valid prediction")
        summary = dict(
            split=split,
            count=count,
            valid=valid,
            valid_rate=valid / count,
            model=args.model,
            task=args.task,
            camera=args.camera,
            limit=args.limit,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            decoding="greedy",
            vision_cache=args.vision_cache,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        if not args.image:
            summary.update({k: v / count for k, v in sums.items()})
            summary["valid_only"] = {k: v / valid if valid else None for k, v in sums.items()}
        (dest / f"{split}.json").write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)


if __name__ == "__main__":
    main()
