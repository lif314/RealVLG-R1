"""Audit the complete Kinect suite and export publication tables and predictions."""

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from evaluation.compare_labels import rescore
from evaluation.dataset import GraspNetVLGDataset
from evaluation.run import box_metrics, grasp_metrics, parse
from evaluation.suite import SPLITS, identity


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def close(actual, expected):
    if actual.keys() != expected.keys() or any(not math.isclose(actual[k], expected[k], abs_tol=1e-9) for k in actual):
        raise ValueError(f"Metric mismatch: {actual} != {expected}")


def audit(folder, task, split, rows):
    records = [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()]
    summary = json.loads((folder / f"{split}.json").read_text())
    if [identity(r) for r in records] != [identity(r) for r in rows]:
        raise ValueError(f"Missing, reordered or duplicate samples: {folder}/{split}")
    keys = {"bbox": ("iou", "giou", "ciou_legacy"), "sam": ("iou", "f1")}.get(
        task, ("iou", "gacc", "gacc_best_iou_legacy")
    )
    sums = dict.fromkeys(keys, 0.0)
    valid = 0
    for record, row in zip(records, rows, strict=True):
        prediction = record["prediction"]
        if task != "sam" and parse(task, record["response"]) != prediction:
            raise ValueError("Saved prediction differs from parsed response")
        if prediction is None:
            if record["metrics"]:
                raise ValueError("Invalid prediction has nonempty metrics")
            continue
        valid += 1
        if task != "sam":
            expected = box_metrics(prediction, row["bbox"]) if task == "bbox" else grasp_metrics(task, prediction, row)
            close(record["metrics"], expected)
        for key in keys:
            value = record["metrics"][key]
            if not math.isfinite(value):
                raise ValueError("Nonfinite metric")
            sums[key] += value
    if summary["count"] != len(rows) or summary["valid"] != valid:
        raise ValueError("Summary count mismatch")
    close({k: summary[k] for k in keys}, {k: v / len(rows) for k, v in sums.items()})
    close(summary["valid_only"], {k: v / valid for k, v in sums.items()})
    if not math.isclose(summary["valid_rate"], valid / len(rows), abs_tol=1e-12):
        raise ValueError("Validity rate mismatch")
    return records, summary


def export_tables(results, paper, dest):
    columns = [
        "checkpoint",
        "task",
        "split",
        "count",
        "valid",
        "metric",
        "clean_all_pct",
        "clean_valid_pct",
        "original_retained_all_pct",
        "original_retained_valid_pct",
        "paper_pct",
        "clean_valid_minus_paper_pp",
        "clean_all_minus_original_all_pp",
        "clean_valid_minus_original_valid_pp",
    ]
    with (dest / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for result in results:
            for key, value in result["clean_all"].items():
                original = result.get("original_retained_all", {}).get(key)
                reference = result["paper"].get("gacc" if key == "gacc_best_iou_legacy" else key)
                if key == "gacc":
                    reference = None  # Current any-reference success differs from the historical scorer.
                conditional = result["clean_valid"][key]
                writer.writerow(
                    dict(
                        checkpoint=result["checkpoint"],
                        task=result["task"],
                        split=result["split"],
                        count=result["count"],
                        valid=result["valid"],
                        metric=key,
                        clean_all_pct=100 * value,
                        clean_valid_pct=100 * conditional,
                        original_retained_all_pct="" if original is None else 100 * original,
                        original_retained_valid_pct=""
                        if original is None
                        else 100 * original * result["count"] / result["valid"],
                        paper_pct="" if reference is None else reference,
                        clean_valid_minus_paper_pp="" if reference is None else 100 * conditional - reference,
                        clean_all_minus_original_all_pp="" if original is None else 100 * (value - original),
                        clean_valid_minus_original_valid_pp=""
                        if original is None
                        else 100 * (conditional - result["original_retained_valid"][key]),
                    )
                )
    md = [
        "# All released checkpoints on RealVLG-11B-Clean",
        "",
        "Kinect, frame 0000 in scenes 0100–0189; Seen / Similar / Novel have 230 / 208 / 89 instructions.",
        "",
        "Scores are percentages. Accuracy columns below use valid predictions, matching the paper's denominator. "
        "`comparison.csv` and `results.json` also contain scores over all instructions (invalid outputs contribute zero). "
        "No retraining or checkpoint selection on this test set was performed.",
        "",
        "The original labels on retained rows rescore exactly the same predictions, isolating label changes. "
        "Clean versus paper differences additionally reflect filtering, prompts, vision encoding, decoding and parser differences; "
        "they do not measure a change in model capability.",
        "",
        "The suite uses independent image encoding with a two-frame feature cache, avoiding Qwen's dense "
        "cross-image SDPA mask. Prompts, image resolution, model weights and greedy decoding are unchanged. "
        "Independent and joint batch encoding can produce different features and generated answers. "
        "The six-request validation artifact records this difference, as well as bitwise equality between "
        "cached and direct single-image features. Run settings and the cache implementation are included in the manifest.",
        "",
        "The published archive has 12 Bbox/Grasp/Contact checkpoints. Segmentation below uses each of the four "
        "Bbox checkpoints with frozen SAM2.1 Hiera Large; no separately trained segmentation checkpoint is present. "
        "Masks are evaluated against GraspNet SAM2 pseudo-labels. Mask mIoU/F1 are separate from the paper's "
        "F-beta/S-alpha and no direct delta is computed. `ciou_legacy` is the repository's center-distance "
        "approximation, not canonical Complete IoU; it is not subtracted from paper cIoU.",
        "",
        "`gacc` accepts any reference satisfying both thresholds, with angles in degrees modulo 180. "
        "`gacc_best_iou_legacy` instead checks the angle of the maximum-IoU reference and retains the original "
        "scripts' automatic radians heuristic. Main clean tables use `gacc`; paper comparisons use the explicitly "
        "named legacy score. Both are available for the clean and paired original labels.",
        "",
    ]
    tex = [
        "% Generated by python -m evaluation.report. Requires booktabs.",
        "% Clean Kinect evaluation; accuracy on valid outputs, VR over all instructions.",
        "% Bbox: GIoU / legacy center-distance IoU / VR. SAM: mask mIoU / F1 / VR.",
        "% Grasp and Contact: mIoU / gAcc / VR. All values in percent.",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Task & Checkpoint & Seen & Similar & Novel \\",
        r"\midrule",
    ]
    lookup = {(r["method"], r["task"], r["split"]): r for r in results}
    for task, keys in (
        ("bbox", ("giou", "ciou_legacy")),
        ("sam", ("iou", "f1")),
        ("grasp", ("iou", "gacc")),
        ("contact", ("iou", "gacc")),
    ):
        md += [
            f"## {task}: {' / '.join(keys)} / validity",
            "",
            "| Checkpoint | Seen | Similar | Novel |",
            "|---|---:|---:|---:|",
        ]
        for method in paper["models"]:
            cells = []
            for split in SPLITS:
                r = lookup[method, task, split]
                cells.append(
                    " / ".join(f"{100 * r['clean_valid'][key]:.1f}" for key in keys)
                    + f" / {100 * r['valid_rate']:.1f}"
                )
            md.append(f"| {method} | " + " | ".join(cells) + " |")
            tex.append(f"{task} & {method.replace('_', ' ')} & " + " & ".join(cells) + r" \\")
        md.append("")
    md += [
        "## Comparison with paper Table 4",
        "",
        "Each cell is paper / clean (valid only) / difference in percentage points. "
        "Only metrics with matching names and geometric definitions are included; the test populations still differ.",
        "",
        "| Checkpoint | Metric | Seen | Similar | Novel |",
        "|---|---|---:|---:|---:|",
    ]
    comparison_tex = [
        "% Paper / clean (valid only) / difference in percentage points.",
        "% Populations differ; gAcc uses historical matching and angle conventions.",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Checkpoint & Metric & Seen & Similar & Novel \\",
        r"\midrule",
    ]
    for task, keys in (
        ("bbox", ("giou",)),
        ("grasp", ("iou", "gacc_best_iou_legacy")),
        ("contact", ("iou", "gacc_best_iou_legacy")),
    ):
        for method in paper["models"]:
            for key in keys:
                cells = []
                for split in SPLITS:
                    result = lookup[method, task, split]
                    reference = result["paper"]["gacc" if key == "gacc_best_iou_legacy" else key]
                    clean = 100 * result["clean_valid"][key]
                    cells.append(f"{reference:.1f} / {clean:.1f} / {clean - reference:+.1f}")
                md.append(f"| {method} | {task} {key} | " + " | ".join(cells) + " |")
                label = "legacy gAcc" if key == "gacc_best_iou_legacy" else key
                comparison_tex.append(method.replace("_", " ") + f" & {task} {label} & " + " & ".join(cells) + r" \\")
    comparison_tex += [r"\bottomrule", r"\end{tabular}", ""]
    (dest / "paper_comparison.tex").write_text("\n".join(comparison_tex))
    md += [
        "",
        "## Segmentation reference metrics",
        "",
        "Values are Seen / Similar / Novel percentages. The metric definitions differ, so these columns "
        "are supplied as separate references, with no subtraction or claim of improvement.",
        "",
        "| Checkpoint | Paper F-beta | Paper S-alpha | Clean mask mIoU | Clean mask F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in paper["models"]:
        cells = [" / ".join(f"{row[index]:.1f}" for row in paper["models"][method]["sam"]) for index in (0, 1)]
        for key in ("iou", "f1"):
            cells.append(
                " / ".join(f"{100 * lookup[method, 'sam', split]['clean_valid'][key]:.1f}" for split in SPLITS)
            )
        md.append(f"| {method} | " + " | ".join(cells) + " |")
    md += [
        "",
        "Paper source: [arXiv v1, Table 4](" + paper["source"] + "). "
        "Full published metrics, including segmentation and validity, are transcribed in `../paper_table4.json`.",
        "",
        "Artifacts: `results.json` (48 checkpoint/task/split records), `comparison.csv`, `clean_table.tex`, "
        "`paper_comparison.tex`, `arxiv_update.tex`, "
        "`manifest.json`, and `predictions/*.jsonl.gz` (portable per-object records, including generation responses). "
        "Prediction image paths are relative to the extracted GraspNet_VLG root. "
        "JSON clean/original metrics are fractions; transcribed paper values are percentages. "
        "CSV and LaTeX scores use percentages. The manifest identifies data, model files, dependencies and scoring source by SHA-256.",
        "",
    ]
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    (dest / "README.md").write_text("\n".join(md))
    (dest / "clean_table.tex").write_text("\n".join(tex))
    update = r"""% Paste into the revised manuscript. Requires booktabs.
\paragraph{Evaluation on the cleaned release.}
We evaluate all 12 released RealVLG-R1 checkpoints without retraining on
RealVLG-11B-Clean. We retain the released Kinect evaluation protocol: frame
0000 from scenes 0100--0129 (Seen), 0130--0159 (Similar), and 0160--0189 (Novel).
After cleaning, these splits contain 230, 208, and 89 referring instructions,
respectively, across 90 RGB frames. These counts describe the evaluated slice,
not the entire cleaned dataset. We use greedy decoding with a 512-token limit.
Images are encoded independently, and image features are cached across referring
instructions for the same frame; image resolution and model weights are unchanged.
We report accuracy over structurally valid outputs and validity over all
instructions; supplementary machine-readable results also count invalid
outputs as zero. Grasp and contact accuracy use IoU $>0.25$ and angular
error $<30^\circ$ modulo $180^\circ$. Grasp rectangles have fixed depth 40 px,
and contact rectangles have fixed depth 80 px.

\begin{table*}[t]
\centering
\small
\input{clean_table.tex}
\caption{Released checkpoints evaluated on RealVLG-11B-Clean (percent).
Bbox entries are GIoU / legacy center-distance IoU / validity;
Grasp and Contact entries are mIoU / grasp accuracy / validity.
SAM entries are mask mIoU / F1 / validity, obtained by passing each Bbox
checkpoint's saved predictions to frozen SAM2.1 Hiera Large. Segmentation
references are SAM2 pseudo-labels, so these scores do not establish accuracy
against independently annotated human masks. The legacy center-distance IoU
omits the aspect-ratio term of canonical Complete IoU. Mask F1 and mIoU are
reported separately from the original paper's F-beta and S-alpha.}
\label{tab:realvlg-clean}
\end{table*}

\paragraph{Comparison with the original benchmark.}
Cleaning changes both the retained population and reference annotations.
Consequently, differences from the original Table~4 must not be interpreted
as changes in model capability. We additionally rescore identical predictions
on the retained instructions using their original annotations, holding the
model, images, prompts and outputs fixed to isolate the effect of label changes.
Differences from the original paper additionally reflect the inference protocol,
including independent image encoding, prompts, decoding and parsing.
The paired results and original-paper comparisons are provided with the
public evaluation artifacts. This evaluation does not retrain the models on
the cleaned annotations or rerun closed-source, base-model or SFT baselines.
The main cleaned table accepts any reference that jointly meets the IoU and
angular thresholds, using degrees consistently. For historical comparison,
we separately reproduce the original scorer's maximum-IoU-reference matching
and automatic radians heuristic, labeled \texttt{gacc\_best\_iou\_legacy}.
"""
    (dest / "arxiv_update.tex").write_text(update)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/all_clean"))
    parser.add_argument("--dest", type=Path, default=Path("evaluation/results/clean_all"))
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    predictions = args.dest / "predictions"
    predictions.mkdir(exist_ok=True)
    paper = json.loads(Path("evaluation/results/paper_table4.json").read_text())
    rows = {split: GraspNetVLGDataset(args.root, "kinect", split) for split in SPLITS}
    if [len(rows[s]) for s in SPLITS] != [230, 208, 89]:
        raise ValueError("Unexpected clean Kinect population")
    results = []
    checkpoints = sorted(args.weights.glob("*RealVLG_GraspNet10P_*_[37]B"))
    if len(checkpoints) != 12:
        raise ValueError("Expected twelve checkpoints")
    with ZipFile(args.archive) as archive:
        for model in checkpoints:
            method = model.name.split("_")[0] + "_" + model.name.split("_")[-1]
            task = model.name.split("_")[-2].lower()
            for current_task in [task, "sam"] if task == "bbox" else [task]:
                folder = args.output / model.name / current_task / "kinect"
                for index, split in enumerate(SPLITS):
                    records, summary = audit(folder, current_task, split, rows[split])
                    if current_task == "sam":
                        boxes = [
                            json.loads(line)["prediction"]
                            for line in (args.output / model.name / "bbox/kinect" / f"{split}.jsonl")
                            .read_text()
                            .splitlines()
                        ]
                        if [record["prediction"] for record in records] != boxes:
                            raise ValueError("Segmentation did not use the saved box predictions")
                    paired = rescore(archive, folder, split) if current_task != "sam" else {}
                    paper_scores = dict(
                        zip(
                            paper["metric_order"][current_task],
                            paper["models"][method][current_task][index],
                            strict=True,
                        )
                    )
                    result = dict(
                        checkpoint=model.name,
                        method=method,
                        task=current_task,
                        split=split,
                        count=summary["count"],
                        valid=summary["valid"],
                        valid_rate=summary["valid_rate"],
                        clean_all={k: summary[k] for k in summary["valid_only"]},
                        clean_valid=summary["valid_only"],
                        paper=paper_scores,
                        run=summary,
                    )
                    if paired:
                        close(paired["clean"], result["clean_all"])
                        if current_task in ("grasp", "contact") and any(
                            paired["clean"][key] > paired["original"][key] + 1e-8 for key in ("iou", "gacc")
                        ):
                            raise ValueError("Removing reference pairs cannot increase max IoU or any-reference gAcc")
                        result["original_retained_all"] = paired["original"]
                        result["original_retained_valid"] = {
                            k: v * summary["count"] / summary["valid"] for k, v in paired["original"].items()
                        }
                    # Replace workstation-specific absolute paths for public artifacts.
                    result["run"]["model"] = model.name
                    if "sam_checkpoint" in result["run"]:
                        result["run"]["sam_checkpoint"] = args.sam_checkpoint.name
                    results.append(result)
                    portable = []
                    for record in records:
                        record["image_path"] = "/".join(Path(record["image_path"]).parts[-5:])
                        portable.append(json.dumps(record, ensure_ascii=False))
                    target = predictions / f"{model.name}_{current_task}_{split}.jsonl.gz"
                    target.write_bytes(gzip.compress(("\n".join(portable) + "\n").encode(), mtime=0))
    if len(results) != 48:
        raise ValueError("Incomplete suite")
    (args.dest / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    export_tables(results, paper, args.dest)
    validation = args.output / "logs/vision_cache_validation.json"
    if validation.is_file():
        (args.dest / "vision_cache_validation.json").write_bytes(validation.read_bytes())
    manifest = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        dataset="3David14/RealVLG-11B-Clean",
        camera="kinect",
        frame="0000",
        objects={s: len(rows[s]) for s in SPLITS},
        python=platform.python_version(),
        packages={
            p: importlib.metadata.version(p)
            for p in (
                "torch", "torchvision", "transformers", "accelerate", "numpy", "pillow",
                "tokenizers", "huggingface-hub", "safetensors", "hydra-core", "iopath",
            )
        },
        data={},
        checkpoints={},
        sources={},
        artifacts={},
        sam_checkpoint=dict(name=args.sam_checkpoint.name, sha256=digest(args.sam_checkpoint)),
    )
    try:
        manifest["source_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["source_commit"] = None
    import torch

    manifest["hardware"] = dict(
        gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        cuda=torch.version.cuda,
    )
    import cv2

    manifest["opencv_version"] = cv2.__version__
    manifest["original_metadata"] = {}
    populations = {
        s: dict(
            original_objects=0,
            clean_objects=len(rows[s]),
            original_pairs_on_retained=0,
            clean_pairs=sum(len(r["grasps"]) for r in rows[s]),
        )
        for s in SPLITS
    }
    selected = {s: {(r["scene"], r["object_id"], r["description"]) for r in rows[s]} for s in SPLITS}
    with ZipFile(args.archive) as archive:
        for scene in range(100, 190):
            key = f"metadata/kinect/scene_{scene:04d}/0000.json"
            payload = archive.read(key)
            manifest["original_metadata"][key] = hashlib.sha256(payload).hexdigest()
            split = SPLITS[(scene - 100) // 30]
            for row in json.loads(payload):
                if row.get("grasps"):
                    populations[split]["original_objects"] += 1
                description = row.get("description")
                if (
                    isinstance(description, str)
                    and (f"scene_{scene:04d}", row.get("object_id"), description.strip()) in selected[split]
                ):
                    populations[split]["original_pairs_on_retained"] += len(row["grasps"])
    manifest["populations"] = populations
    paths = set()
    for split in SPLITS:
        for row in rows[split]:
            paths.update((Path(row["image_path"]), Path(row["mask_path"])))
        paths.update(
            args.root / "metadata/kinect" / f"scene_{s:04d}/0000.json"
            for s in {"seen": range(100, 130), "similar": range(130, 160), "novel": range(160, 190)}[split]
        )
    for path in sorted(paths):
        manifest["data"][str(path.relative_to(args.root))] = digest(path)
    for model in checkpoints:
        print("Hashing checkpoint", model.name, flush=True)
        manifest["checkpoints"][model.name] = {
            p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(model.iterdir()) if p.is_file()
        }
    for path in [
        *Path("evaluation").glob("*.py"),
        *Path("evaluation").glob("*.sh"),
        *Path("third_party/sam2/sam2").rglob("*.py"),
        *Path("third_party/sam2/sam2").rglob("*.yaml"),
        Path("evaluation/results/paper_table4.json"),
    ]:
        manifest["sources"][str(path)] = digest(path)
    with (args.dest / "README.md").open("a") as stream:
        stream.write(
            "\n## Population and reference counts\n\n"
            "Original counts below use the repository loader on the original archive's same 90 frames; "
            "the paper does not specify its exact per-split evaluated counts. Pair counts compare only the "
            "objects retained by cleaning.\n\n"
            "| Split | Original eligible objects | Clean objects | Original pairs on retained objects | Clean pairs |\n"
            "|---|---:|---:|---:|---:|\n"
        )
        for split, pop in populations.items():
            stream.write(
                f"| {split} | {pop['original_objects']} | {pop['clean_objects']} | "
                f"{pop['original_pairs_on_retained']} | {pop['clean_pairs']} |\n"
            )
    for path in sorted(args.dest.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["artifacts"][str(path.relative_to(args.dest))] = digest(path)
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Audited {len(results)} results and wrote {args.dest}", flush=True)


if __name__ == "__main__":
    main()
