# All released checkpoints on RealVLG-11B-Clean

Kinect, frame 0000 in scenes 0100–0189; Seen / Similar / Novel have 230 / 208 / 89 instructions.

Scores are percentages. Accuracy columns below use valid predictions, matching the paper's denominator. `comparison.csv` and `results.json` also contain scores over all instructions (invalid outputs contribute zero). No retraining or checkpoint selection on this test set was performed.

The original labels on retained rows rescore exactly the same predictions, isolating label changes. Clean versus paper differences additionally reflect filtering, prompts, vision encoding, decoding and parser differences; they do not measure a change in model capability.

The suite uses independent image encoding with a two-frame feature cache, avoiding Qwen's dense cross-image SDPA mask. Prompts, image resolution, model weights and greedy decoding are unchanged. Independent and joint batch encoding can produce different features and generated answers. The six-request validation artifact records this difference, as well as bitwise equality between cached and direct single-image features. Run settings and the cache implementation are included in the manifest.

The published archive has 12 Bbox/Grasp/Contact checkpoints. Segmentation below uses each of the four Bbox checkpoints with frozen SAM2.1 Hiera Large; no separately trained segmentation checkpoint is present. Masks are evaluated against GraspNet SAM2 pseudo-labels. Mask mIoU/F1 are separate from the paper's F-beta/S-alpha and no direct delta is computed. `ciou_legacy` is the repository's center-distance approximation, not canonical Complete IoU; it is not subtracted from paper cIoU.

`gacc` accepts any reference satisfying both thresholds, with angles in degrees modulo 180. `gacc_best_iou_legacy` instead checks the angle of the maximum-IoU reference and retains the original scripts' automatic radians heuristic. Main clean tables use `gacc`; paper comparisons use the explicitly named legacy score. Both are available for the clean and paired original labels.

## bbox: giou / ciou_legacy / validity

| Checkpoint | Seen | Similar | Novel |
|---|---:|---:|---:|
| GRPO_3B | 77.0 / 77.4 / 97.4 | 77.4 / 77.5 / 97.6 | 79.9 / 80.2 / 95.5 |
| GSPO_3B | 78.8 / 79.1 / 100.0 | 75.2 / 75.7 / 100.0 | 76.0 / 77.0 / 100.0 |
| GRPO_7B | 77.9 / 78.3 / 100.0 | 76.4 / 76.8 / 100.0 | 83.8 / 83.7 / 100.0 |
| GSPO_7B | 78.7 / 78.9 / 100.0 | 78.3 / 78.5 / 100.0 | 83.5 / 83.4 / 100.0 |

## sam: iou / f1 / validity

| Checkpoint | Seen | Similar | Novel |
|---|---:|---:|---:|
| GRPO_3B | 85.1 / 90.3 / 97.4 | 86.4 / 91.3 / 97.6 | 84.2 / 90.1 / 95.5 |
| GSPO_3B | 85.7 / 91.0 / 100.0 | 84.1 / 88.8 / 100.0 | 81.7 / 87.3 / 100.0 |
| GRPO_7B | 85.3 / 90.6 / 100.0 | 85.4 / 89.9 / 100.0 | 85.8 / 91.6 / 100.0 |
| GSPO_7B | 85.9 / 91.3 / 100.0 | 86.8 / 91.5 / 100.0 | 86.5 / 92.5 / 100.0 |

## grasp: iou / gacc / validity

| Checkpoint | Seen | Similar | Novel |
|---|---:|---:|---:|
| GRPO_3B | 34.5 / 43.9 / 100.0 | 30.3 / 38.3 / 99.0 | 24.7 / 34.8 / 100.0 |
| GSPO_3B | 28.2 / 36.5 / 100.0 | 27.0 / 33.7 / 100.0 | 24.4 / 19.1 / 100.0 |
| GRPO_7B | 30.8 / 39.1 / 95.7 | 28.8 / 36.4 / 93.8 | 27.7 / 40.2 / 97.8 |
| GSPO_7B | 33.1 / 36.5 / 100.0 | 28.7 / 32.7 / 100.0 | 26.4 / 31.5 / 100.0 |

## contact: iou / gacc / validity

| Checkpoint | Seen | Similar | Novel |
|---|---:|---:|---:|
| GRPO_3B | 51.7 / 46.5 / 100.0 | 51.0 / 44.2 / 100.0 | 43.3 / 48.3 / 100.0 |
| GSPO_3B | 50.1 / 40.4 / 100.0 | 49.1 / 41.3 / 100.0 | 44.3 / 39.3 / 100.0 |
| GRPO_7B | 53.2 / 47.8 / 100.0 | 52.1 / 46.6 / 100.0 | 46.1 / 41.6 / 100.0 |
| GSPO_7B | 54.2 / 51.3 / 100.0 | 53.1 / 48.1 / 100.0 | 45.7 / 53.9 / 100.0 |

## Comparison with paper Table 4

Each cell is paper / clean (valid only) / difference in percentage points. Only metrics with matching names and geometric definitions are included; the test populations still differ.

| Checkpoint | Metric | Seen | Similar | Novel |
|---|---|---:|---:|---:|
| GRPO_3B | bbox giou | 87.2 / 77.0 / -10.2 | 86.5 / 77.4 / -9.1 | 78.5 / 79.9 / +1.4 |
| GSPO_3B | bbox giou | 87.7 / 78.8 / -8.9 | 84.6 / 75.2 / -9.4 | 78.0 / 76.0 / -2.0 |
| GRPO_7B | bbox giou | 88.0 / 77.9 / -10.1 | 83.4 / 76.4 / -7.0 | 84.6 / 83.8 / -0.8 |
| GSPO_7B | bbox giou | 89.0 / 78.7 / -10.3 | 86.4 / 78.3 / -8.1 | 88.5 / 83.5 / -5.0 |
| GRPO_3B | grasp iou | 34.7 / 34.5 / -0.2 | 28.2 / 30.3 / +2.1 | 16.3 / 24.7 / +8.4 |
| GRPO_3B | grasp gacc_best_iou_legacy | 40.3 / 41.3 / +1.0 | 31.9 / 35.4 / +3.5 | 17.1 / 32.6 / +15.5 |
| GSPO_3B | grasp iou | 29.2 / 28.2 / -1.0 | 27.6 / 27.0 / -0.6 | 15.3 / 24.4 / +9.1 |
| GSPO_3B | grasp gacc_best_iou_legacy | 33.6 / 32.6 / -1.0 | 30.6 / 30.8 / +0.2 | 9.1 / 16.9 / +7.8 |
| GRPO_7B | grasp iou | 32.2 / 30.8 / -1.4 | 28.8 / 28.8 / +0.0 | 17.0 / 27.7 / +10.7 |
| GRPO_7B | grasp gacc_best_iou_legacy | 39.3 / 36.8 / -2.5 | 36.3 / 33.3 / -3.0 | 19.1 / 39.1 / +20.0 |
| GSPO_7B | grasp iou | 33.6 / 33.1 / -0.5 | 27.9 / 28.7 / +0.8 | 16.5 / 26.4 / +9.9 |
| GSPO_7B | grasp gacc_best_iou_legacy | 32.8 / 32.2 / -0.6 | 30.2 / 30.8 / +0.6 | 18.3 / 30.3 / +12.0 |
| GRPO_3B | contact iou | 51.9 / 51.7 / -0.2 | 47.8 / 51.0 / +3.2 | 26.9 / 43.3 / +16.4 |
| GRPO_3B | contact gacc_best_iou_legacy | 33.2 / 32.2 / -1.0 | 31.9 / 34.1 / +2.2 | 20.2 / 33.7 / +13.5 |
| GSPO_3B | contact iou | 48.6 / 50.1 / +1.5 | 46.5 / 49.1 / +2.6 | 26.9 / 44.3 / +17.4 |
| GSPO_3B | contact gacc_best_iou_legacy | 29.6 / 29.6 / -0.0 | 28.1 / 30.8 / +2.7 | 17.7 / 28.1 / +10.4 |
| GRPO_7B | contact iou | 53.3 / 53.2 / -0.1 | 50.5 / 52.1 / +1.6 | 30.1 / 46.1 / +16.0 |
| GRPO_7B | contact gacc_best_iou_legacy | 33.1 / 33.5 / +0.4 | 34.9 / 35.1 / +0.2 | 20.7 / 32.6 / +11.9 |
| GSPO_7B | contact iou | 55.3 / 54.2 / -1.1 | 50.6 / 53.1 / +2.5 | 28.9 / 45.7 / +16.8 |
| GSPO_7B | contact gacc_best_iou_legacy | 37.2 / 38.7 / +1.5 | 36.2 / 38.5 / +2.3 | 25.0 / 44.9 / +19.9 |

## Segmentation reference metrics

Values are Seen / Similar / Novel percentages. The metric definitions differ, so these columns are supplied as separate references, with no subtraction or claim of improvement.

| Checkpoint | Paper F-beta | Paper S-alpha | Clean mask mIoU | Clean mask F1 |
|---|---:|---:|---:|---:|
| GRPO_3B | 87.4 / 85.8 / 50.3 | 45.2 / 43.9 / 39.4 | 85.1 / 86.4 / 84.2 | 90.3 / 91.3 / 90.1 |
| GSPO_3B | 88.7 / 85.0 / 49.1 | 45.3 / 43.7 / 39.6 | 85.7 / 84.1 / 81.7 | 91.0 / 88.8 / 87.3 |
| GRPO_7B | 89.2 / 85.0 / 52.2 | 45.3 / 43.8 / 39.7 | 85.3 / 85.4 / 85.8 | 90.6 / 89.9 / 91.6 |
| GSPO_7B | 88.9 / 86.6 / 52.0 | 45.4 / 43.8 / 39.7 | 85.9 / 86.8 / 86.5 | 91.3 / 91.5 / 92.5 |

Paper source: [arXiv v1, Table 4](https://arxiv.org/html/2603.14880v1#S5.T4). Full published metrics, including segmentation and validity, are transcribed in `../paper_table4.json`.

Artifacts: `results.json` (48 checkpoint/task/split records), `comparison.csv`, `clean_table.tex`, `paper_comparison.tex`, `arxiv_update.tex`, `manifest.json`, and `predictions/*.jsonl.gz` (portable per-object records, including generation responses). Prediction image paths are relative to the extracted GraspNet_VLG root. JSON clean/original metrics are fractions; transcribed paper values are percentages. CSV and LaTeX scores use percentages. The manifest identifies data, model files, dependencies and scoring source by SHA-256.

## Population and reference counts

Original counts below use the repository loader on the original archive's same 90 frames; the paper does not specify its exact per-split evaluated counts. Pair counts compare only the objects retained by cleaning.

| Split | Original eligible objects | Clean objects | Original pairs on retained objects | Clean pairs |
|---|---:|---:|---:|---:|
| seen | 253 | 230 | 4593 | 3302 |
| similar | 235 | 208 | 4125 | 3094 |
| novel | 164 | 89 | 1747 | 1299 |
