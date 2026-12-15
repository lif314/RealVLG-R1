<p align="center">
  <h1 align="center">
    RealVLG-R1: A Large-Scale Real-World Visual-Language Grounding Benchmark for Robotic Perception and Manipulation
    <br>
    [CVPR 2026]
  </h1>
  <p align="center">
  <a href="https://lif314.github.io/"><strong>Linfei Li</strong></a>
  ·
  <a href="https://scholar.google.com/citations?user=8VOk_S4AAAAJ&hl=en"><strong>Lin Zhang*</strong></a>
  ·
  <a href="https://scholar.google.com/citations?user=A0N_mS0AAAAJ&hl=en"><strong>Ying Shen</strong></a>
</p>

  <h3 align="center"><a href="https://lif314.github.io/projects/realvlg_r1/">🌐Project page</a> 
  | <a href="https://modelscope.cn/datasets/cslinfeili/RealVLG-11B">📊ModelScope</a> | <a href="https://huggingface.co/datasets/3David14/RealVLG-11B-Clean">🤗 Clean dataset</a> | <a href="https://modelscope.cn/datasets/cslinfeili/RealVLG-Benchmark/files">📊Models </a> | <a href="https://cvpr.thecvf.com/virtual/2026/poster/36174">📝Paper(CVF)</a> | <a href="https://arxiv.org/abs/2603.14880">📝Paper(arXiv)</a>
  </h3>
  <div align="center"></div>
</p>

<p align="left">
  <a href="">
    <img src="./assets/teaser.png" alt="teaser" width="100%">
  </a>
</p>

<!-- TABLE OF CONTENTS -->
<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#installation">Installation</a>
    </li>
    <li>
      <a href="#datasets">Datasets</a>
    </li>
    <li>
      <a href="#benchmarking">Benchmarking</a>
    </li>
    <li>
      <a href="#inference">Inference</a>
    </li>
    <li>
      <a href="#acknowledgement">Acknowledgement</a>
    </li>
    <li>
      <a href="#citation">Citation</a>
    </li>
  </ol>
</details>

## Installation
> **Note**: If you encounter version issues during the installation process, please refer to [EasyR1](https://github.com/hiyouga/EasyR1) and [veRL](https://github.com/verl-project/verl). For tested environments, please refer to [install.sh](./install.sh).

```bash
conda create -n realvlgr1 python==3.10
conda activate realvlgr1

git clone git@github.com:lif314/RealVLG-R1.git
cd RealVLG-R1

pip install -e .
```

## Datasets
You can download the relevant datasets from [ModelScope RealVLG-11B](https://modelscope.cn/datasets/cslinfeili/RealVLG-11B).

Each data sample is annotated as follows:
```json
[
  {
    "image_name": "",
    "image_path": "",
    "object_id": "",
    "mask_path": "",
    "description": "",
    "label": "", # short description
    "bbox": [x1, y1, x2, y2],
    "grasps": [
      [x0,y0,x1,y1,x2,y2,x3,y3],
      ...
    ],
    "contact_points": [
    [x1,y1, x2, y2],
    ...
    ]
  }
]
```

The definition diagrams of bbox and grasp are shown in the figure below:
<p align="center">
  <a href="">
    <img src="./assets/anno_demo.png" alt="anno" width="60%">
  </a>
</p>

### Usage

Download the dataset and extract `xxx_VLG.zip`. In each `xxx_VLG` folder, run `python metadata_viewer.py` to view the data formatting. The left/right keys switch between different objects in the same image, and the up/down keys switch between images. The visualization of different data subsets is shown below:

| Subdata | Cornell_VLG | VMRD_VLG | OCID_VLG | GraspNet_VLG | Jacquard_VLG |
|---------|-------------|----------|----------|--------------|---------------|
| Demo    | ![](./assets/cornell.png) | ![](./assets/vmrd.png) | ![](./assets/ocid.png) | ![](./assets/graspnet.png) | ![](./assets/jacquard.png) |

For more detailed data loading, please refer to `metadata_viewer.py`.

> Note: ``Jacquard_VLG`` is a simulated dataset not discussed in the paper. Its language annotations are derived from ShapeNetSem category labels.

### Original and cleaned releases

| | [ModelScope RealVLG-11B](https://modelscope.cn/datasets/cslinfeili/RealVLG-11B) | [Hugging Face RealVLG-11B-Clean](https://huggingface.co/datasets/3David14/RealVLG-11B-Clean) |
|---|---|---|
| Coverage | Four real datasets plus Jacquard | Cornell, VMRD, OCID and GraspNet only |
| Layout | One archive per source with metadata and metadata_filter | One ZIP per small source and one per GraspNet scene, including both cameras. Extract all into the same parent directory |
| Targets | Original boxes, poses and contacts | Tight mask boxes, aligned pose/contact lists and referenced assets only |
| Evaluation | Original benchmark in [Table 4](https://arxiv.org/pdf/2603.14880) | Filtered population and revised targets. Report the version with every score |

Check the Hugging Face card for upload status. A complete download has 193 ZIP files and a SHA-256 manifest.

```bash
hf download 3David14/RealVLG-11B-Clean --repo-type dataset --local-dir clean
for archive in clean/*/*.zip; do unzip -qo "$archive" -d data; done
```

To rebuild locally, install `numpy opencv-python-headless orjson`. Start from the original `metadata` in the four ZIPs. The cleaner skips existing ZIP/report pairs, so use a fresh destination if changing rules. Local `.rejects` files record metadata path, zero-based row and first rejection reason. Empty frame arrays preserve frame numbers.

```bash
python scripts/clean_realvlg.py /path/to/RealVLG-11B clean-local
python scripts/verify_realvlg.py clean-local
```

We require a non-placeholder description containing an English letter, matching image and mask dimensions, and at least 16 foreground pixels. OCID uses the target instance ID. The other three sources use binary SAM2 pseudo-labels. We require a valid in-frame original box with IoU ≥ 0.5 against the mask bounding rectangle. The new box uses original pixels with exclusive right and bottom bounds.

A row must have equal numbers of grasps and contact pairs. Each retained pair has finite in-frame coordinates, edge lengths and contact separation > 1 px, absolute cosine of the first corner angle < 0.2 and opposing edge vectors summing to within 2 px of zero. Contacts match the midpoints of edges (1,2) and (0,3) within 1 px in either order. Both centers must land on foreground. Open jaws can extend beyond the object. Rows with no surviving pairs are removed. These checks cannot establish that every description is semantically correct or that a grasp will succeed on hardware.

## Benchmarking
### Training

Activate the training environment and run from the project root. The original 16 Slurm launchers retain the four-GPU recipes. Adjust scheduler directives for your cluster. Set `MODEL_PATH`, `DATA_PATH` (parent of `data/`) and `OUTDIR` to override defaults. Generate parquet on a filesystem visible to the training workers since paths are absolute. Training selects every tenth frame in scenes 0–99. Validation uses the benchmark test frames, so avoid tuning on these scores.

```bash
pip install pyarrow
python scripts/build_gs10p_dataset.py data/GraspNet_VLG --output data
```

```bash
# Bbox
bash examples/realvlg/bbox/qwen2_5_vl_3b_graspnet10p_bbox_grpo.slurm

# Seg
# First, download the SAM2 model into `./third_party/sam2/checkpoints/sam2.1_hiera_large.pt`.
mkdir -p third_party/sam2/checkpoints
wget -P third_party/sam2/checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

bash examples/realvlg/bbox_sam2/qwen2_5_vl_3b_graspnet10p_SAM_grpo.slurm

# Grasp
bash examples/realvlg/grasp/qwen2_5_vl_3b_graspnet10p_Grasp_grpo.slurm

# Contact
bash examples/realvlg/contact/qwen2_5_vl_3b_graspnet10p_contact_grpo.slurm
```
> Convert to Hugging Face model
> ```bash
> python3 scripts/model_merger.py --local_dir path/to/the/model
> ```

### Evaluation

Run from the repository root with Python 3.10+. For a standalone evaluation environment install PyTorch and torchvision for your CUDA version, then run

```bash
pip install "transformers==4.53.3" "accelerate>=1.9" pillow opencv-python-headless numpy orjson pyarrow
# Optional for SAM2
pip install -e third_party/sam2
python -m unittest discover -s tests -p test_realvlg.py
```

Set the paths to extracted data and [model directories](https://modelscope.cn/datasets/cslinfeili/RealVLG-Benchmark/files). The same commands accept the original or cleaned data root. Use a distinct output directory for each version.

```bash
root=data/GraspNet_VLG
weights=../RealVLG-Benchmark
bbox="$weights/GSPO_RealVLG_GraspNet10P_Bbox_3B"
grasp="$weights/GRPO_RealVLG_GraspNet10P_Grasp_3B"
contact="$weights/GRPO_RealVLG_GraspNet10P_Contact_3B"
sam=third_party/sam2/checkpoints/sam2.1_hiera_large.pt
common=(--root "$root" --camera kinect --split all --batch-size 1 --output outputs/clean)
python -m evaluation.run "${common[@]}" --task bbox --model "$bbox"
python -m evaluation.run "${common[@]}" --task grasp --model "$grasp"
python -m evaluation.run "${common[@]}" --task contact --model "$contact"
python -m evaluation.run "${common[@]}" --task sam --model "$bbox" --sam-checkpoint "$sam"
```

The default GraspNet protocol uses frame 0000 in scenes 100–129 (Seen), 130–159 (Similar) and 160–189 (Novel). Missing scene files cause an error. Use `--split seen --limit 5` for a smoke test. For Cornell, VMRD or OCID use the corresponding extracted root with `--split all-frames` to evaluate every annotated image. That mode also includes training frames if used on GraspNet.

Results under `OUTPUT/MODEL/TASK/CAMERA/` include per-object JSONL and split summaries. Each new run replaces the same split's files. The runner uses greedy decoding, SDPA and left padding. It counts unparseable predictions as zero and reports valid rate separately. The paper reports metrics on valid predictions. Box metrics include IoU, GIoU and the repository's center-distance approximation (`ciou_legacy`). SAM2 returns mask IoU and F1. For grasp and contact we report maximum polygon IoU and success if any one reference has IoU > 0.25 and angular error < 30° modulo 180°. Grasp depth is 40 px and contact rectangles use 80 px depth.

## Inference

Use the model paths above with an RGB image and an English referring expression. The runner prints the prediction and writes JSONL. SAM2 also saves `mask.png`. Box coordinates are xyxy, contact coordinates are two xy points, and grasp parameters are center x, center y, angle in degrees and opening width in pixels.

```bash
one=(--image image.png --instruction "The scissors next to the toothpaste tube")
python -m evaluation.run "${one[@]}" --task bbox --model "$bbox"
python -m evaluation.run "${one[@]}" --task grasp --model "$grasp"
python -m evaluation.run "${one[@]}" --task contact --model "$contact"
python -m evaluation.run "${one[@]}" --task sam --model "$bbox" --sam-checkpoint "$sam"
```

## Acknowledgement
We thank the authors of the following repositories for their open-source code:
- [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [VeRL](https://github.com/verl-project/verl)
- [EasyR1](https://github.com/hiyouga/easyr1)

If you use this dataset, please cite the relevant work and comply with their licenses.
- [Cornell](https://www.kaggle.com/datasets/oneoneliu/cornell-grasp)
- [VMRD](https://opendatalab.com/OpenDataLab/VMRD)
- [OCID-Grasp](https://github.com/stefan-ainetter/grasp_det_seg_cnn)
- [GraspNet](https://graspnet.net/)
- [Jacquard](https://jacquard.liris.cnrs.fr/)


## Citation

If you find our paper and code useful for your research, please use the following BibTeX entry.

```bibtex
@inproceedings{li2026realvlgr1,
  title     = {RealVLG-R1: A Large-Scale Real-World Visual-Language Grounding Benchmark for Robotic Perception and Manipulation},
  author    = {Li, Linfei and Zhang, Lin and Shen, Ying},
  booktitle = {CVPR},
  year      = {2026},
}
```
