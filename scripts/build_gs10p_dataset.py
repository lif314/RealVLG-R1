"""Write EasyR1 parquet inputs from an extracted GraspNet_VLG directory."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def examples(root, camera, scenes, stride):
    for scene in scenes:
        folder = root / "metadata" / camera / f"scene_{scene:04d}"
        for frame in range(0, 256 if scene < 100 else 1, stride):
            path = folder / f"{frame:04d}.json"
            for obj in json.loads(path.read_bytes()):
                if not obj.get("grasps"):
                    continue
                answer = {key: obj[key] for key in ("bbox", "grasps", "contact_points")}
                for field in ("image_path", "mask_path"):
                    asset = root / obj[field]
                    if not asset.is_file():
                        raise FileNotFoundError(asset)
                    answer[field] = str(asset)
                yield {
                    "images": [answer["image_path"]],
                    "problem": "<image>" + obj["description"],
                    "answer": json.dumps(answer, allow_nan=False),
                }


def write(path, rows):
    schema = pa.schema([("images", pa.list_(pa.string())), ("problem", pa.string()), ("answer", pa.string())])
    tmp = path.with_suffix(".tmp")
    count = 0
    with pq.ParquetWriter(tmp, schema) as writer:
        batch = []
        for row in rows:
            batch.append(row)
            count += 1
            if len(batch) == 512:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    if not count:
        raise ValueError(f"No samples for {path}")
    tmp.replace(path)
    print(path, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--camera", choices=["kinect", "realsense"], default="kinect")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    suffix = "kn" if args.camera == "kinect" else "rs"
    if args.split != "test":
        write(
            args.output / f"train_gs_{suffix}_10p.parquet", examples(args.root.resolve(), args.camera, range(100), 10)
        )
    if args.split != "train":
        write(
            args.output / f"test_gs_{suffix}.parquet", examples(args.root.resolve(), args.camera, range(100, 190), 1)
        )
