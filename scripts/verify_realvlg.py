"""Verify cleaned archives and export a manifest for the complete release."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def preserved(row, original):
    """Check non-geometric fields and the ordered subset of aligned source pairs."""
    fields = ("grasps", "contact_points", "bbox", "description")
    if row["description"] != original["description"].strip():
        return False
    if row.keys() != original.keys() or any(row[k] != original[k] for k in row if k not in fields):
        return False
    if len(original["grasps"]) != len(original["contact_points"]):
        return False
    pairs = zip(original["grasps"], original["contact_points"])
    return all(
        any(pair == candidate for candidate in pairs)
        for pair in zip(row["grasps"], row["contact_points"], strict=True)
    )


def verify(path, test_root=None, source=None):
    report = json.loads(path.with_suffix(".json").read_bytes())
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    root = path.parent.name + "/"
    frames = objects = pairs = 0
    used = set()
    with ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith(root + "metadata/"):
                continue
            frames += 1
            data = z.read(name)
            if test_root and (test_root / name).is_file() and data != (test_root / name).read_bytes():
                raise ValueError(f"Evaluation metadata mismatch in {name}")
            rows = json.loads(data)
            if source is not None:
                original_name = name if name in source.NameToInfo else name[len(root) :]
                originals = iter(json.loads(source.read(original_name)))
                for row in rows:
                    if not any(preserved(row, original) for original in originals):
                        raise ValueError(f"Modified or reordered annotation in {name}")
            for obj in rows:
                objects += 1
                if not obj["grasps"] or len(obj["grasps"]) != len(obj["contact_points"]):
                    raise ValueError(name)
                mask = cv2.imdecode(np.frombuffer(z.read(root + obj["mask_path"]), np.uint8), cv2.IMREAD_UNCHANGED)
                if root == "OCID_VLG/":
                    mask = (mask == int(obj["object_id"])).astype(np.uint8)
                x, y, w, h = cv2.boundingRect(mask)
                if not w or not h or obj["bbox"] != [x, y, x + w, y + h]:
                    raise ValueError(f"Incorrect mask box in {name}")
                pairs += len(obj["grasps"])
                used.update(root + obj[k] for k in ("image_path", "mask_path"))
            used.add(name)
        if used != set(z.namelist()) or len(used) != len(z.filelist):
            raise ValueError(f"Missing, extra or duplicate files in {path}")
        if source is not None:
            for key in used:
                if key.endswith(".json"):
                    continue
                source_key = key if key in source.NameToInfo else key[len(root) :]
                if source.getinfo(source_key).CRC != z.getinfo(key).CRC:
                    raise ValueError(f"Modified asset {key}")
        if broken := z.testzip():
            raise ValueError(broken)
    if (frames, objects, pairs) != (report["frames"], report.get("kept", 0), report.get("pairs_kept", 0)):
        raise ValueError(path)
    return dict(sha256=digest.hexdigest(), bytes=path.stat().st_size, counts=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--source", type=Path, help="Require each kept row to match its original ZIP metadata")
    args = parser.parse_args()
    archives = [f"{name}_VLG/{name}.zip" for name in ("Cornell", "VMRD", "OCID")]
    archives.extend(f"GraspNet_VLG/scene_{i:04}.zip" for i in range(190))
    totals = {}
    files = {}
    with ExitStack() as stack:
        sources = {}
        for key in archives:
            path = args.root / key
            dataset = path.parent.name
            if args.source and dataset not in sources:
                sources[dataset] = stack.enter_context(ZipFile(args.source / (dataset + ".zip")))
            files[key] = verify(path, args.test_root, sources.get(dataset))
            totals.setdefault(dataset, Counter()).update(files[key]["counts"])
            print(key, flush=True)
    manifest = args.root / "manifest.json"
    manifest.with_suffix(".tmp").write_text(json.dumps(dict(totals=totals, files=files), indent=2))
    manifest.with_suffix(".tmp").replace(manifest)
    print(totals)


if __name__ == "__main__":
    main()
