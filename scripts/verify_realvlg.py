"""Verify cleaned archives and export a manifest for the complete release."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def verify(path, test_root=None):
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
            for obj in json.loads(data):
                objects += 1
                if not obj["grasps"] or len(obj["grasps"]) != len(obj["contact_points"]):
                    raise ValueError(name)
                pairs += len(obj["grasps"])
                used.update(root + obj[k] for k in ("image_path", "mask_path"))
            used.add(name)
        if used != set(z.namelist()) or len(used) != len(z.filelist):
            raise ValueError(f"Missing, extra or duplicate files in {path}")
        if broken := z.testzip():
            raise ValueError(broken)
    if (frames, objects, pairs) != (report["frames"], report.get("kept", 0), report.get("pairs_kept", 0)):
        raise ValueError(path)
    return dict(sha256=digest.hexdigest(), bytes=path.stat().st_size, counts=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--test-root", type=Path)
    args = parser.parse_args()
    archives = [f"{name}_VLG/{name}.zip" for name in ("Cornell", "VMRD", "OCID")]
    archives.extend(f"GraspNet_VLG/scene_{i:04}.zip" for i in range(190))
    totals = {}
    files = {}
    for key in archives:
        path = args.root / key
        files[key] = verify(path, args.test_root)
        totals.setdefault(path.parent.name, Counter()).update(files[key]["counts"])
        print(key, flush=True)
    manifest = args.root / "manifest.json"
    manifest.with_suffix(".tmp").write_text(json.dumps(dict(totals=totals, files=files), indent=2))
    manifest.with_suffix(".tmp").replace(manifest)
    print(totals)


if __name__ == "__main__":
    main()
