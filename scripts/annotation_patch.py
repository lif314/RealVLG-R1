"""Distribute exact cleaned metadata as a compact patch over the ModelScope ZIP files."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import orjson


def apply_rows(rows, changes):
    result = []
    for index, box, keep in changes:
        obj = rows[index].copy()
        obj["description"] = obj["description"].strip()
        obj["bbox"] = box
        for field in ("grasps", "contact_points"):
            obj[field] = [obj[field][i] for i in keep]
        result.append(obj)
    return orjson.dumps(result)


def diff_rows(rows, cleaned):
    changes = []
    candidates = iter(enumerate(rows))
    for row in cleaned:
        for index, original in candidates:
            if (row["mask_path"], row["object_id"], row["description"]) == (
                original["mask_path"],
                original["object_id"],
                original["description"].strip(),
            ):
                break
        else:
            raise ValueError("No original row")
        pairs = enumerate(zip(original["grasps"], original["contact_points"], strict=True))
        keep = []
        for target in zip(row["grasps"], row["contact_points"], strict=True):
            keep.append(next(i for i, pair in pairs if pair == target))
        changes.append([index, row["bbox"], keep])
    return changes


def create_patch(source, cleaned, patch):
    for name in cleaned.namelist():
        if not name.endswith(".json"):
            continue
        key = name if name in source.NameToInfo else name.split("/", 1)[1]
        raw = source.read(key)
        rows = orjson.loads(raw)
        data = cleaned.read(name)
        changes = diff_rows(rows, orjson.loads(data))
        if apply_rows(rows, changes) != data:
            raise ValueError(f"Cannot reproduce {name}")
        patch.writestr(name, orjson.dumps([hashlib.sha256(raw).hexdigest(), changes]))


def restore(source, patch, root, dataset):
    for name in patch.namelist():
        if not name.startswith(dataset + "/metadata/"):
            continue
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix != ".json":
            raise ValueError(name)
        key = name if name in source.NameToInfo else name.split("/", 1)[1]
        raw = source.read(key)
        digest, changes = orjson.loads(patch.read(name))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Source version mismatch for {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(apply_rows(orjson.loads(raw), changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of original ZIP files")
    parser.add_argument("patch", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create-from", type=Path, help="Directory of cleaned shards")
    mode.add_argument("--extract-to", type=Path, help="New metadata output directory")
    args = parser.parse_args()
    if args.extract_to and args.extract_to.exists():
        parser.error("Use a new output directory to protect source metadata")
    temp = args.patch.with_suffix(".tmp") if args.create_from else args.patch
    with ZipFile(temp, "w" if args.create_from else "r", compression=ZIP_DEFLATED) as patch:
        for name in ("Cornell", "VMRD", "OCID", "GraspNet"):
            dataset = name + "_VLG"
            with ZipFile(args.source / (dataset + ".zip")) as source:
                if args.create_from:
                    files = [f"scene_{i:04}" for i in range(190)] if name == "GraspNet" else [name]
                    for shard in files:
                        with ZipFile(args.create_from / dataset / (shard + ".zip")) as cleaned:
                            create_patch(source, cleaned, patch)
                        print(shard, flush=True)
                else:
                    restore(source, patch, args.extract_to, dataset)
    if args.create_from:
        temp.replace(args.patch)


if __name__ == "__main__":
    main()
