"""Build independently extractable shards from the four real-world archives."""

import argparse
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import orjson as json


SOURCES = ("Cornell", "VMRD", "OCID", "GraspNet")


def decode(data):
    if data:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def pairs(grasps, contacts, mask):
    """Validate aligned pairs without requiring open jaws to lie inside the object."""
    h, w = mask.shape
    good = []
    for i, (g, c) in enumerate(zip(grasps, contacts)):
        try:
            if len(g) == 8 and len(c) == 4 and np.isfinite(g + c).all():
                good.append(i)
        except (ValueError, TypeError):
            continue
    if not good:
        return []
    p = np.array([grasps[i] for i in good], float).reshape(-1, 4, 2)
    q = np.array([contacts[i] for i in good], float).reshape(-1, 2, 2)
    valid = ((p >= 0) & (p < [w, h])).all((1, 2)) & ((q >= 0) & (q < [w, h])).all((1, 2))
    edges = np.roll(p, -1, axis=1) - p
    u, v = edges[:, 0], edges[:, 1]
    lengths = np.linalg.norm(edges, axis=2)
    valid &= (lengths > 1).all(1)
    valid &= abs((u * v).sum(1)) < 0.2 * lengths[:, 0] * lengths[:, 1]
    valid &= (np.linalg.norm(edges[:, :2] + edges[:, 2:], axis=2) <= 2).all(1)
    expected = (p[:, [1, 0]] + p[:, [2, 3]]) / 2
    valid &= np.minimum(*(np.linalg.norm(expected - r, axis=2).max(1) for r in (q, q[:, ::-1]))) <= 1
    valid &= np.linalg.norm(q[:, 0] - q[:, 1], axis=1) > 1
    for pts in (q.mean(1), p.mean(1)):
        x, y = np.clip(np.rint(pts), 0, [w - 1, h - 1]).astype(int).T
        valid &= mask[y, x] > 0
    return np.array(good)[valid].tolist()


def check(a, shape, data, ocid, stats):
    desc = a.get("description")
    if (
        not isinstance(desc, str)
        or desc.strip().lower() in {"none", "unknown", "null", "n/a", "nan"}
        or not re.search("[a-zA-Z]", desc)
    ):
        return "instruction"
    if not shape or list(shape) != a.get("image_size_hw"):
        return "image"
    m = decode(data)
    if m is None or m.shape != shape:
        return "mask"
    m = (m == int(a["object_id"]) if ocid else m > 0).astype(np.uint8)
    if cv2.countNonZero(m) < 16:
        return "empty_mask"
    x, y, w, h = cv2.boundingRect(m)
    box = a.get("bbox")
    if not isinstance(box, list) or len(box) != 4 or not np.isfinite(box).all():
        return "bbox"
    l, t, r, b = box
    if not (0 <= l < r <= shape[1] and 0 <= t < b <= shape[0]):
        return "bbox_bounds"
    inter = max(0, min(r, x + w) - max(l, x)) * max(0, min(b, y + h) - max(t, y))
    if inter / (w * h + (r - l) * (b - t) - inter) < 0.5:
        return "bbox_mask_iou"
    g, c = a.get("grasps") or [], a.get("contact_points") or []
    if len(g) != len(c):
        return "unaligned"
    keep = pairs(g, c, m)
    stats["pairs_checked"] += len(g)
    if not keep:
        return "no_valid_pair"
    stats["pairs_kept"] += len(keep)
    a.update(
        description=desc.strip(),
        bbox=[x, y, x + w, y + h],
        grasps=[g[i] for i in keep],
        contact_points=[c[i] for i in keep],
    )
    return "kept"


def frame(args):
    name, rows, assets, ocid = args
    stats, kept, files, errors = Counter(), [], set(), []
    images = {}
    for i, a in enumerate(rows):
        ip, mp = a.get("image_path"), a.get("mask_path")
        if ip not in images:
            im = decode(assets.get(ip))
            images[ip] = im.shape[:2] if im is not None else None
        try:
            reason = check(a, images[ip], assets.get(mp), ocid, stats)
        except (ValueError, TypeError, KeyError, cv2.error):
            reason = "malformed"
        stats["objects"] += 1
        stats[reason] += 1
        if reason == "kept":
            kept.append(a)
            files.update((ip, mp))
        else:
            errors.append([name, i, reason])
    return name, json.dumps(kept), files, errors, stats


def safe(path):
    return isinstance(path, str) and not path.startswith("/") and ".." not in path and "\\" not in path


def build(src, out, source, pool):
    root = source + "_VLG"
    folder = out / root
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(src / (root + ".zip")) as z:
        prefix = root + "/" if root + "/metadata/" in z.NameToInfo else ""
        groups = defaultdict(list)
        for key in z.namelist():
            name = key[len(prefix) :]
            if name.startswith("metadata/") and name.endswith(".json") and safe(name):
                # A stray 0001.png.json in Kinect scene 72 repeats canonical rows.
                if source == "GraspNet" and not re.fullmatch(r"\d{4}\.json", Path(name).name):
                    continue
                shard = name.split("/")[2] if source == "GraspNet" else source
                groups[shard].append(name)
        if not groups:
            raise ValueError(root)
        for shard, names in sorted(groups.items()):
            path = folder / (shard + ".zip")
            report = folder / (shard + ".json")
            if report.exists() and path.exists():
                continue
            counts = Counter(frames=len(names))
            with ZipFile(path.with_suffix(".tmp"), "w") as dest, report.with_suffix(".rejects").open("wb") as audit:
                for start in range(0, len(names), 512):
                    batch = names[start : start + 512]
                    rows = {n: json.loads(z.read(prefix + n)) for n in batch}
                    refs = {
                        n: {
                            a.get(k)
                            for a in items
                            for k in ("image_path", "mask_path")
                            if safe(a.get(k)) and prefix + a[k] in z.NameToInfo
                        }
                        for n, items in rows.items()
                    }
                    assets = {
                        k: z.read(prefix + k)
                        for k in sorted(set().union(*refs.values()), key=lambda k: z.getinfo(prefix + k).header_offset)
                    }
                    jobs = ((n, rows[n], {k: assets[k] for k in refs[n]}, source == "OCID") for n in batch)
                    used = set()
                    for n, data, files, errors, stats in pool.imap(frame, jobs):
                        counts.update(stats)
                        dest.writestr(root + "/" + n, data, ZIP_DEFLATED)
                        for error in errors:
                            audit.write(json.dumps(error) + b"\n")
                        used.update(files)
                    for k in sorted(used):
                        if root + "/" + k not in dest.NameToInfo:
                            dest.writestr(root + "/" + k, assets[k])
            path.with_suffix(".tmp").replace(path)
            report.write_bytes(json.dumps(counts))
            print(shard, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sources", choices=SOURCES, nargs="+", default=SOURCES)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with Pool(args.workers) as pool:
        for source in args.sources:
            build(args.src, args.out, source, pool)
