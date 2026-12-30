import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_sources"
OUT = ROOT / "dataset"

CLASS_INFO = {
    "nailong": "Nailong",
    "naiwa": "Naiwa",
    "naidan": "Naidan",
    "naishu": "Naishu",
    "naidou": "Naidou",
    "little_naiwa": "Little Naiwa",
    "niulai": "Niulai",
    "dounai": "Dounai",
    "feidudu": "Feidudu",
    "naigou": "Naigou",
    "naiji": "Naiji",
    "naiyu": "Naiyu",
    "naicha": "Naicha",
    "naimao": "Naimao",
    "naishi": "Naishi",
    "naitu": "Naitu",
    "nai_emblem": "Nai emblem",
    "non_target": "Foreign object (negative sample)",
    "others_unclassified": "Other characters",
}

NAIWAHUB_MAP = {
    "nailong": "nailong",
    "nai-wa": "naiwa",
    "nai-dan": "naidan",
    "nai-shu": "naishu",
    "nai-dou": "naidou",
    "little-naiwa": "little_naiwa",
    "niu-lai": "niulai",
    "dou-nai": "dounai",
    "feidudu": "feidudu",
    "nai-gou": "naigou",
    "nai-ji": "naiji",
    "nai-yu": "naiyu",
    "nai-cha": "naicha",
    "nai-mao": "naimao",
    "nai-shi": "naishi",
    "nai-tu": "naitu",
    "unclassified": "others_unclassified",
}

# Match the original file names before applying English display labels.
TITLE_KEYWORD_MAP = json.loads(Path(__file__).with_name("source_keywords.json").read_text("utf8"))

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
GIF_MULTI_CLASSES = {"naidan", "naishu", "little_naiwa", "niulai", "naigou"}


def frame_to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def to_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.seek(0)
        return frame_to_rgb(im)


def extract_gif_extra_frames(path: Path, max_extra: int = 5):
    """Extract up to max_extra distinct non-first frames from an animated GIF/WebP."""
    frames = []
    if path.suffix.lower() not in (".gif", ".webp"):
        return frames
    try:
        with Image.open(path) as im:
            n_frames = getattr(im, "n_frames", 1)
            if n_frames <= 2:
                return frames
            im.seek(0)
            first_dh = compute_dhash_int(frame_to_rgb(im))
            kept_dhashes = [first_dh]
            # Sample evenly across the animation excluding frame 0
            step = max(1, n_frames // (max_extra + 2))
            indices = list(range(step, n_frames, step))
            for idx in indices:
                if len(frames) >= max_extra:
                    break
                try:
                    im.seek(idx)
                    rgb = frame_to_rgb(im)
                    dh_int = compute_dhash_int(rgb)
                    # Require meaningful visual difference (Hamming distance >= 6 bits)
                    if all(bin(dh_int ^ prev).count("1") >= 6 for prev in kept_dhashes):
                        kept_dhashes.append(dh_int)
                        frames.append((idx, rgb, f"{dh_int:016x}"))
                except Exception:
                    continue
    except Exception:
        pass
    return frames


def compute_dhash_int(img: Image.Image) -> int:
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def compute_dhash(img: Image.Image) -> str:
    return f"{compute_dhash_int(img):016x}"


def gather_candidates():
    cands = []

    # 1. whxoperator/nailongnaiwa (priority 1)
    nn_root = RAW / "nailongnaiwa"
    if nn_root.exists():
        for folder, cls in [
            ("nailong_naiwa_10_demo/nailong", "nailong"),
            ("nailong_naiwa_balanced_experiment/nailong", "nailong"),
            ("nailong_naiwa_splits/train/nailong", "nailong"),
            ("nailong_naiwa_splits/test/nailong", "nailong"),
            ("nailong_naiwa_splits/generalization/nailong", "nailong"),
            ("nailong_naiwa_10_demo/naiwa", "naiwa"),
            ("nailong_naiwa_balanced_experiment/naiwa", "naiwa"),
            ("nailong_naiwa_splits/train/naiwa", "naiwa"),
            ("nailong_naiwa_splits/test/naiwa", "naiwa"),
            ("nailong_naiwa_splits/generalization/naiwa", "naiwa"),
        ]:
            d = nn_root / folder
            if not d.exists():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    cands.append({
                        "path": p,
                        "cls": cls,
                        "source": "whxoperator/nailongnaiwa",
                        "priority": 1,
                        "orig_ref": str(p.relative_to(nn_root)),
                    })

    # 2. shkj250/nailong_dataset (priority 1.5 - extra nailong, naiwa, non_target)
    shkj_root = RAW / "shkj250_nailong_dataset" / "data"
    if shkj_root.exists():
        for sp in ("train", "val", "test"):
            for sub_name, cls in [("nailong", "nailong"), ("naiwa", "naiwa"), ("other", "non_target")]:
                d = shkj_root / sp / sub_name
                if not d.exists():
                    continue
                for p in sorted(d.iterdir()):
                    if p.is_file() and p.suffix.lower() in VALID_EXTS:
                        cands.append({
                            "path": p,
                            "cls": cls,
                            "source": "shkj250/nailong_dataset",
                            "priority": 2,
                            "orig_ref": str(p.relative_to(shkj_root)),
                        })

    # 3. CristinXie/NaiwaOrNailong-dataset (priority 2)
    cx_root = RAW / "CristinXie_NaiwaOrNailong" / "data"
    if cx_root.exists():
        for sp in ("train", "val", "test"):
            for sub_name, cls in [("nailong", "nailong"), ("naiwa", "naiwa")]:
                d = cx_root / sp / sub_name
                if not d.exists():
                    continue
                for p in sorted(d.iterdir()):
                    if p.is_file() and p.suffix.lower() in VALID_EXTS:
                        cands.append({
                            "path": p,
                            "cls": cls,
                            "source": "CristinXie/NaiwaOrNailong-dataset",
                            "priority": 3,
                            "orig_ref": str(p.relative_to(cx_root)),
                        })

    # 4. fisher-byte/NaiwaHub (originals prio 4, restored prio 5)
    nh_root = RAW / "NaiwaHub_images"
    if nh_root.exists():
        for tier, prio in [("originals", 4), ("restored", 5)]:
            tdir = nh_root / tier
            if not tdir.exists():
                continue
            for sub in sorted(tdir.iterdir()):
                if not sub.is_dir():
                    continue
                cls = NAIWAHUB_MAP.get(sub.name, "others_unclassified")
                for p in sorted(sub.iterdir()):
                    if p.is_file() and p.suffix.lower() in VALID_EXTS:
                        cands.append({
                            "path": p,
                            "cls": cls,
                            "source": f"fisher-byte/NaiwaHub:{tier}",
                            "priority": prio,
                            "orig_ref": str(p.relative_to(nh_root)),
                        })

    # 5. lin-alg/NaiLoong (priority 6)
    nl_root = RAW / "NaiLoong_images"
    meta_file = nl_root / "index_meta.json"
    if meta_file.exists():
        metas = json.loads(meta_file.read_text("utf-8"))
        for m in metas:
            p = nl_root / m["file"]
            if not p.exists() or p.stat().st_size <= 100:
                continue
            cat_id = m["cat_id"]
            title = m.get("title", "")
            if cat_id == "naiwa":
                cls = "naiwa"
            elif cat_id == "naidan":
                cls = "naidan"
            elif cat_id == "nai-emblem":
                cls = "nai_emblem"
            else:
                cls = "others_unclassified"
                for kw, mapped in TITLE_KEYWORD_MAP:
                    if kw in title:
                        cls = mapped
                        break
            cands.append({
                "path": p,
                "cls": cls,
                "source": "lin-alg/NaiLoong",
                "priority": 6,
                "orig_ref": f"{m['cat_id']}/{m['sub_id']}:{title}",
            })

    cands.sort(key=lambda x: (1 if x["cls"] == "others_unclassified" else 0, x["priority"], x["orig_ref"]))
    return cands


def main():
    cands = gather_candidates()
    print(f"Total raw candidate files discovered: {len(cands)}", flush=True)

    all_dir = OUT / "all_by_class"
    if all_dir.exists():
        shutil.rmtree(all_dir)
    all_dir.mkdir(parents=True, exist_ok=True)

    seen_sha = set()
    seen_dhash = set()
    cls_counters = Counter()
    source_counters = Counter()
    dup_count = 0
    bad_count = 0
    records = []

    for c in cands:
        p: Path = c["path"]
        try:
            raw_bytes = p.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if sha in seen_sha:
                dup_count += 1
                continue
            img = to_rgb_image(p)
            w, h = img.size
            if w < 16 or h < 16:
                bad_count += 1
                continue
            dh = compute_dhash(img)
            if dh in seen_dhash:
                dup_count += 1
                continue
            seen_sha.add(sha)
            seen_dhash.add(dh)

            cls = c["cls"]
            cls_counters[cls] += 1
            source_counters[c["source"]] += 1
            idx = cls_counters[cls]

            cls_dir = all_dir / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{cls}_{idx:04d}.jpg"
            out_path = cls_dir / fname
            img.save(out_path, format="JPEG", quality=92)

            records.append({
                "sample_id": f"{cls}_{idx:04d}",
                "rel_path": f"all_by_class/{cls}/{fname}",
                "class_name": cls,
                "cn_name": CLASS_INFO.get(cls, cls),
                "source": c["source"],
                "orig_ref": c["orig_ref"],
                "raw_path": str(p),
                "width": w,
                "height": h,
                "sha256": sha[:16],
                "dhash": dh,
            })
        except Exception:
            bad_count += 1

    ordered_classes = sorted(
        cls_counters.keys(),
        key=lambda k: (1 if k == "others_unclassified" else 0, -cls_counters[k], k),
    )
    cls_to_id = {c: i for i, c in enumerate(ordered_classes)}
    for r in records:
        r["class_id"] = cls_to_id[r["class_name"]]

    classes_json = [
        {
            "class_id": cls_to_id[c],
            "class_name": c,
            "cn_name": CLASS_INFO.get(c, c),
            "count": cls_counters[c],
        }
        for c in ordered_classes
    ]
    (OUT / "classes.json").write_text(json.dumps(classes_json, ensure_ascii=False, indent=2), "utf-8")

    fieldnames = ["sample_id", "class_id", "class_name", "cn_name", "rel_path", "source", "width", "height", "sha256", "dhash", "orig_ref"]
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fieldnames})

    # Build Core-4 (nailong, naiwa, naidan, naishu) AND Core-5 (+ non_target) splits
    # Split FIRST by unique original file (group-level), THEN expand train GIFs ONLY into train!
    core5 = ["nailong", "naiwa", "naidan", "naishu", "non_target"]
    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["class_name"]].append(r)

    rng = random.Random(42)
    split_assignments = {}
    for cname in core5:
        items = list(by_cls.get(cname, []))
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        n_train = n - n_val - n_test
        split_assignments[cname] = {
            "train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:],
        }

    # Build splits_core4 (4 pure Nai family classes) and splits_core5 (+ non_target reject class)
    gif_extra_counts = Counter()
    all_split_stats = {}

    for split_name, cls_list in [("splits_core4", core5[:4]), ("splits_core5", core5)]:
        sdir = OUT / split_name
        if sdir.exists():
            shutil.rmtree(sdir)
        stats = {}
        rows = []
        for cid, cname in enumerate(cls_list):
            stats[cname] = {"train_orig": 0, "train_gif_extra": 0, "train_total": 0, "val": 0, "test": 0}
            for sp in ("train", "val", "test"):
                dst_dir = sdir / sp / cname
                dst_dir.mkdir(parents=True, exist_ok=True)
                for r in split_assignments[cname][sp]:
                    src_file = OUT / r["rel_path"]
                    dst_file = dst_dir / src_file.name
                    shutil.copy2(src_file, dst_file)
                    rows.append({
                        "split": sp,
                        "label_id": cid,
                        "class_name": cname,
                        "cn_name": CLASS_INFO[cname],
                        "is_gif_extra": 0,
                        "rel_path": f"{split_name}/{sp}/{cname}/{dst_file.name}",
                        "source": r["source"],
                    })
                    if sp == "train":
                        stats[cname]["train_orig"] += 1
                        stats[cname]["train_total"] += 1
                        # Extract extra distinct poses ONLY for training split of smaller GIF classes
                        if cname in GIF_MULTI_CLASSES:
                            raw_p = Path(r["raw_path"])
                            extras = extract_gif_extra_frames(raw_p, max_extra=5)
                            for fidx, frgb, fdh in extras:
                                efname = f"{src_file.stem}_gf{fidx:03d}.jpg"
                                epath = dst_dir / efname
                                frgb.save(epath, format="JPEG", quality=92)
                                stats[cname]["train_gif_extra"] += 1
                                stats[cname]["train_total"] += 1
                                if split_name == "splits_core4":
                                    gif_extra_counts[cname] += 1
                                rows.append({
                                    "split": "train",
                                    "label_id": cid,
                                    "class_name": cname,
                                    "cn_name": CLASS_INFO[cname],
                                    "is_gif_extra": 1,
                                    "rel_path": f"{split_name}/train/{cname}/{efname}",
                                    "source": r["source"] + ":gif_frame",
                                })
                    else:
                        stats[cname][sp] += 1

        with open(OUT / f"{split_name}_labels.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["split", "label_id", "class_name", "cn_name", "is_gif_extra", "rel_path", "source"])
            writer.writeheader()
            writer.writerows(rows)
        all_split_stats[split_name] = stats

    summary = {
        "total_candidates": len(cands),
        "total_unique_saved": len(records),
        "duplicates_removed": dup_count,
        "corrupt_or_too_small_skipped": bad_count,
        "by_source": dict(source_counters),
        "by_class": classes_json,
        "gif_extra_frames_added_to_train": dict(gif_extra_counts),
        "splits": all_split_stats,
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")

    print("\n=== DATASET REBUILD COMPLETE ===")
    print(f"Unique saved: {len(records)} | Duplicates removed: {dup_count} | Bad skipped: {bad_count}")
    print("By source:", dict(source_counters))
    print("By class:")
    for item in classes_json:
        print(f"  [{item['class_id']:02d}] {item['class_name']:20s} ({item['cn_name']}): {item['count']}")
    print("GIF extra frames added (train-only):", dict(gif_extra_counts))
    print("Core-4 splits:", json.dumps(all_split_stats["splits_core4"], ensure_ascii=False))
    print("Core-5 splits:", json.dumps(all_split_stats["splits_core5"], ensure_ascii=False))


if __name__ == "__main__":
    main()
