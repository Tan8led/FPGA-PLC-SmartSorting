import csv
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
DATASET = ROOT / "dataset"

CLASSES_10 = [
    ("nailong", "Nailong", "lane1_nailong"),
    ("naiwa", "Naiwa", "lane2_frog"),
    ("little_naiwa", "Little Naiwa", "lane2_frog"),
    ("naidan", "Naidan", "lane3_cute"),
    ("naishu", "Naishu", "lane3_cute"),
    ("naidou", "Naidou", "lane3_cute"),
    ("dounai", "Dounai", "lane3_cute"),
    ("niulai", "Niulai", "lane3_cute"),
    ("nai_emblem", "Nai emblem", "lane4_reject_special"),
    ("non_target", "Foreign object", "lane4_reject_special"),
]

GIF_EXPAND_CLASSES = {"naidan", "naishu", "little_naiwa", "niulai"}


def frame_to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def compute_dhash_int(img: Image.Image) -> int:
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def find_raw_path(row):
    src = row["source"]
    orig_ref = row["orig_ref"]
    if src.startswith("fisher-byte/NaiwaHub"):
        return RAW / "NaiwaHub_images" / orig_ref
    if src == "whxoperator/nailongnaiwa":
        return RAW / "nailongnaiwa" / orig_ref
    if src == "shkj250/nailong_dataset":
        return RAW / "shkj250_nailong_dataset" / "data" / orig_ref
    if src == "CristinXie/NaiwaOrNailong-dataset":
        return RAW / "CristinXie_NaiwaOrNailong" / "data" / orig_ref
    return None


def extract_gif_extra_frames(path: Path, max_extra: int = 8):
    frames = []
    if path is None or not path.exists() or path.suffix.lower() not in (".gif", ".webp"):
        return frames
    try:
        with Image.open(path) as im:
            n_frames = getattr(im, "n_frames", 1)
            if n_frames <= 2:
                return frames
            im.seek(0)
            kept = [compute_dhash_int(frame_to_rgb(im))]
            step = max(1, n_frames // (max_extra + 2))
            for idx in range(step, n_frames, step):
                if len(frames) >= max_extra:
                    break
                try:
                    im.seek(idx)
                    rgb = frame_to_rgb(im)
                    dh = compute_dhash_int(rgb)
                    if all(bin(dh ^ prev).count("1") >= 5 for prev in kept):
                        kept.append(dh)
                        frames.append((idx, rgb))
                except Exception:
                    continue
    except Exception:
        pass
    return frames


def main():
    with open(DATASET / "labels.csv", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    # Also export full labels.json & labels.jsonl as requested
    (DATASET / "labels.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(DATASET / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_cls = defaultdict(list)
    for r in all_rows:
        by_cls[r["class_name"]].append(r)

    sdir = DATASET / "splits_10cls"
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026)
    cls_meta = []
    split_records = []
    stats = {}

    for cid, (cname, cn_name, plc_lane) in enumerate(CLASSES_10):
        items = list(by_cls.get(cname, []))
        rng.shuffle(items)
        n = len(items)
        # Ensure at least 2 val and 2 test for small classes (10 -> 6 train / 2 val / 2 test)
        n_test = max(2, int(round(n * 0.15)))
        n_val = max(2, int(round(n * 0.15)))
        n_train = n - n_val - n_test

        split_groups = {
            "train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:],
        }

        st = {"orig_total": n, "train_orig": n_train, "train_gif_extra": 0, "train_total": 0, "val": n_val, "test": n_test}

        for sp in ("train", "val", "test"):
            dst_dir = sdir / sp / cname
            dst_dir.mkdir(parents=True, exist_ok=True)
            for r in split_groups[sp]:
                src_file = DATASET / r["rel_path"]
                dst_file = dst_dir / src_file.name
                shutil.copy2(src_file, dst_file)
                rec = {
                    "sample_id": r["sample_id"],
                    "split": sp,
                    "class_id": cid,
                    "class_name": cname,
                    "cn_name": cn_name,
                    "plc_lane": plc_lane,
                    "is_gif_extra": False,
                    "rel_path": f"splits_10cls/{sp}/{cname}/{dst_file.name}",
                    "source": r["source"],
                }
                split_records.append(rec)
                if sp == "train":
                    st["train_total"] += 1
                    if cname in GIF_EXPAND_CLASSES:
                        raw_p = find_raw_path(r)
                        max_ex = 8 if cname in ("niulai", "little_naiwa") else 5
                        for fidx, frgb in extract_gif_extra_frames(raw_p, max_extra=max_ex):
                            efname = f"{src_file.stem}_gf{fidx:03d}.jpg"
                            epath = dst_dir / efname
                            frgb.save(epath, format="JPEG", quality=92)
                            st["train_gif_extra"] += 1
                            st["train_total"] += 1
                            split_records.append({
                                "sample_id": f"{r['sample_id']}_gf{fidx:03d}",
                                "split": "train",
                                "class_id": cid,
                                "class_name": cname,
                                "cn_name": cn_name,
                                "plc_lane": plc_lane,
                                "is_gif_extra": True,
                                "rel_path": f"splits_10cls/train/{cname}/{efname}",
                                "source": r["source"] + ":gif_frame",
                            })

        stats[cname] = st
        cls_meta.append({
            "class_id": cid,
            "class_name": cname,
            "cn_name": cn_name,
            "plc_lane": plc_lane,
            **st,
        })

    (sdir / "classes_10.json").write_text(json.dumps(cls_meta, ensure_ascii=False, indent=2), "utf-8")
    (sdir / "splits_10cls.json").write_text(json.dumps(split_records, ensure_ascii=False, indent=2), "utf-8")
    with open(sdir / "splits_10cls.jsonl", "w", encoding="utf-8") as f:
        for r in split_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(sdir / "splits_10cls.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(split_records[0].keys()))
        w.writeheader()
        w.writerows(split_records)

    print("=== 10-CLASS DATASET READY (JSON + JSONL + CSV) ===")
    for m in cls_meta:
        print(
            f"  [{m['class_id']}] {m['class_name']:14s} ({m['cn_name']:6s}) -> {m['plc_lane']:20s} | "
            f"train={m['train_total']:4d} (orig={m['train_orig']:4d} + gif={m['train_gif_extra']:3d}) | "
            f"val={m['val']:3d} | test={m['test']:3d}"
        )


if __name__ == "__main__":
    main()
