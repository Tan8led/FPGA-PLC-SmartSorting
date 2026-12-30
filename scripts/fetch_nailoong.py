import concurrent.futures
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(r"D:\FPGA_PLC_SmartSorting\raw_sources\NaiLoong\data")
OUT_DIR = Path(r"D:\FPGA_PLC_SmartSorting\raw_sources\NaiLoong_images")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def url_candidates(raw_ref: str):
    clean = raw_ref.strip().split("?")[0].split("#")[0]
    m = re.match(r"^([A-Za-z0-9-]+)\/([0-9a-f]{40})\/(.+)$", clean, re.I)
    if m:
        owner, commit, path = m.group(1).lower(), m.group(2).lower(), m.group(3)
        encoded = "/".join(urllib.parse.quote(p) for p in path.split("/"))
        return [
            f"https://cdn.jsdelivr.net/gh/{owner}/NaiLoong@{commit}/{encoded}",
            f"https://raw.githubusercontent.com/{owner}/NaiLoong/{commit}/{encoded}",
        ]
    if clean.startswith("http://") or clean.startswith("https://"):
        return [clean]
    return []


def collect_tasks():
    tasks = []
    manifest = json.loads((DATA_DIR / "manifest.json").read_text("utf-8"))
    for cat in manifest:
        cat_id = cat["id"]
        for sub in cat.get("subcategories", []):
            sub_id = sub["id"]
            fp = DATA_DIR / sub["file"]
            if not fp.exists():
                continue
            items = json.loads(fp.read_text("utf-8"))
            for idx, it in enumerate(items):
                ref = it.get("url", "")
                cands = url_candidates(ref)
                if not cands:
                    continue
                ext = Path(ref.split("?")[0]).suffix.lower()
                if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
                    ext = ".jpg"
                out_sub = OUT_DIR / cat_id / sub_id
                out_sub.mkdir(parents=True, exist_ok=True)
                out_path = out_sub / f"{cat_id}_{sub_id}_{idx:04d}{ext}"
                tasks.append({
                    "cat_id": cat_id,
                    "sub_id": sub_id,
                    "title": it.get("title", ""),
                    "ref": ref,
                    "cands": cands,
                    "out_path": out_path,
                })
    return tasks


def download_one(task):
    out_path: Path = task["out_path"]
    if out_path.exists() and out_path.stat().st_size > 100:
        return ("skip", task)
    for url in task["cands"]:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                if len(data) > 100:
                    out_path.write_bytes(data)
                    return ("ok", task)
            except Exception:
                time.sleep(0.3)
    return ("fail", task)


def main():
    tasks = collect_tasks()
    print(f"Total NaiLoong indexed media items: {len(tasks)}", flush=True)
    # Save metadata index
    meta_path = OUT_DIR / "index_meta.json"
    meta_records = [
        {
            "cat_id": t["cat_id"],
            "sub_id": t["sub_id"],
            "title": t["title"],
            "ref": t["ref"],
            "file": str(t["out_path"].relative_to(OUT_DIR)),
        }
        for t in tasks
    ]
    meta_path.write_text(json.dumps(meta_records, ensure_ascii=False, indent=2), "utf-8")

    ok = skip = fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, (status, _) in enumerate(ex.map(download_one, tasks), 1):
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
            if i % 200 == 0 or i == len(tasks):
                print(f"Progress {i}/{len(tasks)} | ok={ok} skip={skip} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
