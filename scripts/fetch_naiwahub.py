import concurrent.futures
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(r"D:\FPGA_PLC_SmartSorting\raw_sources\NaiwaHub_images")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TREE_CACHE = OUT_DIR / "tree_cache.json"


def load_tree():
    if TREE_CACHE.exists():
        return json.loads(TREE_CACHE.read_text("utf-8"))
    url = "https://api.github.com/repos/fisher-byte/NaiwaHub/git/trees/main?recursive=1"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    TREE_CACHE.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    return data


def download_one(rel_path: str):
    out_path = OUT_DIR / rel_path
    if out_path.exists() and out_path.stat().st_size > 100:
        return "skip"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = "/".join(urllib.parse.quote(p) for p in rel_path.split("/"))
    cands = [
        f"https://cdn.jsdelivr.net/gh/fisher-byte/NaiwaHub@main/{encoded}",
        f"https://raw.githubusercontent.com/fisher-byte/NaiwaHub/main/{encoded}",
    ]
    for url in cands:
        for _ in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                if len(data) > 100:
                    out_path.write_bytes(data)
                    return "ok"
            except Exception:
                time.sleep(0.3)
    return "fail"


def main():
    tree = load_tree().get("tree", [])
    files = [
        it["path"]
        for it in tree
        if it.get("type") == "blob"
        and (it["path"].startswith("originals/") or it["path"].startswith("restored/"))
        and it["path"].lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif"))
    ]
    print(f"Total NaiwaHub image/gif files to fetch: {len(files)}", flush=True)
    ok = skip = fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for i, st in enumerate(ex.map(download_one, files), 1):
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                fail += 1
            if i % 250 == 0 or i == len(files):
                print(f"Progress {i}/{len(files)} | ok={ok} skip={skip} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
