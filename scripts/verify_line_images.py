"""Re-read original image files with the HMI preprocessor. No inference fallback in HMI."""

from pathlib import Path
import csv
import json
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "hmi"))
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference  # noqa: E402


def main():
    md = root / "model/cnn5_int8"
    with np.load(md / "integer_model.npz") as data:
        model = dict(data)
    with (root / "docs/validation/routing_937.csv").open(encoding="utf-8-sig") as f:
        archive = {r["sample_id"]: r for r in csv.DictReader(f)}
    manifest = [
        r
        for r in json.loads((md / "splits_5cls.json").read_text("utf8"))
        if r["split"] == "test"
    ]
    assert (
        len(archive) == len(manifest) == len({r["sample_id"] for r in manifest}) == 937
    )
    mismatch = []
    correct = 0
    for r in manifest:
        _, _, px = preprocess_rgb565(root / "dataset" / r["rel_path"])
        result = run_fpga_int8_inference(px, model)
        ref = archive[r["sample_id"]]
        correct += int(r["class_id"] == result["raw_top1"])
        values = [
            r["class_id"],
            result["raw_top1"],
            result["margin"],
            int(result["low_conf_reject"]),
            result["plc_code"],
        ]
        expected = [
            int(ref[k])
            for k in ("truth", "cnn_top1", "margin", "low_margin_review", "rtl_code")
        ]
        if values != expected:
            mismatch.append((r["sample_id"], values, expected))
    print(
        "Actual files",
        len(manifest),
        "top-1 correct",
        correct,
        "vs archived pipeline mismatches",
        len(mismatch),
    )
    assert not mismatch, mismatch[:4]


if __name__ == "__main__":
    main()
