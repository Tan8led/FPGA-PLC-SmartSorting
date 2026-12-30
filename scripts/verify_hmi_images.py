"""Compare HMI decoding of the 937 original files to cached inputs and the RTL replay."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
import smart_sorting_hmi as hmi


def main():
    model, _, _ = hmi.load_fpga_int8_model()
    split = ROOT / "model/cnn5_int8/splits_5cls.json"
    rows = [r for r in json.loads(split.read_text("utf8")) if r["split"] == "test"]
    with (ROOT / "docs/validation/routing_937.csv").open(encoding="utf-8-sig") as stream:
        log = list(csv.DictReader(stream))
    with np.load(ROOT / "dataset/splits_10cls/cached_56x56_rgb565.npz") as data:
        images = data["test_px16"][np.isin(data["test_y"], [0, 1, 3, 4, 9])].reshape(-1, 56, 56)
    assert len(rows) == len(log) == len(images) == 937
    for row, ref, pix in zip(rows, log, images):
        sample = row["sample_id"]
        assert sample == ref["sample_id"] and row["class_id"] == int(ref["truth"]), sample
        _, _, frame = hmi.preprocess_rgb565(ROOT / "dataset" / row["rel_path"])
        assert np.array_equal(pix, frame), sample
        y = hmi.run_fpga_int8_inference(frame, model)
        for key, col in (("raw_top1", "cnn_top1"), ("margin", "margin"), ("plc_code", "rtl_code")):
            assert y[key] == int(ref[col]), (sample, key)
        assert (y["plc_code"] ^ 7) == int(ref["rtl_inverse"]), sample
    print("PASS 937 original files: sample, label, RGB565 pixels, Top1, margin, code and inverse")


if __name__ == "__main__":
    main()
