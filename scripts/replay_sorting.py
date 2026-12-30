"""Python features -> real FC/bridge RTL -> offline AWL. Save the checked per-item trace under docs/validation."""

import csv, tempfile, subprocess, sys, re, json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root / "hmi")]
from run_fpga_sim_and_plot import extract_conv4_features
from plc_st20_engine import SiemensST20Engine
from fpga_inputs import SimulatedSource

tools = root / "tools/iverilog/bin"
rtl = root / "fpga/rtl"
model = dict(np.load(root / "model/cnn5_int8/integer_model.npz"))
cache = np.load(root / "dataset/splits_10cls/cached_56x56_rgb565.npz")
data = cache["test_px16"][np.isin(cache["test_y"], [0, 1, 3, 4, 9])]
assert len(data) == 937
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    feat, scores = map(
        np.stack,
        zip(*(extract_conv4_features(px.reshape(56, 56), model) for px in data)),
    )
    top = scores.argmax(axis=1)
    margin = np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2]
    reject = (margin < 11500) & (top != 4)
    code = np.where(reject, 4, top)
    for file, values in [
        ("conv4_feats", feat),
        ("exp_scores", scores.astype("uint32")),
        ("exp_plc", code),
        ("exp_rej", reject.astype(int)),
    ]:
        np.savetxt(d / f"golden_{file}.mem", values.ravel(), fmt="%x")
    src = (root / "fpga/tb/tb_fpga_sorting_system.v").read_text()
    src = (
        "\n".join(s for s in src.splitlines() if "$dump" not in s)
        .replace("NUM_CASES = 6", "NUM_CASES = 937")
        .replace("reg [2:0] cur_case;", "integer cur_case;")
        .replace("cur_case = c[2:0];", "cur_case = c;")
        .replace("#2_000_000", "#30_000_000")
        .replace("D:/FPGA_PLC_SmartSorting/fpga/sim/", d.as_posix() + "/")
    )
    (d / "tb.v").write_text(src)
    out = d / "test.vvp"
    subprocess.run(
        [
            tools / "iverilog.exe",
            "-g2012",
            "-s",
            "tb_fpga_sorting_system",
            "-o",
            out,
            d / "tb.v",
            rtl / "npu_fc_5cls.v",
            rtl / "fpga_sorting_top.v",
            rtl / "fpga_plc_bridge.v",
        ],
        check=True,
    )
    r = subprocess.run(
        [tools / "vvp.exe", out],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    records = re.findall(
        r"Case (\d+) \| raw_top1=(\d+) \| margin=(\d+) \| plc_code=(\d+) \| low_conf_reject=(\d+) \| plc_valid=(\d+)",
        r.stdout,
    )
    assert len(records) == 937 and "[FAIL]" not in r.stdout
    inverted = re.findall(r"Inverse (\d+) = (\d+)", r.stdout)
    assert len(inverted) == 937
    p = SiemensST20Engine()
    source = SimulatedSource(p)

    def pulse(k):
        p.I[k] = True
        source.tick(0)
        p.I[k] = False
        source.tick(0)

    for _ in range(100):
        source.tick()
    pulse("I0.0")
    totals = np.zeros(5, dtype=int)
    resets = 0
    raw_rows = [
        row
        for row in json.loads(
            (root / "dataset/splits_10cls/splits_10cls.json").read_text("utf8")
        )
        if row["split"] == "test"
    ]
    assert np.array_equal(cache["test_y"], [r["class_id"] for r in raw_rows])
    selected = [r for r in raw_rows if r["class_id"] in [0, 1, 3, 4, 9]]
    rows = [
        row
        for row in json.loads(
            (root / "model/cnn5_int8/splits_5cls.json").read_text("utf8")
        )
        if row["split"] == "test"
    ]
    assert [r["sample_id"] for r in rows] == [r["sample_id"] for r in selected]
    labels = np.array([r["class_id"] for r in rows])
    assert labels.tolist() == [[0, 1, 3, 4, 9].index(r["class_id"]) for r in selected]
    trace = []
    assert len(labels) == len(records)
    print("PASS 937 FC + bridge simulations; 4685 INT32 scores")
    for i, rec in enumerate(records):
        index, raw, delta, c, low, valid = map(int, rec)
        assert (index, raw, delta, c, low, valid) == (
            i,
            top[i],
            margin[i],
            code[i],
            reject[i],
            1,
        )
        before = [k.cv for k in p.C]
        idx, inv = map(int, inverted[i])
        assert idx == i and inv == (7 ^ c)
        assert source.feed(c, 60, inverse=inv)
        source.tick(0)
        strokes = []
        for t in range(20, 6040, 20):
            source.tick()
            if t < 480:
                assert p.VB10 == 255 and not p.M["M0.7"]
            if t == 480:
                assert p.VB10 == c and p.M["M0.7"]
            for k in range(5):
                if p.Q[f"Q0.{k + 1}"]:
                    strokes.append((t, k))
                assert p.Q[f"Q0.{k + 1}"] == (
                    c == k and 1000 * (c + 1) <= t < 1000 * (c + 1) + 500
                ), (i, t, k)
        assert len(strokes) == 25
        trace.append(
            [
                rows[i]["sample_id"],
                labels[i],
                raw,
                delta,
                low,
                c,
                f"Q0.{strokes[0][1] + 1}",
                strokes[0][0],
                len(strokes) * 20,
                int(p.Q["Q0.7"]),
                int(raw != labels[i]),
                int(c < 4 and c != labels[i]),
                inv,
            ]
        )
        before[c] += 1
        assert [k.cv for k in p.C] == before
        totals[c] += 1
        if p.Q["Q0.7"]:
            assert p.M["M0.4"] and p.C[c].q
            for _ in range(110):
                source.tick()
                if p.T40.q and p.hb_ok.q:
                    break
            assert p.T40.q and p.hb_ok.q, (i, "missing purge or heartbeat")
            pulse("I0.3")
            assert not p.Q["Q0.7"], (i, "reset failed")
            pulse("I0.0")
            resets += 1
        assert p.M["M0.0"] and not p.M["M0.1"], (i, p.M, p.I)
    print(
        "PASS 937 results to offline AWL, 20ms step, RTL data + inverse, 160/100/160 ms, default PV=50/10"
    )
    print(
        "Q0.1..5 totals",
        totals.tolist(),
        "full-bin resets",
        resets,
        "remaining counts",
        [k.cv for k in p.C],
    )
    print("CNN correct", int((top == labels).sum()))
    print("routing confusion rows truth columns Q0.1..Q0.5")
    mat = np.zeros((5, 5), dtype=int)
    np.add.at(mat, (labels, code), 1)
    print(mat)
    print(
        "Normal to review: direct CNN class 4 / policy on correct Top1 / policy on incorrect Top1",
        int(((labels < 4) & (top == 4)).sum()),
        int(((labels < 4) & reject & (top == labels)).sum()),
        int(((labels < 4) & reject & (top != labels)).sum()),
    )
    print("Incorrectly accepted products:", int(((code < 4) & (code != labels)).sum()))
    assert np.all(code[code < 4] == top[code < 4])
    target = root / "docs/validation/routing_937.csv"
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sample_id",
                "truth",
                "cnn_top1",
                "margin",
                "low_margin_review",
                "rtl_code",
                "observed_coil",
                "start_ms",
                "duration_ms",
                "bin_full",
                "cnn_error",
                "wrong_product_lane",
                "rtl_inverse",
            ]
        )
        w.writerows(trace)
    print(
        "PASS trace: verified sample IDs, labels, output coil, start time, duration and counts for",
        len(trace),
        "items",
    )
