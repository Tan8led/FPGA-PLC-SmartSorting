"""Verify existing release files and evidence without starting a simulator or rewriting the project."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/multi/validation/parallel"


def json_file(name):
    return json.loads((REPORT / name).read_text("utf8"))


def sources():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for f in (
            "scripts/build_line.py",
            "plc/ST20_symbols.tsv",
            "plc/smart_sorting_st20.awl",
        ):
            (d / f).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / f, d / f)
        subprocess.run([sys.executable, "-B", d / "scripts/build_line.py"], check=True)
        for f in ("plc/line_symbols.tsv", "plc/line_st20.awl"):
            assert (ROOT / f).read_bytes() == (d / f).read_bytes(), f
    syms = [
        s.split("\t")
        for s in (ROOT / "plc/line_symbols.tsv").read_text("utf8").splitlines()
    ]
    assert (
        len(syms) == len(set(x[0] for x in syms)) == len(set(x[1] for x in syms)) == 182
    )
    for f in [
        ROOT / "README.md",
        ROOT / "docs/factory/README.md",
        ROOT / "docs/twin/README.md",
        ROOT / "docs/twin/guide_zh.md",
        ROOT / "docs/twin/design_review.md",
        ROOT / "fpga/parallel/README.md",
        *ROOT.glob("docs/*.md"),
        *ROOT.glob("docs/multi/*.md"),
        *ROOT.glob("plc/*.md"),
    ]:
        for v in re.findall(r"\]\(([^)]+)\)", f.read_text("utf8")):
            if not v.startswith(("http", "#", "mailto")):
                assert (f.parent / unquote(v)).exists(), (f, v)
    x = ROOT / "fpga/vivado/parallel_fast/line_fast.xpr"
    for ref in re.findall(r'<File Path="([^"]+)"', x.read_text("utf8")):
        if ref.startswith("$PPRDIR/"):
            assert (x.parent / ref[8:]).exists(), ref
    assert (ROOT / "plc/line_quality.smart").is_file()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for f in (
            "scripts/build_factory.py",
            "plc/line_symbols.tsv",
            "plc/line_st20.awl",
        ):
            (base / f).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / f, base / f)
        subprocess.run(
            [sys.executable, "-B", base / "scripts/build_factory.py"], check=True
        )
        for i, stem in enumerate(
            [
                "Open PLC1 Sorting",
                "Open PLC2 Fleet",
                "Open PLC3 ASRS",
                "Open PLC4 Shipping",
            ],
            1,
        ):
            assert f"twin\\cell{i}.smart" in (ROOT / (stem + ".bat")).read_text()
            assert (ROOT / f"plc/factory/cell{i}.smart").stat().st_size > 9000
            for ext in ("tsv", "awl"):
                f = f"plc/factory/cell{i}.{ext}"
                assert (base / f).read_bytes() == (ROOT / f).read_bytes(), f
            with Image.open(ROOT / f"docs/factory/cell{i}_compile.jpg") as im:
                assert im.width >= 1280
                im.verify()
        subprocess.run(
            [sys.executable, "-B", base / "scripts/build_factory.py", "--twin"],
            check=True,
        )
        for i in range(1, 7):
            for ext in ("tsv", "awl"):
                f = f"plc/twin/cell{i}.{ext}"
                assert (base / f).read_bytes() == (ROOT / f).read_bytes(), f
            project = (ROOT / f"plc/twin/cell{i}.smart").read_bytes()
            assert project.startswith(b"SH3\x00R02.") and len(project) > 9000
            if i > 4:
                stem = {5: "Open PLC5 Raw Store", 6: "Open PLC6 Feeder"}[i]
                assert f"twin\\cell{i}.smart" in (ROOT / (stem + ".bat")).read_text()
            with Image.open(ROOT / f"docs/twin/cell{i}_compile.jpg") as im:
                assert im.width >= 1280
                im.verify()
    assert "line_fast.xpr" in (ROOT / "Open Vivado.bat").read_text()
    for f in ["Start Smart Factory.bat", "Start Parallel Sorting.bat"]:
        assert "vivado_line.py --workers 6 --profile fast" in (ROOT / f).read_text()
    print(
        "Baseline (182 symbols), four factory AWLs, symbol files, links and launchers OK"
    )


def evidence():
    for name in (
        "quality_drain.png",
        "quality_hold.png",
        "release_line.png",
        "release_swap.png",
        "../../lad/QC_compile.jpg",
        "../../lad/QC_symbols.jpg",
        "../../lad/QC_273.jpg",
    ):
        with Image.open(REPORT / name) as im:
            assert im.width > 1500
            im.verify()
    with (REPORT / "xsim6_937.csv").open() as f:
        a = list(csv.DictReader(f))
    with (REPORT / "xsim6_coils.csv").open(encoding="utf-8-sig") as f:
        b = list(csv.DictReader(f))
    assert len(a) == len(b) == len({i["sample"] for i in a}) == 937
    counts = [0] * 5
    for i, (r, z) in enumerate(zip(a, b), 1):
        assert (
            str(i) == r["id"] == z["id"]
            and r["sample"] == z["sample"]
            and z["state"] == "\u5b8c\u6210"
        )
        assert int(z["expected"]) == int(z["station"]) == int(r["lane"]) + 1
        assert 0 <= float(z["mm"]) - int(z["station"]) * 100 < 3.01
        assert int(r["cycles"]) == 126860
        counts[int(r["lane"])] += 1
    assert counts == json_file("xsim6_summary.json")["completed"]
    assert sum(r["top1"] == r["truth"] for r in a) == 814
    q = json_file("quality_check.json")
    assert (
        q["awl"]
        == hashlib.sha256((ROOT / "plc/line_st20.awl").read_bytes()).hexdigest()
    )
    assert (
        q["decisions"]
        == hashlib.sha256((REPORT / "xsim6_937.csv").read_bytes()).hexdigest()
    )
    assert [r["armed"] for r in q["runs"]] == [False, True]
    assert all(r["confirmed"] == counts and not r["aborted"] for r in q["runs"])
    assert not q["runs"][0]["ids"]
    groups = []
    seq = []
    for i, r in enumerate(a, 1):
        seq = seq + [i] if r["lane"] == "4" else []
        if len(seq) == 3:
            groups.append(seq)
            seq = []
    assert q["runs"][1]["ids"] == groups
    live = json_file("release_live.json")
    assert (
        live["stats"]["workers"] == 6
        and live["stats"]["fired"] == 20
        and live["stats"]["swaps"] > 0
    )
    assert [r["request"] for r in live["frames"]] == list(range(3, 23))
    trial = json_file("quality_live.json")
    rows = trial["parts"]
    first = json_file("quality_first.json")["parts"]
    assert len(first) == len(rows)
    assert all(x[:2] + x[3:] == y[:2] + y[3:] for x, y in zip(first, rows))
    assert len(rows) == sum(trial["stats"]["completed"]) == trial["stats"]["frames"]
    assert trial["stats"]["manual_ack"] and not trial["stats"]["aborted"]
    assert all(
        row[3] == row[4] and row[5] == "\u5b8c\u6210" and "Vivado XSim" in row[2]
        for row in rows
    )
    assert all(row[3] == 5 for row in rows[-3:])
    assert not any(
        all(x[3] == 5 for x in rows[k - 2 : k + 1]) for k in range(2, len(rows) - 1)
    )
    print(
        f"937 unique inputs, 814 correct Top1, {sum(counts)} matching dispatches, {len(groups)} QC holds in PLC-only replay"
    )
    print(f"Live GUI records OK: 20 with swaps, {len(rows)} with QC")


def factory_evidence():
    """Reconcile the exported histories independently of the live plant."""
    base = ROOT / "docs/factory"

    def rows(name):
        with (base / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def get(name):
        return json.loads((base / name).read_text("utf8"))

    live = get("live.json")
    stats = live["stats"]
    assert stats["awl_sha256"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "plc/factory").glob("cell*.awl"))
    }
    parts = rows("parts.csv")
    assert len(parts) == stats["count"] == 48
    assert (
        stats["workers"] == list("123456")
        and stats["retries"] == 1
        and not stats["aborted"]
    )
    by_id = {}
    for part, a in zip(parts, live["arrivals"], strict=True):
        k = int(part["id"])
        assert k == a["id"] == len(by_id) + 1
        assert part["state"] == "\u5b8c\u6210" and part["sample"] == a["path"]
        assert part["source"] == a["source"] and part["source"].startswith(
            "Vivado XSim "
        )
        scores = json.loads(part["scores"])
        assert scores == a["scores"] and len(scores) == 5
        pairs = sorted(enumerate(scores), key=lambda p: -p[1])
        code = pairs[0][0] if pairs[0][1] - pairs[1][1] >= 11500 else 4
        assert (
            code == a["code"] == int(part["expected"]) - 1 == int(part["station"]) - 1
        )
        by_id[k] = code
    ledger = {}
    for event in rows("logistics.csv"):
        assert event["session"] == parts[0]["session"]
        ledger.setdefault(int(event["box"]), []).append(event)
    assert len(ledger) == stats["boxes"]
    delivered = set()
    isolated = 0
    used = set()
    for moves in ledger.values():
        baseline = moves[0]
        lane = int(baseline["lane"]) - 1
        ids = list(map(int, baseline["parts"].split(",")))
        assert len(ids) == len(set(ids)) == int(baseline["qty"]) == 2
        assert used.isdisjoint(ids) and all(by_id[k] == lane for k in ids)
        used.update(ids)
        assert all(
            (m["parts"], m["lane"]) == (baseline["parts"], baseline["lane"])
            for m in moves
        )
        seq = [m["location"] for m in moves]
        assert seq[0].startswith(f"S{lane + 1} ")
        assert all(int(q["ms"]) >= int(p["ms"]) for p, q in zip(moves, moves[1:]))
        if lane == 4:
            isolated += 1
            assert (
                len(moves) == 3
                and seq[-1] == "\u9694\u79bb\u590d\u68c0\u533a"
                and all(m["order_id"] == "0" for m in moves)
            )
        else:
            order = int(moves[-1]["order_id"])
            assert order > 0 and order not in delivered
            delivered.add(order)
            assert (
                seq[-1].startswith("\u5df2\u53d1\u8d27")
                and "\u5806\u579b\u673a · \u5165\u5e93" in seq
                and "\u5806\u579b\u673a · \u51fa\u5e93" in seq
            )
            assert sum(s.startswith("\u88c5\u8f66\u8f93\u9001\u5e26") for s in seq) == 1
    partial = [
        sum(k not in used and code == lane for k, code in by_id.items())
        for lane in range(5)
    ]
    assert (
        partial == stats["partial"]
        and isolated == stats["review"]
        and len(delivered) == stats["shipped"]
    )
    assert stats["commits"] == 2 * isolated + 4 * len(delivered)
    regression = get("control937.json")
    assert (
        sum(regression["completed"]) == regression["cases"] == 937
        and not regression["aborted"]
    )
    assert (
        regression["shipped"] * 4
        + regression["review"] * 3
        + sum(regression["partial"])
        == 937
    )
    stress = get("stress.json")
    assert len(stress) == 3 and all(
        r["review"] + r["shipped"] == r["boxes"] == 60 and r["retries"] == 1
        for r in stress
    )
    for name in ["overview", "dispatch", "storage", "delivered", "history"]:
        with Image.open(base / (name + ".png")) as im:
            assert im.width >= 1600
            im.verify()
    print(
        "Factory: 48 fresh frames / 240 scores, 23 traced boxes, 937 control cases, 180 stress boxes reconciled"
    )


def twin_evidence():
    base = ROOT / "docs/twin"

    def rows(name):
        with (base / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    live = json.loads((base / "live.json").read_text("utf8"))
    s = live["stats"]
    assert s["awl_sha256"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "plc/twin").glob("cell*.awl")
    }
    assert s["workers"] == list("123456") and s["retries"] == 1 and not s["aborted"]
    manifest = ROOT / "dataset/production/images.txt"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == s["manifest"]
    paths = manifest.read_text("utf8").splitlines()
    with (REPORT / "xsim6_937.csv").open(encoding="utf-8-sig") as f:
        allowed = {v["sample"] for v in csv.DictReader(f) if v["truth"] == v["top1"]}
    assert (
        len(paths) == len(allowed) == 814 and {Path(k).stem for k in paths} == allowed
    )
    assert all((ROOT / "dataset" / k).is_file() for k in paths)
    (shift,) = rows("shifts.csv")
    assert (shift["scenario"], shift["raw"], shift["finished"]) == (
        "Single-row AS/RS",
        "28",
        "24",
    )
    parts = rows("parts.csv")
    src = rows("sources.csv")
    boxes = rows("logistics.csv")
    assert all(x["session"] == shift["session"] for x in parts + src + boxes)
    logs = {}
    for x in boxes:
        logs.setdefault(x["box"], []).append(x)
    shots = {x["request"]: x for x in src if x["event"] == "Capture"}
    fed = [x for x in src if x["event"] == "Released"]
    assert len(fed) == len(shots) == len({x["unit"] for x in fed}) == s["count"] == 48
    lanes = {}
    for i, (a, p, r) in enumerate(zip(live["arrivals"], parts, fed, strict=True), 1):
        assert i == a["id"] == int(p["id"]) == int(r["part"]) == int(r["request"])
        shot = shots[r["request"]]
        assert r["unit"] == shot["unit"] and r["raw"] == shot["raw"]
        assert r["unit"] in logs[r["raw"]][0]["parts"].split(",")
        assert int(shot["ms"]) <= int(r["ms"]) <= int(p["finish_ms"])
        assert (
            a["path"] == p["sample"] == r["path"] == shot["path"] and a["path"] in paths
        )
        assert p["source"] == a["source"] and p["source"].startswith("Vivado XSim ")
        scores = json.loads(p["scores"])
        assert scores == a["scores"] and len(scores) == 5 and p["state"] == "Completed"
        top, second = sorted(scores, reverse=True)[:2]
        assert top - second == int(p["margin"]) and scores.index(top) == int(p["top1"])
        code = scores.index(top) if top - second >= 11500 else 4
        assert code == a["code"] == int(p["expected"]) - 1 == int(p["station"]) - 1
        lanes[p["id"]] = code + 1
    assert [list(lanes.values()).count(k) for k in range(1, 6)] == s["completed"]
    used = set()
    stock = sent = review = opening = raw = returned = 0
    supplied = set()
    shipments = {}
    for moves in logs.values():
        m = moves[0]
        loc = [x["location"] for x in moves]
        assert all(
            x["lane"] == m["lane"] and x["parts"] == m["parts"] and x["qty"] == m["qty"]
            for x in moves
        )
        assert all(int(x["ms"]) <= int(y["ms"]) for x, y in zip(moves, moves[1:]))
        lane = int(m["lane"])
        if lane == 0:
            raw += 1
            if loc[0].startswith("Receiving dock"):
                supplied.add(loc[0])
                assert "Raw Stacker crane · Putaway" in loc
            if loc[-1] == "Empty tote return":
                assert "Raw Stacker crane · Retrieval" in loc and "Feeder · Discharge to hopper" in loc
                returned += 1
            continue
        if loc[0].startswith("Opening finished goods"):
            opening += 1
            assert not m["parts"]
        else:
            ids = m["parts"].split(",")
            assert len(ids) == len(set(ids)) == int(m["qty"]) == 2
            assert used.isdisjoint(ids) and all(lanes[i] == lane for i in ids)
            used.update(ids)
            if lane == 5:
                assert loc[-1] == "Quarantine" and all(
                    x["order_id"] == "0" for x in moves
                )
                review += 1
                continue
            assert "Stacker crane · Putaway" in loc
        if loc[-1].startswith("Shipped"):
            sent += 1
            shipments[loc[-1]] = shipments.get(loc[-1], 0) + 1
            assert (
                "Stacker crane · Retrieval" in loc
                and sum(q.startswith("Loading conveyor") for q in loc) == 1
            )
        else:
            assert "Slot" in loc[-1]
            stock += 1
    assert [
        sum(i not in used and n == k for i, n in lanes.items()) for k in range(1, 6)
    ] == s["partial"]
    assert raw > int(shift["raw"]) and raw - returned == s["raw"] <= 40
    assert len(supplied) == s["supply"] > 0
    assert returned * 12 == len(fed) + s["hopper"]
    assert all(v == 6 for v in shipments.values()) and len(shipments) == s["shipped"]
    for m in boxes:
        for slot in re.findall(r"Slot (\d+)", m["location"]):
            assert 1 <= int(slot) <= 40
    assert opening == int(shift["finished"]) == s["opening"]
    assert (stock, sent, review) == (s["stock"], s["shipped_boxes"], s["review"])
    assert (
        stock + sent + review == s["boxes"] and sent == 6 * s["shipped"] and sent >= 6
    )
    cases = json.loads((base / "control.json").read_text("utf8"))
    assert [x["parts"] for x in cases] == [937, 120]
    assert all(x["retries"] == 1 and x["shipped"] % 6 == 0 for x in cases)
    assert all(x["supply"] > 0 and x["scenario"] == "Single-row AS/RS" for x in cases) and [
        x["cars"] for x in cases
    ] == [5, 1]
    print(
        f"Twin: 6 AWLs, {len(fed)} source-to-lane checks, {stock} in stock, {sent} shipped, {review} isolated, {sum(x['parts'] for x in cases)} control cases"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    sources()
    evidence()
    factory_evidence()
    twin_evidence()
