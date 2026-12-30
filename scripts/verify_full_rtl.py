"""Run a self-checking simulation for each of the six RGB565 golden frames."""

from pathlib import Path
import subprocess
import json
import tempfile
import concurrent.futures

root = Path(__file__).resolve().parents[1]
bin_dir = root / "tools/iverilog/bin"
rtl = root / "fpga/rtl"
gold = root / "model/cnn5_int8/golden_vectors"
output = root / "fpga/sim/full"
output.mkdir(exist_ok=True)
cases = json.loads((gold / "golden_manifest.json").read_text("utf8"))
assert len(cases) == 6
for rom in (root / "model/cnn5_int8/mem").glob("*.mem"):
    assert rom.read_bytes() == (rtl / "npu_full/mem" / rom.name).read_bytes(), rom
with tempfile.TemporaryDirectory() as td:
    vvp = Path(td) / "full.vvp"
    subprocess.run(
        [
            bin_dir / "iverilog.exe",
            "-g2012",
            "-s",
            "tb_rgb565_sorting",
            "-o",
            vvp,
            *sorted((rtl / "npu_full").glob("*.sv")),
            rtl / "fpga_plc_bridge.v",
            root / "fpga/tb/tb_rgb565_sorting.sv",
        ],
        check=True,
    )

    def run(item):
        name = item["sample_id"]
        expected = Path(td) / (name + ".mem")
        expected.write_text(
            "".join(f"{n & 0xFFFFFFFF:08x}\n" for n in item["expected_scores"])
        )
        args = [
            bin_dir / "vvp.exe",
            vvp,
            "+FRAME=" + (gold / item["frame_mem"]).as_posix(),
            "+SCORES=" + expected.as_posix(),
            f"+LANE={item['expected_plc_code']}",
            f"+REJECT={int(item['low_conf_rejected'])}",
            f"+TOP={item['expected_pred']}",
            f"+MARGIN={item['expected_margin']}",
        ]
        result = subprocess.run(
            args, cwd=rtl / "npu_full/mem", text=True, capture_output=True, timeout=2100
        )
        msg = name + "\n" + result.stdout + result.stderr
        (output / (name + ".txt")).write_text(msg, "utf8")
        print(msg, flush=True)
        result.check_returncode()
        assert "PASS RGB565" in msg and "ERROR:" not in msg
        return msg

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        logs = list(pool.map(run, cases))
    (output / "results.txt").write_text(
        "\n".join(logs) + "6/6 frames, 30/30 scores, 6/6 decisions PASS\n", "utf8"
    )
