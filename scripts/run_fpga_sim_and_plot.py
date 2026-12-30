import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model" / "cnn5_int8"
FPGA_DIR = ROOT / "fpga"
SIM_DIR = FPGA_DIR / "sim"
SIM_DIR.mkdir(parents=True, exist_ok=True)
IVERILOG = ROOT / "tools" / "iverilog" / "bin" / "iverilog.exe"
VVP = ROOT / "tools" / "iverilog" / "bin" / "vvp.exe"


def rgb565_to_ch7(pixels: np.ndarray) -> np.ndarray:
    r = (pixels >> 11) & 31
    g = (pixels >> 5) & 63
    b = pixels & 31
    return np.stack([(r << 2) | (r >> 3), (g << 1) | (g >> 5), (b << 2) | (b >> 3)], axis=-1).astype(np.uint8)


def extract_conv4_features(px16: np.ndarray, model: dict):
    x = rgb565_to_ch7(px16).transpose(2, 0, 1).astype(np.int32)
    for i, shift in enumerate(model["shifts"].tolist()):
        w = model[f"w{i}"].astype(np.int32)
        b = model[f"b{i}"].astype(np.int32)
        windows = sliding_window_view(x, (3, 3), axis=(1, 2))
        sums = np.einsum("cyxij,ocij->oyx", windows, w, dtype=np.int32, optimize=False)
        x = ((sums + b[:, None, None]) >> int(shift)).clip(0, 127).astype(np.int32)
        if i < 3:
            half = x.shape[1] // 2
            x = x[:, : 2 * half, : 2 * half].reshape(len(x), half, 2, half, 2).max(axis=(2, 4))
    flat = x.ravel().astype(np.int8)
    scores = (model["wf"].astype(np.int32) @ flat.astype(np.int32) + model["bf"].astype(np.int32)).astype(np.int32)
    return flat, scores


def generate_golden_sim_vectors():
    model = dict(np.load(MODEL_DIR / "integer_model.npz"))
    manifest = json.loads((MODEL_DIR / "golden_vectors" / "golden_manifest.json").read_text("utf-8"))

    feat_lines = []
    score_lines = []
    plc_lines = []
    rej_lines = []

    for item in manifest:
        frame_hex = (MODEL_DIR / "golden_vectors" / item["frame_mem"]).read_text().splitlines()
        px16 = np.array([int(h, 16) for h in frame_hex], dtype=np.uint16).reshape(56, 56)
        flat, scores = extract_conv4_features(px16, model)
        assert scores.tolist() == item["expected_scores"], f"Score mismatch on {item['sample_id']}"
        for v in flat:
            feat_lines.append(f"{int(v) & 0xFF:02x}")
        for s in scores:
            score_lines.append(f"{int(s) & 0xFFFFFFFF:08x}")
        plc_lines.append(f"{int(item['expected_plc_code']) & 0xFF:02x}")
        rej_lines.append("01" if item["low_conf_rejected"] else "00")

    (SIM_DIR / "golden_conv4_feats.mem").write_text("\n".join(feat_lines) + "\n", "ascii")
    (SIM_DIR / "golden_exp_scores.mem").write_text("\n".join(score_lines) + "\n", "ascii")
    (SIM_DIR / "golden_exp_plc.mem").write_text("\n".join(plc_lines) + "\n", "ascii")
    (SIM_DIR / "golden_exp_rej.mem").write_text("\n".join(rej_lines) + "\n", "ascii")
    print(f"Generated 6 golden Conv4 feature vectors ({len(feat_lines)} bytes) for RTL simulation.", flush=True)
    return manifest


def parse_vcd(vcd_path: Path, target_signals):
    """Lightweight exact VCD parser returning {name: [(t_ns, int_val), ...]}."""
    id_to_names = {}
    scope = []
    traces = {k: [] for k in target_signals}
    cur_t = 0
    in_defs = True
    with vcd_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if in_defs:
                if s.startswith("$scope"):
                    scope.append(s.split()[2])
                elif s.startswith("$upscope"):
                    if scope:
                        scope.pop()
                elif s.startswith("$var"):
                    parts = s.split()
                    vid = parts[3]
                    name = parts[4]
                    if len(scope) == 1 and name in target_signals:
                        id_to_names.setdefault(vid, []).append(name)
                elif s.startswith("$enddefinitions"):
                    in_defs = False
            else:
                if s.startswith("#"):
                    cur_t = int(s[1:]) // 1000  # timescale 1ns/1ps -> ps to ns
                elif s[0] in ("0", "1", "x", "z", "X", "Z"):
                    vid = s[1:]
                    if vid in id_to_names:
                        val = 1 if s[0] == "1" else 0
                        for nm in id_to_names[vid]:
                            traces[nm].append((cur_t, val))
                elif s[0] in ("b", "B"):
                    parts = s[1:].split()
                    if len(parts) == 2 and parts[1] in id_to_names:
                        bits, vid = parts
                        if "x" in bits.lower() or "z" in bits.lower():
                            val = 0
                        else:
                            val = int(bits, 2)
                            if len(bits) == 32 and val >= (1 << 31):
                                val -= (1 << 32)
                        for nm in id_to_names[vid]:
                            traces[nm].append((cur_t, val))
    return traces, cur_t


def plot_vcd_waveform(vcd_path: Path, manifest):
    sigs = [
        "npu_start", "npu_busy", "npu_done", "score_we",
        "plc_valid", "plc_class_code", "raw_top1_class",
        "low_conf_reject", "hb_enable", "plc_heartbeat", "margin_score",
    ]
    traces, t_end = parse_vcd(vcd_path, sigs)

    # Convert to microseconds (1000 ns = 1 us)
    t_end_us = t_end / 1000.0
    bit_sigs = [
        ("npu_start", "npu_start (inference trigger)", "#264653"),
        ("npu_busy", "npu_busy (processing)", "#457b9d"),
        ("npu_done", "npu_done (complete)", "#2a9d8f"),
        ("plc_valid", "plc_valid -> ST20 I1.0 (code and complement)", "#1b7a3d"),
        ("low_conf_reject", "low_conf_reject (low margin)", "#e63946"),
        ("hb_enable", "hb_enable (heartbeat fault injection)", "#6c757d"),
        ("plc_heartbeat", "plc_heartbeat -> ST20 I1.1 (watchdog)", "#f4a261"),
    ]

    fig, axes = plt.subplots(len(bit_sigs) + 2, 1, figsize=(13.5, 9.2), sharex=True, dpi=240,
                             gridspec_kw={"height_ratios": [1]*len(bit_sigs) + [1.9, 1.35]})

    for ax, (key, label, col) in zip(axes[:len(bit_sigs)], bit_sigs):
        pts = traces[key]
        ts = [p[0] / 1000.0 for p in pts] + [t_end_us]
        vs = [p[1] for p in pts] + ([pts[-1][1]] if pts else [0])
        ax.step(ts, vs, where="post", color=col, lw=1.7)
        ax.fill_between(ts, 0, vs, step="post", color=col, alpha=0.18)
        ax.set_ylim(-0.15, 1.3)
        ax.set_yticks([0, 1])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.8, labelpad=8)
        ax.grid(axis="x", alpha=0.25, ls="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Bus plot: plc_class_code[2:0] -> ST20 I0.5..I0.7
    ax_bus = axes[-2]
    pts = traces["plc_class_code"]
    cn_short = ["0: Nailong (Q0.1)", "1: Naiwa (Q0.2)", "2: Naidan (Q0.3)", "3: Naishu (Q0.4)", "4: Reject / review (Q0.5)"]
    ts = [p[0] / 1000.0 for p in pts] + [t_end_us]
    vs = [p[1] for p in pts] + ([pts[-1][1]] if pts else [4])
    ax_bus.step(ts, vs, where="post", color="#1d3557", lw=2.0)
    ax_bus.set_ylim(-0.7, 10)
    ax_bus.set_yticks(range(8))
    ax_bus.set_yticklabels([f"{v:03b}" for v in range(8)], fontsize=6.4)
    ax_bus.set_ylabel("plc_class_code[2:0]\n→ ST20 I0.5..I0.7", rotation=0, ha="right", va="center", fontsize=8.8, labelpad=8)
    ax_bus.grid(True, alpha=0.25, ls="--")
    ax_bus.spines["top"].set_visible(False)
    ax_bus.spines["right"].set_visible(False)

    valid_times = [t / 1000.0 for t, v in traces["plc_valid"] if v == 1]
    assert len(valid_times) == 2 * len(manifest)
    for idx, m in enumerate(manifest):
        code = m["expected_plc_code"]
        label = "Low margin" if m["low_conf_rejected"] else cn_short[code].split("(")[0]
        ax_bus.text(valid_times[2*idx], 9.8, f"{label}  {code:03b}→{code ^ 7:03b}",
                    va="top", ha="center", fontsize=7.5, fontweight="bold",
                    color="#c1121f" if m["low_conf_rejected"] else "#1d3557")

    # Signed margin_score plot with MARGIN_TH = 11500 red dashed threshold line
    ax_m = axes[-1]
    pts_m = traces["margin_score"]
    ts_m = [p[0] / 1000.0 for p in pts_m] + [t_end_us]
    vs_m = [p[1] / 1000.0 for p in pts_m] + ([pts_m[-1][1] / 1000.0] if pts_m else [0])
    ax_m.step(ts_m, vs_m, where="post", color="#2a9d8f", lw=1.9)
    ax_m.axhline(11.5, color="#e63946", ls="--", lw=1.6, label="Hardware rejection threshold MARGIN_TH = 11500")
    ax_m.set_ylabel("margin_score\n(Δscore, ×10³)", rotation=0, ha="right", va="center", fontsize=8.8, labelpad=8)
    ax_m.set_xlabel("Simulation time (us, 50 MHz clock)", fontsize=10)
    ax_m.grid(True, alpha=0.25, ls="--")
    ax_m.legend(loc="upper right", fontsize=8.5)
    ax_m.spines["top"].set_visible(False)
    ax_m.spines["right"].set_visible(False)

    fig.suptitle(
        "FPGA (npu_fc_5cls + fpga_plc_bridge) feature-level RTL simulation in Icarus Verilog\n"
        "Five classes, low-margin rejection and heartbeat loss (accelerated timing)",
        fontsize=12, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.22, right=0.98, top=0.91, bottom=0.06, hspace=0.22)
    out_png = SIM_DIR / "fpga_plc_waveform.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved high-DPI RTL waveform plot: {out_png}", flush=True)


def main():
    # Preserve the versioned five-class RTL. Only refresh its model files.
    dest = FPGA_DIR / "rtl" / "npu_full" / "mem"
    dest.mkdir(exist_ok=True)
    for rom in (MODEL_DIR / "mem").glob("*.mem"):
        shutil.copy2(rom, dest / rom.name)
    manifest = generate_golden_sim_vectors()

    sim_out = SIM_DIR / "fpga_sorting_sim.vvp"
    cmd_compile = [
        str(IVERILOG),
        "-g2012",
        "-o", str(sim_out),
        str(FPGA_DIR / "rtl" / "npu_fc_5cls.v"),
        str(FPGA_DIR / "rtl" / "fpga_plc_bridge.v"),
        str(FPGA_DIR / "rtl" / "fpga_sorting_top.v"),
        str(FPGA_DIR / "tb" / "tb_fpga_sorting_system.v"),
    ]
    print("Compiling RTL with Icarus Verilog...", flush=True)
    subprocess.run(cmd_compile, check=True)

    print("Running vvp RTL simulation...", flush=True)
    res = subprocess.run([str(VVP), str(sim_out)], capture_output=True, text=True, check=True)
    print(res.stdout, flush=True)
    (SIM_DIR / "sim_log.txt").write_text(res.stdout, "utf-8")

    assert "BIT-EXACT PASS!" in res.stdout, "RTL simulation did not report BIT-EXACT PASS!"
    plot_vcd_waveform(SIM_DIR / "fpga_sorting_sim.vcd", manifest)


if __name__ == "__main__":
    main()
