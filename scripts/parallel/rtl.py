"""Generate synthesizable, constant-slice MAC banks and packed ROMs, never predictions."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "fpga/rtl/stream"
DIR = ROOT / "fpga/parallel"
REPORT = ROOT / "docs/multi/validation/parallel"
CFG = {
    "fast": ((16, 32, 48, 64), (16, 16, 16, 8), (1, 2, 1, 1)),
    "tiny": ((4, 8, 16, 24), (4, 8, 16, 12), (1, 1, 1, 1)),
}


def mac(lanes_per_tile, p):
    # Each emitted block is fully unrolled at elaboration time. One clocked process
    # per stage instead of separate events on each bit of the activation datapath.
    lines = [
        f"    if(L=={lanes_per_tile} && P=={p}) begin: bank_{lanes_per_tile}_{p}",
        "        reg signed [31:0] accum[0:L-1];",
        "        reg signed [15:0] product[0:L*P-1];",
        "        always @(posedge clk) begin",
        "            if(vd) begin",
    ]
    for i in range(lanes_per_tile * p):
        lines.append(
            f"                product[{i}] <= $signed(pd[{8 * (i // lanes_per_tile)}+:8]) * $signed(wd[{8 * i}+:8]);"
        )
    lines += ["            end", "            if(v1) begin"]
    for i in range(lanes_per_tile):
        terms = " + ".join(f"product[{i + j * lanes_per_tile}]" for j in range(p))
        lines.append(
            f"                accum[{i}] <= (first1 ? $signed(bm[{32 * i}+:32]) : accum[{i}]) + {terms};"
        )
    lines += [
        "            end",
        "        end",
        "        if(FC) begin",
        "            for(genvar i=0;i<L;i=i+1) assign logits[i*32+:32]=accum[i];",
        "        end else begin",
        "            always @(posedge clk) if(v2) begin",
    ]
    for i in range(lanes_per_tile):
        lines.append(f"                activated[{8 * i}+:8] <= clip(accum[{i}]);")
    return "\n".join(lines + ["            end", "        end", "    end"])


def generate(tag):
    widths, lanes, par = CFG[tag]
    dest = DIR / tag
    mem = dest / "mem"
    mem.mkdir(exist_ok=True, parents=True)
    model = ROOT / (
        "model/cnn5_int8/integer_model.npz"
        if tag == "fast"
        else "model/cnn5_tiny/integer_model.npz"
    )
    with np.load(model) as m:
        for i, (co, lanes_per_tile, p) in enumerate(
            zip((*widths, 5), (*lanes, 5), (*par, 1))
        ):
            k = str(i) if i < 4 else "f"
            weights = m["w" + k].reshape(co, -1, 9)
            rows = (
                weights.reshape(co // lanes_per_tile, lanes_per_tile, -1, p, 9)
                .transpose(0, 2, 4, 3, 1)
                .reshape(-1, p * lanes_per_tile)
            )
            for suffix, data in [
                ("w", rows),
                ("b", m["b" + k].astype("<i4").reshape(-1, lanes_per_tile)),
            ]:
                raw = "".join(row.tobytes()[::-1].hex() + "\n" for row in data)
                name = f"s{i}{suffix}.mem"
                if tag == "fast":
                    assert raw == (BASE / "mem" / name).read_text(), name
                (mem / name).write_bytes(raw.encode("ascii"))
        shifts = m["shifts"]
    s = (BASE / "cnn_stage.sv").read_text()
    a = s.index("    wire [8*L-1:0] activated;")
    b = s.index("    function automatic", a)
    head = (
        s[:a]
        + """    // Gate saturation/pooling and addresses to completed dots.
    reg [8*L-1:0] activated;
    reg committed;
    reg [5:0] xc,yc;
    reg [TW-1:0] tc;
    always @(posedge clk) begin
        committed<=rst_n && !start && v2;
        if(v2) begin xc<=x2; yc<=y2; tc<=t2; end
    end
    function automatic [7:0] clip(input signed [31:0] v);
        clip=v[31] ? 8'd0 : ((v >>> SHIFT)>127 ? 8'd127 : (v >>> SHIFT));
    endfunction
"""
    )
    banks = sorted(set(zip(lanes, par)) | {(5, 1)})
    tail = (
        s[b:]
        .replace("x2", "xc")
        .replace("y2", "yc")
        .replace("t2", "tc")
        .replace("v2", "committed")
    )
    s = head + "\n".join(mac(*bank) for bank in banks) + "\n" + tail
    # Don't propagate don't-care logits through every accumulator.
    s = s.replace(
        "    if(!FC) begin: buffers",
        "    if(!FC) begin: buffers\n        assign logits=0;",
    )
    (dest / "cnn_stage.sv").write_text(s)
    top = (BASE / "stream_sort.sv").read_text()
    for i, (old, new) in enumerate(zip(CFG["fast"][0], widths)):
        top = top.replace(f"[{old * 8 - 1}:0] f{i};", f"[{new * 8 - 1}:0] f{i};")
    pre = top[: top.index("    cnn_stage #")]
    for i, w in enumerate([56, 27, 12, 5, 3]):
        ci = (3, *widths)[i]
        co = (*widths, 5)[i]
        lanes_per_tile = (*lanes, 5)[i]
        p = (*par, 1)[i]
        shift = (*shifts, 0)[i]
        inputs = "6'd56" if i == 0 else f"rows[{i - 1}]"
        px = "input_byte" if i == 0 else f"f{i - 1}[8*chq[{i}]+:{8 * p}]"
        ports = (
            "1'b0,12'd0,,rows[4],fc"
            if i == 4
            else f"en[{i + 1}],addr[{i + 1}],f{i},rows[{i}],"
        )
        pre += f"""    cnn_stage #(.W({w}),.CI({ci}),.CO({co}),.L({lanes_per_tile}),.P({p}),.SHIFT({shift}),.POOL({int(i < 3)}),.FC({int(i == 4)}),.WF("s{i}w.mem"),.BF("s{i}b.mem"))
       s{i}(clk,enable_n,stage_start,{inputs},en[{i}],addr[{i}],channel[{i}],{px},{ports});
"""
    (dest / "stream_sort.sv").write_text(
        pre + top[top.index("    reg [2:0] index_q;") :]
    )


if __name__ == "__main__":
    import sys

    generate(sys.argv[1] if len(sys.argv) > 1 else "fast")
