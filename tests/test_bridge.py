"""Check bridge comparators and pulse stretching at small cycle counts."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "tools/iverilog/bin"


def _tool(name):
    local = BIN / f"{name}.exe"
    if local.is_file():
        return str(local)
    return shutil.which(name)

bench = """`timescale 1ns/1ps
module tb;
 parameter HOLD=30;
 reg clk=0, rst_n=0, start=0, done=0, we=0;
 reg [2:0] idx;
 reg signed [31:0] score;
 wire [2:0] code;
 wire valid, reject, ready;
 wire signed [31:0] margin;
 always #10 clk=~clk;
 fpga_plc_bridge #(.HOLD_CYCLES(HOLD),.GAP_CYCLES(10)) dut(.clk(clk),.rst_n(rst_n),.npu_start(start),
 .npu_done(done),.flush_req(1'b0),.core_busy(1'b0),.score_we(we),.score_index(idx),.score_value(score),.hb_enable(1'b1),
 .plc_valid(valid),.plc_class_code(code),.margin_score(margin),.decision_ready(ready),.low_conf_reject(reject));
 integer delta, i, width;
 initial #100000 $fatal(1,"timeout");
 initial begin
 for(delta=11499;delta<=11501;delta=delta+1) begin
    rst_n=0;repeat(3) @(negedge clk);rst_n=1;
    @(negedge clk);start=1;
    @(negedge clk);start=0;we=1;
    for(i=0;i<5;i=i+1) begin
      idx=i;score=(i==0)?delta:((i==1)?0:-1000);
      @(negedge clk);
    end
    we=0;done=1;@(negedge clk);done=0;
    repeat(4) @(negedge clk);
    if(ready!==1 || margin!==delta || code!==((delta<11500)?3'd4:3'd0) || reject!==(delta<11500)) $fatal(1,"wrong decision");
    width=0;
    while(valid && width<50) begin width=width+1;@(negedge clk);end
    if (width != HOLD || valid !== 0) $fatal(1, "bad pulse width");
    $display("HOLD=%0d margin=%0d code=%0d reject=%0d high_cycles=%0d still_high=%b",HOLD,margin,code,reject,width,valid);
 end
 $finish;
 end
endmodule
"""


class Bridge(unittest.TestCase):
    def setUp(self):
        self.iverilog = _tool("iverilog")
        self.vvp = _tool("vvp")
        if not self.iverilog or not self.vvp:
            self.skipTest("Icarus Verilog (iverilog/vvp) not installed")

    def test_margin_and_valid_width(self):
        with tempfile.TemporaryDirectory() as t:
            tb = Path(t) / "test.v"
            tb.write_text(bench, encoding="ascii")
            out = Path(t) / "test.vvp"
            for hold in (30, 25, 1):
                subprocess.run(
                    [
                        self.iverilog,
                        "-g2012",
                        "-s",
                        "tb",
                        f"-Ptb.HOLD={hold}",
                        "-o",
                        out,
                        tb,
                        ROOT / "fpga/rtl/fpga_plc_bridge.v",
                    ],
                    check=True,
                    timeout=10,
                )
                subprocess.run([self.vvp, out], check=True, timeout=10)

    def test_interlock(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "test.vvp"
            subprocess.run(
                [
                    self.iverilog,
                    "-g2012",
                    "-s",
                    "tb_interlock",
                    "-o",
                    out,
                    *sorted((ROOT / "fpga/rtl").glob("*.v")),
                    ROOT / "fpga/tb/tb_interlock.sv",
                ],
                check=True,
                timeout=20,
            )
            subprocess.run(
                [self.vvp, out],
                cwd=ROOT / "model/cnn5_int8/mem",
                check=True,
                timeout=20,
            )
