`timescale 1ns/1ps
// Full 56x56 RGB565 -> 4 conv stages -> FC -> margin decision, one case per process.
module tb_rgb565_sorting;
 reg clk=0,rst_n=0,start=0;
 always #10 clk=~clk;
 reg [15:0] img[0:3135],pix;
 wire [11:0] addr;
 wire re,done,we,ready,rej,valid,accepted,busy;
 wire [2:0] idx,code,raw;
 wire signed [31:0] score,margin;
 reg [31:0] gold[0:4];
 integer n=0, lane, reject, expected_margin, top;
 string frame_file, score_file;
 npu_top u(.clk(clk),.rst_n(rst_n),.start(accepted),.busy(busy),.img_rd_en(re),.img_rd_addr(addr),
  .img_rd_data(pix),.score_we(we),.score_index(idx),.score_value(score),.done(done));
 fpga_plc_bridge #(.HOLD_CYCLES(16),.GAP_CYCLES(10)) b(.clk(clk),.rst_n(rst_n),.npu_start(start),.npu_done(done),
  .flush_req(1'b0),.core_start(accepted),.core_busy(busy),
  .score_we(we),.score_index(idx),.score_value(score),.hb_enable(1'b1),
  .plc_class_code(code),.decision_ready(ready),.plc_valid(valid),.low_conf_reject(rej),
  .raw_top1_class(raw),.margin_score(margin));
 always @(posedge clk) begin
  if(re) pix<=img[addr];
  if(we) begin
   if(idx!==n[2:0] || n>=5 || score!==gold[n]) $fatal(1,"score mismatch %d %d",idx,score);
   $display("score[%0d]=%0d",idx,score);
   n=n+1;
  end
 end
 initial begin
  if(!$value$plusargs("FRAME=%s",frame_file) || !$value$plusargs("SCORES=%s",score_file)
    || !$value$plusargs("LANE=%d",lane) || !$value$plusargs("REJECT=%d",reject)
    || !$value$plusargs("TOP=%d",top) || !$value$plusargs("MARGIN=%d",expected_margin)) $fatal(1,"missing arguments");
  $readmemh(frame_file,img); $readmemh(score_file,gold);
  repeat(5) @(negedge clk); rst_n=1; @(negedge clk); start=1; @(negedge clk); start=0;
  wait(ready); #1;
  if(n!=5 || code!==lane[2:0] || rej!==reject[0] || valid!==1'b1 || raw!==top[2:0] || margin!==expected_margin) $fatal(1,"decision mismatch");
  @(negedge valid);
  @(posedge valid); #1;
  if(code!==(~lane[2:0]) || ready) $fatal(1,"wrong inverse phase");
  $display("inverse=%0d",code);
  @(negedge valid); repeat(10) @(negedge clk);
  if(code!==lane[2:0] || valid) $fatal(1,"wrong idle");
  $display("PASS RGB565 top=%0d margin=%0d code=%0d reject=%0d time_ns=%0d",raw,margin,code,rej,$time);
  $finish;
 end
 initial #30000000 $fatal(1,"timeout");
endmodule
