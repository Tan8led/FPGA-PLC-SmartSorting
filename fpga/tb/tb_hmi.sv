`timescale 1ns/1ps
// Runtime adapter: no label, expected score or lane is supplied to this testbench.
module tb_hmi;
 reg clk=0,rst_n=0,start=0;
 always #10 clk=~clk;
 reg [15:0] img[0:3135],pix;
 wire [11:0] addr;
 wire re,done,we,ready,rej,valid,accepted,busy,free_bus;
 wire [2:0] idx,code,raw;
 wire signed [31:0] score,margin;
 integer n=0,i;
 string frame_file;
 npu_top u(.clk(clk),.rst_n(rst_n),.start(accepted),.busy(busy),.img_rd_en(re),.img_rd_addr(addr),
  .img_rd_data(pix),.score_we(we),.score_index(idx),.score_value(score),.done(done));
 fpga_plc_bridge #(.HOLD_CYCLES(16),.GAP_CYCLES(10)) b(.clk(clk),.rst_n(rst_n),.npu_start(start),.npu_done(done),
  .flush_req(1'b0),.core_start(accepted),.core_busy(busy),.input_ready(free_bus),
  .score_we(we),.score_index(idx),.score_value(score),.hb_enable(1'b1),
  .plc_class_code(code),.decision_ready(ready),.plc_valid(valid),.low_conf_reject(rej),
  .raw_top1_class(raw),.margin_score(margin));
 always @(posedge clk) begin
  if(re) pix<=img[addr];
  if(we) begin
   if(idx!==n[2:0] || n>=5 || ^score===1'bx) $fatal(1,"invalid score");
   $display("S %0d %0d",idx,score);
   n=n+1;
  end
 end
 initial begin
  if(!$value$plusargs("FRAME=%s",frame_file)) $fatal(1,"missing frame");
  $readmemh(frame_file,img);
  repeat(5) @(negedge clk); rst_n=1; @(negedge clk); start=1; @(negedge clk); start=0;
  wait(done); @(posedge clk); #1;
  if(n!=5) $fatal(1,"missing score");
  $display("R %0d %0d %0d %0d %0d",raw,margin,rej,code,$time);
  // A bridge cycle represents 10 ms of interface time. Record both edges and bus changes.
  for (i=0; i<=56; i=i+1) begin
    $display("B %0d %0d %0d",i,valid,code);
    if (i<56) begin @(posedge clk); #1; end
  end
  if(!free_bus || valid) $fatal(1,"busy after frame");
  $display("DONE");
  $finish;
 end
 initial #30000000 $fatal(1,"timeout");
endmodule
