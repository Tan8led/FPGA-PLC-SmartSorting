`timescale 1ns/1ps
module tb_stream;
 reg clk=0,rst_n=0,flush_req=0,pixel_valid=0;
 reg [15:0] pixel, frame[0:3135];
 wire pixel_ready, valid, heartbeat, rejected, score_we, busy, free_bus, decision, launch;
 wire [2:0] lane,raw,score_idx;
 wire signed [31:0] margin,score;
 integer i,j,n=0,cycles=0,launched;
 string file_name;
 always #10 clk=~clk;
 stream_sort #(.HOLD(16),.GAP(10)) dut(.*);
 always @(posedge clk) begin
    cycles=cycles+1;
    if(launch) launched=cycles;
    if(score_we) begin
      if(score_idx!==n[2:0] || ^score===1'bx) $fatal(1,"bad score");
      $display("S %0d %0d",n,score);
      n=n+1;
    end
 end
 initial begin
    if(!$value$plusargs("FRAME=%s",file_name)) file_name="frame.mem";
    $readmemh(file_name,frame);
    repeat(5) @(negedge clk);
    rst_n=1;
    for(i=0;i<3136;i=i+1) begin
       pixel_valid=1; pixel=frame[i];
       @(negedge clk);
    end
    pixel_valid=0;
    wait(decision); #1;
    if(n!=5) $fatal(1,"score count");
    $display("CYCLES %0d",cycles-launched);
    $display("R %0d %0d %0d %0d %0d",raw,margin,rejected,lane,(cycles-launched)*20);
    for(j=0;j<=56;j=j+1) begin
        $display("B %0d %0d %0d",j,valid,lane);
        if(j<56) begin @(posedge clk); #1;end
    end
    if(!free_bus || valid) $fatal(1,"incomplete transmission");
    $display("DONE");
    $finish;
 end
 initial #12000000 $fatal(1,"timeout");
endmodule
