`timescale 1ns/1ps
module tb_server;
 reg clk=0,rst_n=0,flush_req=0,pixel_valid=0;
 reg [15:0] pixel, frame[0:3135];
 wire pixel_ready, valid, heartbeat, rejected, score_we, busy, free_bus, decision, launch;
 wire [2:0] lane,raw,score_idx;
 wire signed [31:0] margin,score;
 integer i,j,n,cycles=0,launched,fd,req,token;
 always #10 clk=~clk;
 stream_sort #(.HOLD(16),.GAP(10)) dut(.*);
 always @(posedge clk) begin
    cycles=cycles+1;
    if(launch) launched=cycles;
    if(score_we) begin
      if(score_idx!==n[2:0] || ^score===1'bx) $fatal(1,"bad score");
      $fdisplay(fd,"S %0d %0d",n,score);
      n=n+1;
    end
 end
 initial forever begin
    #1;
    n=0; rst_n=0; pixel_valid=0;
    fd=$fopen("trace.tmp","w");
    if(fd==0) $fatal(1,"trace");
    req=$fopen("request","r");
    if(!req || $fscanf(req,"%d",token)!=1) $fatal(1,"request");
    $fclose(req);
    $fdisplay(fd,"FRAME %0d",token);
    // Erase the previous frame so a short file cannot reuse its trailing pixels.
    for(i=0;i<3136;i=i+1) frame[i]=16'hxxxx;
    $readmemh("frame.mem",frame);
    $fwrite(fd,"PIX ");
    repeat(5) @(negedge clk);
    rst_n=1;
    for(i=0;i<3136;i=i+1) begin
       pixel_valid=1; pixel=frame[i];
       @(posedge clk);
       if(pixel_ready!==1 || ^pixel===1'bx) $fatal(1,"pixel");
       $fwrite(fd,"%04h",pixel);
       @(negedge clk);
    end
    $fdisplay(fd,"");
    pixel_valid=0;
    wait(decision); #1;
    if(n!=5) $fatal(1,"score count");
    $fdisplay(fd,"R %0d %0d %0d %0d %0d",raw,margin,rejected,lane,(cycles-launched)*20);
    for(j=0;j<=56;j=j+1) begin
        $fdisplay(fd,"B %0d %0d %0d",j,valid,lane);
        if(j<56) begin @(posedge clk); #1;end
    end
    if(!free_bus || valid) $fatal(1,"busy");
    $fdisplay(fd,"DONE");
    $fclose(fd);
    #9; $stop;
 end
endmodule
