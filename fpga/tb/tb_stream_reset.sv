// Exercise the input buffer and the bridge on a four-state simulator.
`timescale 1ns/1ps
module tb_stream_reset;
    reg clk=0,rst_n=0,flush_req=0,pixel_valid=0;
    reg [15:0] pixel, frame[0:3135];
    wire pixel_ready, valid, heartbeat, rejected, score_we, busy, free_bus, decision, launch;
    wire [2:0] lane,raw,score_idx;
    wire signed [31:0] margin,score;
    integer decisions=0, launches=0, i;
    always #10 clk=~clk;
    stream_sort #(.HOLD(16),.GAP(10)) dut(.*);
    always @(posedge clk) begin
        if(launch) launches=launches+1;
        if(decision) begin
            if(raw!==0 || margin!==109177 || rejected!==0 || lane!==0)
                $fatal(1,"stale classification");
            decisions=decisions+1;
        end
    end
    task send(input integer count,input integer use_frame);
        integer k;
        begin
            for(k=0;k<count;k=k+1) begin
                while(!pixel_ready) @(negedge clk);
                pixel_valid=1; pixel=use_frame ? frame[k] : 16'hffff;
                @(negedge clk);
            end
            pixel_valid=0;
        end
    endtask
    task purge;
        begin
            flush_req=1;
            repeat(4) @(negedge clk);
            if(busy || valid || launch || free_bus || pixel_ready) $fatal(1,"flush interlock");
            flush_req=0;
            repeat(10) @(negedge clk);
            if(!free_bus || !pixel_ready || valid || busy || lane!==4) $fatal(1,"flush recovery");
        end
    endtask
    initial begin
        $readmemh("frame.mem",frame);
        repeat(5) @(negedge clk); rst_n=1;
        @(negedge clk);
        send(3135,0); purge();
        if(launches!=0) $fatal(1,"short frame");
        send(3136,0); send(3136,0);
        if(pixel_ready || !busy) $fatal(1,"both banks occupied");
        purge();
        send(3136,1);
        wait(valid); @(negedge clk);
        if(launches!=2 || decisions!=1) $fatal(1,"stale frame released");
        purge();
        send(3136,1);
        wait(valid);
        wait(free_bus);
        repeat(64) @(negedge clk);
        if(launches!=3 || decisions!=2 || valid || busy) $fatal(1,"duplicate");
        $display("PASS partial frame, two occupied banks, flush in VALID and restart");
        $finish;
    end
    initial #10000000 $fatal(1,"timeout");
endmodule
