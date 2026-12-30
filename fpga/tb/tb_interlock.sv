`timescale 1ns/1ps
module tb_interlock;
    reg clk=0, rst_n=0, start=0, flush=0;
    always #10 clk=~clk;
    wire ready,valid,busy,decision,re,we;
    wire [2:0] code,idx;
    wire [9:0] addr;
    reg signed [7:0] feat;
    reg [7:0] mem[0:3455];
    integer edges=0, launches=0, sample_id=0;
    fpga_sorting_top #(.HOLD_CYCLES(30),.GAP_CYCLES(10),.PURGE_UNIT(4)) dut(
        .clk(clk),.rst_n(rst_n),.npu_start(start),.hb_enable(1'b1),.flush_req(flush),
        .input_ready(ready),.npu_busy(busy),.decision_ready(decision),.plc_valid(valid),
        .plc_class_code(code),.score_we(we),.score_index(idx),
        .feat_re(re),.feat_addr(addr),.feat_data(feat));
    always @(posedge clk) begin
        if(re) feat<=mem[sample_id*576+addr];
        if(dut.core_start) launches=launches+1;
    end
    always @(posedge valid) edges=edges+1;
    task pulse;
        begin
            @(negedge clk);start=1;
            @(negedge clk);start=0;
        end
    endtask
    initial #200000 $fatal(1,"timeout");
    initial begin
        $readmemh("../../../fpga/sim/golden_conv4_feats.mem",mem);
        repeat(3) @(negedge clk);rst_n=1;
        pulse();
        wait(we && idx==2);pulse();
        wait(decision);@(negedge clk);
        if(code!==0 || edges!=1 || launches!=1) $fatal(1,"busy retrigger");
        sample_id=1;
        pulse();
        repeat(15) begin
            @(negedge clk);
            if(!valid || code!==0 || ready) $fatal(1,"changed within VALID");
        end
        wait(!valid);pulse();wait(valid);pulse();
        if(code!==7 || ready) $fatal(1,"inverse changed");
        wait(ready);
        if(edges!=2 || launches!=1) $fatal(1,"accepted in hold/gap");
        pulse();wait(decision);@(negedge clk);
        if(code!==1 || edges!=3 || launches!=2) $fatal(1,"second legitimate request");
        wait(ready);pulse();wait(busy);@(negedge clk);flush=1;
        repeat(2) @(negedge clk);
        if(code!==6 || valid || ready) $fatal(1,"expected purge start");
        while(busy) begin
            if(code!==6 || valid) $fatal(1,"early ack");
            @(negedge clk);
        end
        wait(code==7);
        if(valid || decision || edges!=4) $fatal(1,"late result leaked");
        @(negedge clk);flush=0;
        wait(ready);sample_id=3;pulse();wait(decision);@(negedge clk);
        if(code!==3 || edges!=5 || launches!=4) $fatal(1,"bad post-purge classification");
        $display("PASS busy, VALID hold, low gap, retrigger, purge in flight and new sample");
        $finish;
    end
endmodule
