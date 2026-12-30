// V4 classifier and PLC interface. A second RGB565 frame can be loaded
// into the inactive bank. A frame is committed on pixel 3135 only.
`timescale 1ns/1ps
module stream_sort #(
    parameter integer HOLD=8000000, GAP=5000000
)(
    input wire clk,rst_n,flush_req,
    input wire [15:0] pixel,
    input wire pixel_valid,
    output wire pixel_ready,
    output wire [2:0] lane,raw,
    output wire valid, heartbeat, rejected,
    output wire signed [31:0] margin,
    output wire score_we,
    output wire [2:0] score_idx,
    output wire signed [31:0] score,
    output wire busy, free_bus, decision,
    output wire launch
);
    reg [15:0] images[0:6271];
    reg [15:0] rgb;
    reg [11:0] wr;
    reg write_bank,read_bank,pending;
    reg active;
    wire [4:0] en;
    wire [11:0] addr[0:4];
    wire [5:0] channel[0:4], rows[0:4];
    reg [5:0] chq[0:4];
    wire [127:0] f0;
    wire [255:0] f1;
    wire [383:0] f2;
    wire [511:0] f3;
    wire [159:0] fc;
    wire accept=pixel_valid && pixel_ready;
    assign pixel_ready=rst_n && !flush_req && !pending && (!active || read_bank!=write_bank);
    always @(posedge clk) begin
        if(accept) images[wr+(write_bank ? 3136 : 0)]<=pixel;
        if(en[0]) rgb<=images[addr[0]+(read_bank ? 3136 : 0)];
        if(!rst_n || flush_req) begin
            wr<=0;pending<=0;write_bank<=0;read_bank<=0;
        end else begin
            if(accept) begin
                if(wr==3135) begin wr<=0;pending<=1; end
                else wr<=wr+1'b1;
            end
            if(launch) begin
                read_bank<=write_bank;
                write_bank<=!write_bank;
                pending<=0;
            end
        end
    end
    for(genvar c=0;c<5;c=c+1) begin: align
        always @(posedge clk) if(en[c]) chq[c]<=channel[c];
    end
    wire [7:0] input_byte = chq[0]==0 ? {1'b0,rgb[15:11],rgb[15:14]} :
                            chq[0]==1 ? {1'b0,rgb[10:5],rgb[10]} : {1'b0,rgb[4:0],rgb[4:3]};
    wire enable_n=rst_n && !flush_req;
    // Separate the bridge's asynchronously reset state from BRAM controls.
    // Ignore the previous logit row until all stages consume this pulse.
    reg stage_start;
    always @(posedge clk) stage_start<=enable_n && launch;
    cnn_stage #(.W(56),.CI(3),.CO(16),.L(16),.P(1),.SHIFT(6),.POOL(1),.FC(0),.WF("s0w.mem"),.BF("s0b.mem"))
       s0(clk,enable_n,stage_start,6'd56,en[0],addr[0],channel[0],input_byte,en[1],addr[1],f0,rows[0],);
    cnn_stage #(.W(27),.CI(16),.CO(32),.L(16),.P(2),.SHIFT(7),.POOL(1),.FC(0),.WF("s1w.mem"),.BF("s1b.mem"))
       s1(clk,enable_n,stage_start,rows[0],en[1],addr[1],channel[1],f0[8*chq[1]+:16],en[2],addr[2],f1,rows[1],);
    cnn_stage #(.W(12),.CI(32),.CO(48),.L(16),.P(1),.SHIFT(8),.POOL(1),.FC(0),.WF("s2w.mem"),.BF("s2b.mem"))
       s2(clk,enable_n,stage_start,rows[1],en[2],addr[2],channel[2],f1[8*chq[2]+:8],en[3],addr[3],f2,rows[2],);
    cnn_stage #(.W(5),.CI(48),.CO(64),.L(8),.P(1),.SHIFT(8),.POOL(0),.FC(0),.WF("s3w.mem"),.BF("s3b.mem"))
       s3(clk,enable_n,stage_start,rows[2],en[3],addr[3],channel[3],f2[8*chq[3]+:8],en[4],addr[4],f3,rows[3],);
    cnn_stage #(.W(3),.CI(64),.CO(5),.L(5),.P(1),.SHIFT(0),.POOL(0),.FC(1),.WF("s4w.mem"),.BF("s4b.mem"))
       s4(clk,enable_n,stage_start,rows[3],en[4],addr[4],channel[4],f3[8*chq[4]+:8],1'b0,12'd0,,rows[4],fc);
    reg [2:0] index_q;
    assign score_idx=index_q;
    assign busy=active;
    assign score_we=active && !stage_start && rows[4]!=0 && index_q<5;
    assign score=score_we ? fc[index_q*32+:32] : 0;
    wire complete=active && index_q==5;
    reg decision_q;
    assign decision=decision_q;
    always @(posedge clk) begin
        if(!enable_n) begin active<=0;index_q<=0;decision_q<=0;end
        else begin
            decision_q<=complete;
            if(launch) begin active<=1;index_q<=0;end
            else if(score_we) index_q<=index_q+1'b1;
            else if(complete) active<=0;
        end
    end
    fpga_plc_bridge #(.HOLD_CYCLES(HOLD),.GAP_CYCLES(GAP)) bridge(
       .clk(clk),.rst_n(rst_n),.npu_start(pending && free_bus),.npu_done(complete),
       .core_busy(active),.flush_req(flush_req),.core_start(launch),.input_ready(free_bus),
       .score_we(score_we),.score_index(score_idx),.score_value(score),.hb_enable(1'b1),
       .plc_class_code(lane),.plc_valid(valid),.plc_heartbeat(heartbeat),.low_conf_reject(rejected),
       .raw_top1_class(raw),.margin_score(margin),.top1_score(),.top2_score(),.decision_ready());
endmodule
