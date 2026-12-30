// ============================================================================
// Module: npu_fc_5cls
// Description:
//   5-Class Parallel MAC Fully-Connected Inference Engine (576 -> 5, INT8 x INT8 -> INT32)
//   Directly loads the exported V4 QAT-INT8 packed ROMs (fc_weights.mem, fc_bias.mem)
//   and streams the 5 signed 32-bit class logits to fpga_plc_bridge.
//   Synthesizable in both Xilinx Vivado and Icarus Verilog.
// ============================================================================
`timescale 1ns / 1ps

module npu_fc_5cls #(
    parameter integer FEATURES     = 576,
    parameter integer NUM_CLASSES  = 5,
    parameter         WEIGHT_FILE  = "fc_weights.mem",
    parameter         BIAS_FILE    = "fc_bias.mem"
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,

    // Feature RAM read port (576 INT8 activations from Conv4 3x3x64)
    output reg                feat_re,
    output reg  [9:0]         feat_addr,
    input  wire signed [7:0]  feat_data,

    // Streaming score interface to fpga_plc_bridge
    output reg                busy,
    output reg                done,
    output reg                score_we,
    output reg  [2:0]         score_index,
    output reg  signed [31:0] score_value
);

    localparam [2:0] S_IDLE   = 3'd0;
    localparam [2:0] S_LOAD_B = 3'd1;
    localparam [2:0] S_MAC    = 3'd2;
    localparam [2:0] S_STREAM = 3'd3;
    localparam [2:0] S_DONE   = 3'd4;

    reg [NUM_CLASSES*8-1:0]  w_rom [0:FEATURES-1];
    reg [NUM_CLASSES*32-1:0] b_rom [0:0];

    initial begin
        $readmemh(WEIGHT_FILE, w_rom);
        $readmemh(BIAS_FILE, b_rom);
    end

    reg [2:0]         state;
    reg [9:0]         mac_idx;
    reg [2:0]         out_idx;
    reg signed [31:0] acc [0:NUM_CLASSES-1];

    wire [NUM_CLASSES*8-1:0]  w_row;
    wire [NUM_CLASSES*32-1:0] b_row;
    assign w_row = w_rom[mac_idx];
    assign b_row = b_rom[0];

    wire signed [7:0] w0 = w_row[7:0];
    wire signed [7:0] w1 = w_row[15:8];
    wire signed [7:0] w2 = w_row[23:16];
    wire signed [7:0] w3 = w_row[31:24];
    wire signed [7:0] w4 = w_row[39:32];

    wire signed [31:0] b0 = b_row[31:0];
    wire signed [31:0] b1 = b_row[63:32];
    wire signed [31:0] b2 = b_row[95:64];
    wire signed [31:0] b3 = b_row[127:96];
    wire signed [31:0] b4 = b_row[159:128];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            feat_re     <= 1'b0;
            feat_addr   <= 10'd0;
            mac_idx     <= 10'd0;
            out_idx     <= 3'd0;
            busy        <= 1'b0;
            done        <= 1'b0;
            score_we    <= 1'b0;
            score_index <= 3'd0;
            score_value <= 32'sd0;
            acc[0]      <= 32'sd0;
            acc[1]      <= 32'sd0;
            acc[2]      <= 32'sd0;
            acc[3]      <= 32'sd0;
            acc[4]      <= 32'sd0;
        end else begin
            done     <= 1'b0;
            score_we <= 1'b0;
            feat_re  <= 1'b0;

            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy      <= 1'b1;
                        feat_re   <= 1'b1;
                        feat_addr <= 10'd0;
                        mac_idx   <= 10'd0;
                        state     <= S_LOAD_B;
                    end
                end

                // Preload 5 parallel class accumulators with INT32 biases while feat[0] reads
                S_LOAD_B: begin
                    acc[0]    <= b0;
                    acc[1]    <= b1;
                    acc[2]    <= b2;
                    acc[3]    <= b3;
                    acc[4]    <= b4;
                    feat_re   <= 1'b1;
                    feat_addr <= 10'd1;
                    mac_idx   <= 10'd0;
                    state     <= S_MAC;
                end

                // 5-way parallel INT8 x INT8 -> INT32 multiply-accumulate (1 cycle per feature)
                S_MAC: begin
                    acc[0] <= acc[0] + ($signed(feat_data) * $signed(w0));
                    acc[1] <= acc[1] + ($signed(feat_data) * $signed(w1));
                    acc[2] <= acc[2] + ($signed(feat_data) * $signed(w2));
                    acc[3] <= acc[3] + ($signed(feat_data) * $signed(w3));
                    acc[4] <= acc[4] + ($signed(feat_data) * $signed(w4));

                    if (mac_idx == FEATURES - 1) begin
                        out_idx <= 3'd0;
                        state   <= S_STREAM;
                    end else begin
                        mac_idx <= mac_idx + 10'd1;
                        if (mac_idx + 10'd2 < FEATURES) begin
                            feat_re   <= 1'b1;
                            feat_addr <= mac_idx + 10'd2;
                        end
                    end
                end

                // Stream 5 class scores sequentially to fpga_plc_bridge
                S_STREAM: begin
                    score_we    <= 1'b1;
                    score_index <= out_idx;
                    score_value <= acc[out_idx];
                    if (out_idx == NUM_CLASSES - 1) begin
                        state <= S_DONE;
                    end else begin
                        out_idx <= out_idx + 3'd1;
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    busy  <= 1'b0;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
