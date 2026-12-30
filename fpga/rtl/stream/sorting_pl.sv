`timescale 1ns/1ps
// Physical interface model. Keep 32-bit diagnostics internal, not on GPIO.
// RGB565 ready/valid and flush are synchronous to the 50 MHz clock.
module sorting_pl(
    input wire clk,rst_n,flush_req,pixel_valid,
    input wire [15:0] pixel,
    output wire pixel_ready, valid, heartbeat,
    output wire [2:0] lane
);
    stream_sort core(.clk(clk),.rst_n(rst_n),.flush_req(flush_req),
        .pixel(pixel),.pixel_valid(pixel_valid),.pixel_ready(pixel_ready),
        .valid(valid),.heartbeat(heartbeat),.lane(lane),
        .raw(),.rejected(),.margin(),.score_we(),.score_idx(),.score(),
        .busy(),.free_bus(),.decision(),.launch());
endmodule
