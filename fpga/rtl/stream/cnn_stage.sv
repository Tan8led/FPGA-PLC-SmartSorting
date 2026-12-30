// INT8 spatial/tile engine for the V4 ROM layout. One read per cycle.
// An output row becomes readable only after its last tile has committed.
`timescale 1ns/1ps
module cnn_stage #(
    parameter integer W=56, CI=3, CO=16, L=16, P=1, SHIFT=6,
    parameter integer POOL=1, FC=0,
    parameter WF="s0w.mem", BF="s0b.mem"
)(
    input wire clk, rst_n, start,
    input wire [5:0] available,
    output wire rd,
    output wire [11:0] addr,
    output wire [5:0] ch,
    input wire [8*P-1:0] pixels,
    input wire next_rd,
    input wire [11:0] next_addr,
    output wire [8*CO-1:0] features,
    output reg [5:0] rows,
    output wire [32*L-1:0] logits
);
    localparam integer T=CO/L, G=CI/P, N=G*9, D=N*T;
    // Unpaired border of an odd convolution map never participates in pooling.
    localparam integer OW=POOL ? ((W-2)/2) : W-2;
    localparam integer CW=POOL ? 2*OW : OW;
    localparam integer TW=T<=1 ? 1 : $clog2(T);
    localparam integer AW=OW<=1 ? 1 : $clog2(OW*OW);
    localparam integer DW=$clog2(D);
    reg [8*L*P-1:0] weights [0:D-1];
    reg [32*L-1:0] biases [0:T-1];
    initial begin
        $readmemh(WF,weights);
        $readmemh(BF,biases);
    end
    reg running;
    reg [5:0] x,y,group_idx;
    reg [1:0] kx,ky;
    reg [TW-1:0] tile;
    reg [DW-1:0] wa;
    wire first = group_idx==0 && ky==0 && kx==0;
    wire last = group_idx==G-1 && ky==2 && kx==2;
    assign rd = running && available >= y+3;
    assign addr = (y+ky)*W + x+kx;
    assign ch = group_idx*P;
    always @(posedge clk) begin
        if(!rst_n || start) begin
            running<=rst_n && start;
            x<=0; y<=0; kx<=0; ky<=0; group_idx<=0; tile<=0; wa<=0;
        end else if(rd) begin
            wa <= wa==D-1 ? 0 : wa+1'b1;
            if(kx!=2) kx<=kx+1'b1;
            else begin
                kx<=0;
                if(ky!=2) ky<=ky+1'b1;
                else begin
                    ky<=0;
                    if(group_idx!=G-1) group_idx<=group_idx+1'b1;
                    else begin
                        group_idx<=0;
                        if(tile!=T-1) tile<=tile+1'b1;
                        else begin
                            tile<=0;
                            if(x!=CW-1) x<=x+1'b1;
                            else begin
                                x<=0;
                                if(y==CW-1) running<=0;
                                else y<=y+1'b1;
                            end
                        end
                    end
                end
            end
        end
    end

    // Register BRAM outputs and channel muxes ahead of the DSP multiplier.
    reg [8*L*P-1:0] wq,wd;
    reg [8*P-1:0] pd;
    reg [32*L-1:0] bd;
    reg vd,firstd,lastd;
    reg [5:0] xd,yd;
    reg [TW-1:0] td;
    reg [32*L-1:0] bq,bm;
    reg v0,v1,v2,first0,first1,last0,last1;
    reg [5:0] x0,x1,x2,y0,y1,y2;
    reg [TW-1:0] t0,t1,t2;
    always @(posedge clk) begin
        if(rd) begin
            wq<=weights[wa]; bq<=biases[tile];
            first0<=first; last0<=last;
            x0<=x; y0<=y; t0<=tile;
        end
        if(v0) begin
            pd<=pixels; wd<=wq; bd<=bq;
            firstd<=first0; lastd<=last0; xd<=x0; yd<=y0; td<=t0;
        end
        if(vd) begin
            bm<=bd; first1<=firstd; last1<=lastd;
            x1<=xd; y1<=yd; t1<=td;
        end
        if(v1 && last1) begin x2<=x1; y2<=y1; t2<=t1; end
        if(!rst_n || start) begin v0<=0;vd<=0;v1<=0;v2<=0; end
        else begin v0<=rd; vd<=v0; v1<=vd; v2<=v1 && last1; end
    end
    wire [8*L-1:0] activated;
    for(genvar i=0;i<L;i=i+1) begin: mac
        wire signed [7:0] a=pd[7:0];
        wire signed [7:0] b=wd[i*8+:8];
        (* use_dsp="yes" *) reg signed [15:0] prod;
        always @(posedge clk) if(vd) prod<=a*b;
        wire signed [31:0] term;
        if(P==2) begin: two
            wire signed [7:0] a2=pd[15:8];
            wire signed [7:0] b2=wd[(L+i)*8+:8];
            (* use_dsp="yes" *) reg signed [15:0] prod2;
            always @(posedge clk) if(vd) prod2<=a2*b2;
            assign term=$signed(prod)+$signed(prod2);
        end else begin: one
            assign term={{16{prod[15]}},prod};
        end
        reg signed [31:0] acc;
        wire signed [31:0] bias=bm[i*32+:32];
        always @(posedge clk) if(v1) acc<=(first1 ? bias : acc)+term;
        wire signed [31:0] shifted=acc >>> SHIFT;
        assign activated[i*8+:8]=acc[31] ? 8'd0 : (shifted>127 ? 8'd127 : shifted[7:0]);
        assign logits[i*32+:32]=acc;
    end
    function automatic [L*8-1:0] vmax(input [L*8-1:0] a,input [L*8-1:0] b);
        integer k;
        begin
            for(k=0;k<L;k=k+1)
                vmax[k*8+:8]=(a[k*8+:8]>b[k*8+:8]) ? a[k*8+:8] : b[k*8+:8];
        end
    endfunction
    wire [L*8-1:0] packed_out;
    wire store;
    wire [AW-1:0] dest;
    if(POOL) begin: reduce
        // Pool as pixels arrive. Only the horizontal maxima of one row are kept.
        reg [L*8-1:0] left [0:T-1];
        (* ram_style="distributed" *) reg [L*8-1:0] upper [0:T*OW-1];
        wire [$clog2(T*OW)-1:0] col=(x2>>1)*T+t2;
        wire [L*8-1:0] pairmax=vmax(left[t2],activated);
        always @(posedge clk) if(v2) begin
            if(!x2[0]) left[t2]<=activated;
            else if(!y2[0]) upper[col]<=pairmax;
        end
        assign packed_out=vmax(pairmax,upper[col]);
        assign dest=(y2>>1)*OW+(x2>>1);
        assign store=v2 && x2[0] && y2[0];
    end else begin: direct
        assign packed_out=activated;
        assign dest=y2*OW+x2;
        assign store=v2;
    end
    if(!FC) begin: buffers
        for(genvar j=0;j<T;j=j+1) begin: bank
            reg [L*8-1:0] mem [0:OW*OW-1];
            reg [L*8-1:0] q;
            always @(posedge clk) begin
                if(store && t2==j) mem[dest]<=packed_out;
                if(next_rd) q<=mem[next_addr[AW-1:0]];
            end
            assign features[j*8*L+:8*L]=q;
        end
    end else assign features=0;
    always @(posedge clk) begin
        if(!rst_n || start) rows<=0;
        else if(store && x2==CW-1 && t2==T-1) rows<=rows+1'b1;
    end
endmodule
