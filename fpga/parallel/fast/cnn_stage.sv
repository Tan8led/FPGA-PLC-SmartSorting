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
    // Gate saturation/pooling and addresses to completed dots.
    reg [8*L-1:0] activated;
    reg committed;
    reg [5:0] xc,yc;
    reg [TW-1:0] tc;
    always @(posedge clk) begin
        committed<=rst_n && !start && v2;
        if(v2) begin xc<=x2; yc<=y2; tc<=t2; end
    end
    function automatic [7:0] clip(input signed [31:0] v);
        clip=v[31] ? 8'd0 : ((v >>> SHIFT)>127 ? 8'd127 : (v >>> SHIFT));
    endfunction
    if(L==5 && P==1) begin: bank_5_1
        reg signed [31:0] accum[0:L-1];
        reg signed [15:0] product[0:L*P-1];
        always @(posedge clk) begin
            if(vd) begin
                product[0] <= $signed(pd[0+:8]) * $signed(wd[0+:8]);
                product[1] <= $signed(pd[0+:8]) * $signed(wd[8+:8]);
                product[2] <= $signed(pd[0+:8]) * $signed(wd[16+:8]);
                product[3] <= $signed(pd[0+:8]) * $signed(wd[24+:8]);
                product[4] <= $signed(pd[0+:8]) * $signed(wd[32+:8]);
            end
            if(v1) begin
                accum[0] <= (first1 ? $signed(bm[0+:32]) : accum[0]) + product[0];
                accum[1] <= (first1 ? $signed(bm[32+:32]) : accum[1]) + product[1];
                accum[2] <= (first1 ? $signed(bm[64+:32]) : accum[2]) + product[2];
                accum[3] <= (first1 ? $signed(bm[96+:32]) : accum[3]) + product[3];
                accum[4] <= (first1 ? $signed(bm[128+:32]) : accum[4]) + product[4];
            end
        end
        if(FC) begin
            for(genvar i=0;i<L;i=i+1) assign logits[i*32+:32]=accum[i];
        end else begin
            always @(posedge clk) if(v2) begin
                activated[0+:8] <= clip(accum[0]);
                activated[8+:8] <= clip(accum[1]);
                activated[16+:8] <= clip(accum[2]);
                activated[24+:8] <= clip(accum[3]);
                activated[32+:8] <= clip(accum[4]);
            end
        end
    end
    if(L==8 && P==1) begin: bank_8_1
        reg signed [31:0] accum[0:L-1];
        reg signed [15:0] product[0:L*P-1];
        always @(posedge clk) begin
            if(vd) begin
                product[0] <= $signed(pd[0+:8]) * $signed(wd[0+:8]);
                product[1] <= $signed(pd[0+:8]) * $signed(wd[8+:8]);
                product[2] <= $signed(pd[0+:8]) * $signed(wd[16+:8]);
                product[3] <= $signed(pd[0+:8]) * $signed(wd[24+:8]);
                product[4] <= $signed(pd[0+:8]) * $signed(wd[32+:8]);
                product[5] <= $signed(pd[0+:8]) * $signed(wd[40+:8]);
                product[6] <= $signed(pd[0+:8]) * $signed(wd[48+:8]);
                product[7] <= $signed(pd[0+:8]) * $signed(wd[56+:8]);
            end
            if(v1) begin
                accum[0] <= (first1 ? $signed(bm[0+:32]) : accum[0]) + product[0];
                accum[1] <= (first1 ? $signed(bm[32+:32]) : accum[1]) + product[1];
                accum[2] <= (first1 ? $signed(bm[64+:32]) : accum[2]) + product[2];
                accum[3] <= (first1 ? $signed(bm[96+:32]) : accum[3]) + product[3];
                accum[4] <= (first1 ? $signed(bm[128+:32]) : accum[4]) + product[4];
                accum[5] <= (first1 ? $signed(bm[160+:32]) : accum[5]) + product[5];
                accum[6] <= (first1 ? $signed(bm[192+:32]) : accum[6]) + product[6];
                accum[7] <= (first1 ? $signed(bm[224+:32]) : accum[7]) + product[7];
            end
        end
        if(FC) begin
            for(genvar i=0;i<L;i=i+1) assign logits[i*32+:32]=accum[i];
        end else begin
            always @(posedge clk) if(v2) begin
                activated[0+:8] <= clip(accum[0]);
                activated[8+:8] <= clip(accum[1]);
                activated[16+:8] <= clip(accum[2]);
                activated[24+:8] <= clip(accum[3]);
                activated[32+:8] <= clip(accum[4]);
                activated[40+:8] <= clip(accum[5]);
                activated[48+:8] <= clip(accum[6]);
                activated[56+:8] <= clip(accum[7]);
            end
        end
    end
    if(L==16 && P==1) begin: bank_16_1
        reg signed [31:0] accum[0:L-1];
        reg signed [15:0] product[0:L*P-1];
        always @(posedge clk) begin
            if(vd) begin
                product[0] <= $signed(pd[0+:8]) * $signed(wd[0+:8]);
                product[1] <= $signed(pd[0+:8]) * $signed(wd[8+:8]);
                product[2] <= $signed(pd[0+:8]) * $signed(wd[16+:8]);
                product[3] <= $signed(pd[0+:8]) * $signed(wd[24+:8]);
                product[4] <= $signed(pd[0+:8]) * $signed(wd[32+:8]);
                product[5] <= $signed(pd[0+:8]) * $signed(wd[40+:8]);
                product[6] <= $signed(pd[0+:8]) * $signed(wd[48+:8]);
                product[7] <= $signed(pd[0+:8]) * $signed(wd[56+:8]);
                product[8] <= $signed(pd[0+:8]) * $signed(wd[64+:8]);
                product[9] <= $signed(pd[0+:8]) * $signed(wd[72+:8]);
                product[10] <= $signed(pd[0+:8]) * $signed(wd[80+:8]);
                product[11] <= $signed(pd[0+:8]) * $signed(wd[88+:8]);
                product[12] <= $signed(pd[0+:8]) * $signed(wd[96+:8]);
                product[13] <= $signed(pd[0+:8]) * $signed(wd[104+:8]);
                product[14] <= $signed(pd[0+:8]) * $signed(wd[112+:8]);
                product[15] <= $signed(pd[0+:8]) * $signed(wd[120+:8]);
            end
            if(v1) begin
                accum[0] <= (first1 ? $signed(bm[0+:32]) : accum[0]) + product[0];
                accum[1] <= (first1 ? $signed(bm[32+:32]) : accum[1]) + product[1];
                accum[2] <= (first1 ? $signed(bm[64+:32]) : accum[2]) + product[2];
                accum[3] <= (first1 ? $signed(bm[96+:32]) : accum[3]) + product[3];
                accum[4] <= (first1 ? $signed(bm[128+:32]) : accum[4]) + product[4];
                accum[5] <= (first1 ? $signed(bm[160+:32]) : accum[5]) + product[5];
                accum[6] <= (first1 ? $signed(bm[192+:32]) : accum[6]) + product[6];
                accum[7] <= (first1 ? $signed(bm[224+:32]) : accum[7]) + product[7];
                accum[8] <= (first1 ? $signed(bm[256+:32]) : accum[8]) + product[8];
                accum[9] <= (first1 ? $signed(bm[288+:32]) : accum[9]) + product[9];
                accum[10] <= (first1 ? $signed(bm[320+:32]) : accum[10]) + product[10];
                accum[11] <= (first1 ? $signed(bm[352+:32]) : accum[11]) + product[11];
                accum[12] <= (first1 ? $signed(bm[384+:32]) : accum[12]) + product[12];
                accum[13] <= (first1 ? $signed(bm[416+:32]) : accum[13]) + product[13];
                accum[14] <= (first1 ? $signed(bm[448+:32]) : accum[14]) + product[14];
                accum[15] <= (first1 ? $signed(bm[480+:32]) : accum[15]) + product[15];
            end
        end
        if(FC) begin
            for(genvar i=0;i<L;i=i+1) assign logits[i*32+:32]=accum[i];
        end else begin
            always @(posedge clk) if(v2) begin
                activated[0+:8] <= clip(accum[0]);
                activated[8+:8] <= clip(accum[1]);
                activated[16+:8] <= clip(accum[2]);
                activated[24+:8] <= clip(accum[3]);
                activated[32+:8] <= clip(accum[4]);
                activated[40+:8] <= clip(accum[5]);
                activated[48+:8] <= clip(accum[6]);
                activated[56+:8] <= clip(accum[7]);
                activated[64+:8] <= clip(accum[8]);
                activated[72+:8] <= clip(accum[9]);
                activated[80+:8] <= clip(accum[10]);
                activated[88+:8] <= clip(accum[11]);
                activated[96+:8] <= clip(accum[12]);
                activated[104+:8] <= clip(accum[13]);
                activated[112+:8] <= clip(accum[14]);
                activated[120+:8] <= clip(accum[15]);
            end
        end
    end
    if(L==16 && P==2) begin: bank_16_2
        reg signed [31:0] accum[0:L-1];
        reg signed [15:0] product[0:L*P-1];
        always @(posedge clk) begin
            if(vd) begin
                product[0] <= $signed(pd[0+:8]) * $signed(wd[0+:8]);
                product[1] <= $signed(pd[0+:8]) * $signed(wd[8+:8]);
                product[2] <= $signed(pd[0+:8]) * $signed(wd[16+:8]);
                product[3] <= $signed(pd[0+:8]) * $signed(wd[24+:8]);
                product[4] <= $signed(pd[0+:8]) * $signed(wd[32+:8]);
                product[5] <= $signed(pd[0+:8]) * $signed(wd[40+:8]);
                product[6] <= $signed(pd[0+:8]) * $signed(wd[48+:8]);
                product[7] <= $signed(pd[0+:8]) * $signed(wd[56+:8]);
                product[8] <= $signed(pd[0+:8]) * $signed(wd[64+:8]);
                product[9] <= $signed(pd[0+:8]) * $signed(wd[72+:8]);
                product[10] <= $signed(pd[0+:8]) * $signed(wd[80+:8]);
                product[11] <= $signed(pd[0+:8]) * $signed(wd[88+:8]);
                product[12] <= $signed(pd[0+:8]) * $signed(wd[96+:8]);
                product[13] <= $signed(pd[0+:8]) * $signed(wd[104+:8]);
                product[14] <= $signed(pd[0+:8]) * $signed(wd[112+:8]);
                product[15] <= $signed(pd[0+:8]) * $signed(wd[120+:8]);
                product[16] <= $signed(pd[8+:8]) * $signed(wd[128+:8]);
                product[17] <= $signed(pd[8+:8]) * $signed(wd[136+:8]);
                product[18] <= $signed(pd[8+:8]) * $signed(wd[144+:8]);
                product[19] <= $signed(pd[8+:8]) * $signed(wd[152+:8]);
                product[20] <= $signed(pd[8+:8]) * $signed(wd[160+:8]);
                product[21] <= $signed(pd[8+:8]) * $signed(wd[168+:8]);
                product[22] <= $signed(pd[8+:8]) * $signed(wd[176+:8]);
                product[23] <= $signed(pd[8+:8]) * $signed(wd[184+:8]);
                product[24] <= $signed(pd[8+:8]) * $signed(wd[192+:8]);
                product[25] <= $signed(pd[8+:8]) * $signed(wd[200+:8]);
                product[26] <= $signed(pd[8+:8]) * $signed(wd[208+:8]);
                product[27] <= $signed(pd[8+:8]) * $signed(wd[216+:8]);
                product[28] <= $signed(pd[8+:8]) * $signed(wd[224+:8]);
                product[29] <= $signed(pd[8+:8]) * $signed(wd[232+:8]);
                product[30] <= $signed(pd[8+:8]) * $signed(wd[240+:8]);
                product[31] <= $signed(pd[8+:8]) * $signed(wd[248+:8]);
            end
            if(v1) begin
                accum[0] <= (first1 ? $signed(bm[0+:32]) : accum[0]) + product[0] + product[16];
                accum[1] <= (first1 ? $signed(bm[32+:32]) : accum[1]) + product[1] + product[17];
                accum[2] <= (first1 ? $signed(bm[64+:32]) : accum[2]) + product[2] + product[18];
                accum[3] <= (first1 ? $signed(bm[96+:32]) : accum[3]) + product[3] + product[19];
                accum[4] <= (first1 ? $signed(bm[128+:32]) : accum[4]) + product[4] + product[20];
                accum[5] <= (first1 ? $signed(bm[160+:32]) : accum[5]) + product[5] + product[21];
                accum[6] <= (first1 ? $signed(bm[192+:32]) : accum[6]) + product[6] + product[22];
                accum[7] <= (first1 ? $signed(bm[224+:32]) : accum[7]) + product[7] + product[23];
                accum[8] <= (first1 ? $signed(bm[256+:32]) : accum[8]) + product[8] + product[24];
                accum[9] <= (first1 ? $signed(bm[288+:32]) : accum[9]) + product[9] + product[25];
                accum[10] <= (first1 ? $signed(bm[320+:32]) : accum[10]) + product[10] + product[26];
                accum[11] <= (first1 ? $signed(bm[352+:32]) : accum[11]) + product[11] + product[27];
                accum[12] <= (first1 ? $signed(bm[384+:32]) : accum[12]) + product[12] + product[28];
                accum[13] <= (first1 ? $signed(bm[416+:32]) : accum[13]) + product[13] + product[29];
                accum[14] <= (first1 ? $signed(bm[448+:32]) : accum[14]) + product[14] + product[30];
                accum[15] <= (first1 ? $signed(bm[480+:32]) : accum[15]) + product[15] + product[31];
            end
        end
        if(FC) begin
            for(genvar i=0;i<L;i=i+1) assign logits[i*32+:32]=accum[i];
        end else begin
            always @(posedge clk) if(v2) begin
                activated[0+:8] <= clip(accum[0]);
                activated[8+:8] <= clip(accum[1]);
                activated[16+:8] <= clip(accum[2]);
                activated[24+:8] <= clip(accum[3]);
                activated[32+:8] <= clip(accum[4]);
                activated[40+:8] <= clip(accum[5]);
                activated[48+:8] <= clip(accum[6]);
                activated[56+:8] <= clip(accum[7]);
                activated[64+:8] <= clip(accum[8]);
                activated[72+:8] <= clip(accum[9]);
                activated[80+:8] <= clip(accum[10]);
                activated[88+:8] <= clip(accum[11]);
                activated[96+:8] <= clip(accum[12]);
                activated[104+:8] <= clip(accum[13]);
                activated[112+:8] <= clip(accum[14]);
                activated[120+:8] <= clip(accum[15]);
            end
        end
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
        wire [$clog2(T*OW)-1:0] col=(xc>>1)*T+tc;
        wire [L*8-1:0] pairmax=vmax(left[tc],activated);
        always @(posedge clk) if(committed) begin
            if(!xc[0]) left[tc]<=activated;
            else if(!yc[0]) upper[col]<=pairmax;
        end
        assign packed_out=vmax(pairmax,upper[col]);
        assign dest=(yc>>1)*OW+(xc>>1);
        assign store=committed && xc[0] && yc[0];
    end else begin: direct
        assign packed_out=activated;
        assign dest=yc*OW+xc;
        assign store=committed;
    end
    if(!FC) begin: buffers
        assign logits=0;
        for(genvar j=0;j<T;j=j+1) begin: bank
            reg [L*8-1:0] mem [0:OW*OW-1];
            reg [L*8-1:0] q;
            always @(posedge clk) begin
                if(store && tc==j) mem[dest]<=packed_out;
                if(next_rd) q<=mem[next_addr[AW-1:0]];
            end
            assign features[j*8*L+:8*L]=q;
        end
    end else assign features=0;
    always @(posedge clk) begin
        if(!rst_n || start) rows<=0;
        else if(store && xc==CW-1 && tc==T-1) rows<=rows+1'b1;
    end
endmodule
