`timescale 1ns / 1ps

module memory_buffers #(
    parameter integer DATA_W = 16,
    parameter integer BRAM_DEPTH = 1024,
    parameter integer URAM_DEPTH = 8192
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire [DATA_W-1:0]    wr_data,
    input  wire                 wr_en,
    input  wire [$clog2(BRAM_DEPTH)-1:0] bram_addr,
    input  wire [$clog2(URAM_DEPTH)-1:0] uram_addr,
    output reg  [DATA_W-1:0]    bram_q,
    output reg  [DATA_W-1:0]    uram_q
);
    (* ram_style = "block" *) reg [DATA_W-1:0] bram_mem [0:BRAM_DEPTH-1];
    (* ram_style = "ultra" *) reg [DATA_W-1:0] uram_mem [0:URAM_DEPTH-1];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bram_q <= {DATA_W{1'b0}};
            uram_q <= {DATA_W{1'b0}};
            for (i = 0; i < 16; i = i + 1) begin
                bram_mem[i] <= i;
                uram_mem[i] <= i + 16;
            end
        end else begin
            if (wr_en) begin
                bram_mem[bram_addr] <= wr_data;
                uram_mem[uram_addr] <= wr_data + 1'b1;
            end
            bram_q <= bram_mem[bram_addr];
            uram_q <= uram_mem[uram_addr];
        end
    end
endmodule
