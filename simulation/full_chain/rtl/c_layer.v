`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

module c_layer #(  // 模块用于汇合本层的前向、反传和独立更新三条数据通路。
    parameter integer N = 30,  // 本层特征数。
    parameter integer M = 30,  // 本层神经元数。
    parameter integer BASE = 0,  // 全网参数表内的层起始地址。
    parameter FIRST = 0  // 第一层无需向输入端再传播梯度。
)(  // 层间流接口均使用八拍双轨格式。
    input wire clk, reset,  // 时钟与同步复位分发至本层。
    input wire load,  // 全网空闲时允许装入参数。
    input wire [15:0] address,  // 行优先权重之后紧跟本层偏置。
    input wire signed [8:0] load_word,  // 初始参数字。
    input wire fv,  // 前向输入数位有效。
    input wire [2:0] fi,  // 前向输入位号。
    input wire [N-1:0] xp, xn,  // 来自前一层的双轨特征。
    output wire av,  // 下一层的特征接收使能。
    output wire [2:0] ai,  // 激活量当前输出位号。
    output wire [M-1:0] ap, an,  // 激活结果正轨和负轨。
    output wire [M-1:0] linear,  // 各输出神经元的精确导数判断。
    input wire dv,  // 误差输入同时启动反传及更新。
    input wire [2:0] di,  // 当前传入的误差位号。
    input wire [M-1:0] dp, dn,  // 已乘本层导数的误差双轨。
    output wire bv,  // 传播至上一层的误差有效窗口。
    output wire [2:0] bi,  // 传往上一层的误差位号。
    output wire [N-1:0] ep, en,  // 转置点积输出的误差双轨。
    output wire we,  // 物理权重写使能。
    output wire [2:0] wi,  // 同层所有权重同步写入的数位。
    output wire [9*(N+1)*M-1:0] snapshot  // 展开后的本层参数供验证端读取。
);  // 层间接口声明完毕。
    localparam integer W = N*M;  // 连接的总数，偏置在此地址之后。
    wire [W+M-1:0] read_p, read_n;  // 本拍从所有双轨参数单元读出的位。
    wire [2:0] ri = fv ? fi : di;  // 前向与反传窗口互斥，首层仅使用前向读口。
    reg [3:0] write_delay;  // 延迟四拍后将确定的高位逐一提交。
    reg [11:0] plane_delay;  // 保存四个未抵达写端的误差位号。
    assign we = write_delay[3] && !reset;  // 复位时取消尚未执行的写入。
    assign wi = plane_delay[11:9];  // 用延迟的误差位号顺序寻址写端。
    always @(posedge clk) begin  // 每层由本层误差驱动写回窗口。
        if (reset) begin  // 清空所有待提交的数位标志。
            write_delay <= 0;  // 阻止复位后产生残留写脉冲。
            plane_delay <= 0;  // 清除写端位号队列。
        end else begin  // 推进窗口及对应地址。
            write_delay <= {write_delay[2:0],dv};  // 延迟本层误差有效信号。
            plane_delay <= {plane_delay[8:0],di};  // 写地址和有效标志经历相同延迟。
        end  // 结束写端复位选择。
    end  // 结束写回窗口控制过程。

    wire signed [8:0] feature [0:N];  // 本轮更新使用的激活量及偏置常数。
    assign feature[N] = 9'sd128;  // 偏置等价于输入常数一。
    genvar c, r, t, k;  // 列、行、转置及参数索引。
    generate  // 按输入通道共享激活量的历史寄存器。
        for (c=0; c<N; c=c+1) begin : gen_history  // 每列独立拼回原样本的激活量。
            reg signed [8:0] history, saved;  // 新前向与上一次更新使用不同寄存器。
            wire signed [8:0] shifted = fi == 0 ? 9'sd0 : history <<< 1;  // 首位直接开始新样本的记录。
            always @(posedge clk) begin  // 按前向和更新的各自使能保存数据。
                if (fv) history <= xp[c] ? shifted+9'sd1 : (xn[c] ? shifted-9'sd1 : shifted);  // 以双轨差恢复整数值。
                if (dv && di == 0) saved <= history;  // 误差首位冻结本轮输入供剩余七位使用。
            end  // 结束输入与更新的分开存储。
            assign feature[c] = di == 0 ? history : saved;  // 后续更新不受新样本输入覆盖的影响。
        end  // 结束所有输入通道的历史寄存器展开。
        for (k=0; k<W+M; k=k+1) begin : gen_bank  // 每条连接与每个偏置均可同时更新。
            localparam integer ROW = k < W ? k/N : k-W;  // 偏置索引从最后一行权重之后重新计数。
            localparam integer COL = k < W ? k%N : N;  // 偏置选中常数输入。

            // 同一个参数单元将已经写好的数位直接提供给后继样本。
            c_weight cell_weight (  // 实例化一条连接的存储及梯度累加器。
                .clk(clk), .load(load && {16'd0,address} == BASE+k), .load_word(load_word),  // 扩展全局地址后仅命中一个装载目标。
                .read_plane(ri), .rp(read_p[k]), .rn(read_n[k]),  // 同步选取前向或转置矩阵需要的数位。
                .delta_valid(dv), .delta_plane(di), .dp(dp[ROW]), .dn(dn[ROW]),  // 由所在行广播误差。
                .feature(feature[COL]), .write_valid(we), .write_plane(wi),  // 使用所在列的激活量和本层写回节拍。
                .value(snapshot[9*k+:9])  // 将当前整字映射到参数检查总线。
            );  // 结束单参数存储单元连接。
        end  // 结束权重及偏置矩阵展开。
    endgenerate  // 结束本层激活历史与参数阵列生成。

    wire [M-1:0] forward_valid;  // 所有前向行共享输入节拍。
    wire [2:0] forward_idx [0:M-1];  // 每一行产生相同的输出位号。
    assign av = forward_valid[0];  // 用第零行的有效标志驱动下一级。
    assign ai = forward_idx[0];  // 同步转发激活输出位号。
    generate  // 按输出行实现并行前向点积。
        for (r=0; r<M; r=r+1) begin : gen_forward  // 每个神经元对应一行权重。

            // 前向读取权重行以及此行末端的独立偏置。
            c_dot #(.N(N), .RELU(1)) forward (  // 实现带限幅激活的前向神经元。
                .clk(clk), .reset(reset), .valid(fv), .plane(fi),  // 传入前一层数位窗口。
                .ap(xp), .an(xn), .bp(read_p[r*N+:N]), .bn(read_n[r*N+:N]),  // 取出本行全部参数位。
                .bias_p(read_p[W+r]), .bias_n(read_n[W+r]),  // 将偏置作为额外输入。
                .out_valid(forward_valid[r]), .out_plane(forward_idx[r]),  // 记录该行的输出窗口。
                .out_p(ap[r]), .out_n(an[r]), .linear(linear[r])  // 发往下一层并保存反传开关。
            );  // 结束前向行点积连接。
        end  // 结束各前向神经元展开。
        if (FIRST) begin : gen_input  // 输入层外侧无需反向传播。
            assign bv = 0;  // 封闭输入端反传窗口。
            assign bi = 0;  // 空闲反传位号恒为零。
            assign ep = 0;  // 输入之外没有正向误差目的端。
            assign en = 0;  // 输入之外没有负向误差目的端。
        end else begin : gen_reverse  // 隐藏层之间和输出端需要转置点积。
            wire [N-1:0] back_valid, unused_gate;  // 反传结果允许为负，无需再次激活。
            wire [2:0] back_idx [0:N-1];  // 每列的反向输出数位编号。
            assign bv = back_valid[0];  // 取第零列作为反传同步标志。
            assign bi = back_idx[0];  // 各列同步发出同一位号。
            for (c=0; c<N; c=c+1) begin : gen_col  // 每个输入通道对应一列转置点积。
                wire [M-1:0] col_p, col_n;  // 聚合各行相同列号的权重位。
                for (t=0; t<M; t=t+1) begin : gen_transpose  // 仅通过布线完成下标转置。
                    assign col_p[t] = read_p[t*N+c];  // 从原矩阵相应行读取正轨。
                    assign col_n[t] = read_n[t*N+c];  // 从原矩阵相应行读取负轨。
                end  // 结束该列的转置连接。

                // 反传与同层更新并行，读出的旧位始终领先于覆盖该位的写操作。
                c_dot #(.N(M), .RELU(0)) backward (  // 生成前一层所需的有符号反馈。
                    .clk(clk), .reset(reset), .valid(dv), .plane(di),  // 本层误差到达即启动。
                    .ap(dp), .an(dn), .bp(col_p), .bn(col_n),  // 将误差与转置权重逐位相乘。
                    .bias_p(1'b0), .bias_n(1'b0),  // 反向传播不引入偏置项。
                    .out_valid(back_valid[c]), .out_plane(back_idx[c]),  // 本列计算完成后直接向前一层发数。
                    .out_p(ep[c]), .out_n(en[c]), .linear(unused_gate[c])  // 输出不带激活限制的误差双轨。
                );  // 结束反向列点积连接。
            end  // 结束转置误差输出列展开。
        end  // 结束有无反传单元的结构选择。
    endgenerate  // 结束前向和反向点积网络生成。
endmodule  // 结束独立数位层模块。
