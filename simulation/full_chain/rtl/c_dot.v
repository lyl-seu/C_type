`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

// 双输入数位递推。若 A' = 2A+a、B' = 2B+b，则本拍乘积为 4AB+2Ba+A'b。
// 保存每路两个前缀及一份行和，无需为每条连接常驻一个并行乘法器。
module c_dot #(  // 模块用于计算单个前向神经元或转置矩阵的一列。
    parameter integer N = 30,  // 支持本网络的三种扇入规模。
    parameter RELU = 1  // 前向启用非负截断，反传保留符号。
)(  // 声明时钟、输入数位和输出数位。
    input wire clk,  // 各级寄存器共用上升沿。
    input wire reset,  // 同步清除有效标志。
    input wire valid,  // 一次连续输入八个有效数位。
    input wire [2:0] plane,  // 当前输入在字内的位置。
    input wire [N-1:0] ap, an,  // 激活量或误差的正负数位。
    input wire [N-1:0] bp, bn,  // 同步读取的权重双轨。
    input wire bias_p, bias_n,  // 反传时两条偏置轨均接零。
    output reg out_valid,  // 输出数位在本周期有效。
    output reg [2:0] out_plane,  // 标记发出数位的次序。
    output reg out_p, out_n,  // 提供给下游的寄存后双轨。
    output reg linear  // 完整行和严格处于开区间时允许反传。
);  // 行点积接口声明完毕。
    localparam integer GROUPS = (N+4)/5;  // 每组最多五路并行求和。
    // 输入越多，未收低位的误差上界越大。五十路必须收全八位再确定单位位。
    localparam [2:0] LEAD = N == 1 ? 3'd3 : (N <= 3 ? 3'd4 : (N <= 9 ? 3'd5 : (N <= 30 ? 3'd6 : 3'd7)));  // 从零计数，按并行路数决定首位选取时刻。
    wire signed [12:0] term [0:GROUPS*5-1];  // 每条连接的交叉项先扩展至分组求和宽度。
    genvar i, g;  // 明确划分乘积递推和分组求和。
    generate  // 静态展开各路的正负选通。
        for (i=0; i<GROUPS*5; i=i+1) begin : lane  // 每个槽位对应一对输入前缀。
            if (i < N) begin : real_lane  // 仅实际输入分配前缀寄存器。
                reg signed [8:0] prev_a, prev_b;  // 保留前一数位处理后的整数前缀。
                wire signed [10:0] aa = plane == 0 ? 11'sd0 : $signed({prev_a[8],prev_a,1'b0});  // 将激活前缀左移一位并保留符号。
                wire signed [10:0] bb = plane == 0 ? 11'sd0 : $signed({prev_b[8],prev_b,1'b0});  // 权重前缀按相同步长扩展。
                wire signed [10:0] next_a = ap[i] ? aa+11'sd1 : (an[i] ? aa-11'sd1 : aa);  // 合入激活量当前数位。
                wire signed [10:0] next_b = bp[i] ? bb+11'sd1 : (bn[i] ? bb-11'sd1 : bb);  // 若正在更新权重，仍只读取本拍所需的一位。
                wire signed [10:0] cross_a = ap[i] ? bb : (an[i] ? -bb : 11'sd0);  // 通过数位选择计算两倍旧权重前缀乘新激活位。
                wire signed [10:0] cross_b = bp[i] ? next_a : (bn[i] ? -next_a : 11'sd0);  // 新权重位作用于已合并本位的激活前缀。
                wire signed [10:0] contribution = cross_a + cross_b;  // 合成该连接的交叉项。
                assign term[i] = {{2{contribution[10]}},contribution};  // 显式保留负交叉项的符号位。
                always @(posedge clk) begin  // 存储下一拍使用的两个前缀。
                    if (valid) begin  // 空闲时维持输入状态。
                        prev_a <= next_a[8:0];  // 保留足以容纳八个有符号数位的宽度。
                        prev_b <= next_b[8:0];  // 下一次计算从已消费的权重位继续。
                    end  // 结束有效前缀采集条件。
                end  // 结束本路的前缀寄存过程。
            end else begin : padding  // 未满五路的末组使用常量。
                assign term[i] = 13'sd0;  // 空槽位对分组和没有贡献。
            end  // 结束有效槽位与补零槽位选择。
        end  // 结束行内各路输入展开。
    endgenerate  // 结束有符号交叉项阵列。
    reg signed [12:0] group_sum [0:GROUPS-1];  // 五路最大幅值不超过二千五百四十五。
    generate  // 在连接阵列与行累加器之间插入一级寄存。
        for (g=0; g<GROUPS; g=g+1) begin : groups  // 同拍收集五路交叉项。
            always @(posedge clk) begin  // 对每个小组独立寄存。
                if (valid) begin  // 仅接受输入有效的数位。
                    group_sum[g] <= (term[5*g]+term[5*g+1]) + (term[5*g+2]+term[5*g+3]) + term[5*g+4];  // 合并两对子和与末路。
                end  // 结束该组求和使能判断。
            end  // 结束五路求和寄存过程。
        end  // 结束并行小组实例展开。
    endgenerate  // 结束分组求和流水级。
    reg q_valid;  // 将有效窗口与分组寄存器对齐。
    reg [2:0] q_plane;  // 延迟后的输入位号。
    reg signed [9:0] q_bias;  // 本拍偏置位乘同尺度的常数一。
    reg signed [21:0] acc, increment;  // 二十二位容纳最多五十路归一化输入的乘积与偏置之和。
    integer j;  // 行求和的静态循环变量。
    always @* begin  // 汇合本层全部小组以及本位偏置。
        increment = {{12{q_bias[9]}},q_bias};  // 将偏置位符号扩展后作为求和初值。
        for (j=0; j<GROUPS; j=j+1) begin  // 合并所有已寄存的小组和。
            increment = increment + $signed({{9{group_sum[j][12]}},group_sum[j]});  // 每次相加前对齐行和宽度。
        end  // 结束小组求和循环。
    end  // 结束行增量组合计算。
    wire signed [21:0] total = q_plane == 0 ? increment : (acc <<< 2) + increment;  // 两个输入各左移一位，旧乘积须乘四。
    reg emitting;  // 选位窗口独立于前端的输入窗口。
    reg [2:0] index;  // 当前待送的输出位号。
    wire [3:0] remaining = 4'd7 - {1'b0,LEAD} - {1'b0,index};  // 扩展一位区分剩余位数为零和已完成收数。
    wire [2:0] left = remaining[3] ? 3'd0 : remaining[2:0];  // 收全后不再移位，五十路从首位起即使用完整行和。
    wire signed [21:0] scaled = acc <<< {left,1'b0};  // 将当前完整或部分行和对齐到十四位小数。
    wire signed [21:0] rounded = (scaled + (scaled[21] ? 22'sd63 : 22'sd64)) >>> 7;  // 负数半格也远离零舍入。
    wire digit_p, digit_n;  // 尚未经过末级寄存器的选位结果。

    // 把当前点积的高位直接交给下游，低位随剩余输入逐拍修正。
    c_digit #(.RELU(RELU)) select_digit (  // 为本行独立维持选位前缀。
        .clk(clk), .valid(emitting), .plane(index),  // 同步当前输出位号。
        .estimate(rounded[15:0]), .pos(digit_p), .neg(digit_n)  // 送入舍入值并取回其当前正负位。
    );  // 结束点积结果选位器连接。

    always @(posedge clk) begin  // 分别推进输入、行和及输出的有效窗口。
        if (reset) begin  // 清空待发数位，首个有效输入将重建所有数据前缀。
            q_valid <= 0;  // 取消未使用的分组结果。
            emitting <= 0;  // 停止内部数位选择。
            out_valid <= 0;  // 禁止下一级误采残留输出。
            linear <= 0;  // 清除上一样本激活区间。
            index <= 0;  // 初始化下一次输出的单位位。
            out_plane <= 0;  // 外部位号回到零。
            out_p <= 0;  // 复位输出正轨。
            out_n <= 0;  // 复位输出负轨。
        end else begin  // 正常运行时各级通过本级有效信号推进。
            q_valid <= valid;  // 与分组加法寄存保持相同延迟。
            if (valid) begin  // 接受当前输入位及偏置。
                q_plane <= plane;  // 缓存本位编号供行累加使用。
                q_bias <= bias_p ? (10'sd1 <<< plane) : (bias_n ? (-10'sd1 <<< plane) : 10'sd0);  // 依照递推尺度添加偏置。
            end  // 结束偏置与位号缓存。
            if (q_valid) begin  // 处理到达行累加器的小组结果。
                acc <= total;  // 保存当前输入前缀的实值乘积和。
                if (q_plane == 7) begin  // 最后一位到达后得到精确的激活范围。
                    linear <= total > 0 && total < 16384;  // 以截断和舍入前的真值处理两个边界。
                end  // 结束精确区间判决。
            end  // 结束行累加器使能判断。
            if (q_valid && q_plane == LEAD) begin  // 达到本扇入的最少前瞻数位。
                emitting <= 1;  // 从下一拍开始输出高位。
                index <= 0;  // 新行首位从单位位开始。
            end else if (emitting) begin  // 后续数位连续输出。
                index <= index + 1'b1;  // 前进到下一个更低的数位。
                if (index == 7) emitting <= 0;  // 八个数位后关闭本行选位窗口。
            end  // 结束点积发数控制分支。
            out_valid <= emitting;  // 有效信号与输出双轨同拍寄存。
            out_plane <= index;  // 保存下游对应的位号。
            out_p <= digit_p;  // 正轨输出经寄存切断跨层组合路径。
            out_n <= digit_n;  // 负轨与正轨保持逐拍一致。
        end  // 结束正常运行和复位选择。
    end  // 结束点积流水控制时序过程。
endmodule  // 结束双轨数位点积模块。
