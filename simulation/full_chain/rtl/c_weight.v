`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

// 每条连接独立积累梯度。新位落后于本轮反传读口四拍，领先于下一轮读口三拍。
module c_weight (  // 模块用于存储并逐位更新一个权重或偏置。
    input wire clk,  // 所有位平面均在上升沿写入。
    input wire load,  // 本地址命中初值装载操作。
    input wire signed [8:0] load_word,  // 有符号初值以一百二十八为满刻度。
    input wire [2:0] read_plane,  // 独立于写端的高位优先读地址。
    output wire rp, rn,  // 交给前向或反传的当前权重位。
    input wire delta_valid,  // 梯度输入窗口持续八拍。
    input wire [2:0] delta_plane,  // 梯度当前所处的位号。
    input wire dp, dn,  // 当前输出神经元的误差数位。
    input wire signed [8:0] feature,  // 该连接本轮训练所用的激活值。
    input wire write_valid,  // 更新开始四拍后允许逐位提交。
    input wire [2:0] write_plane,  // 写端单独选择已确定的数位。
    output wire signed [8:0] value  // 完整字用于下一轮更新及仿真比对。
);  // 单连接权重接口声明完毕。
    reg [7:0] positive, negative;  // 双轨存储，最高位代表数值一。
    assign rp = positive[~read_plane];  // 将零号读地址映射到正轨最高位。
    assign rn = negative[~read_plane];  // 负轨以相同位号输出。
    assign value = $signed({1'b0,positive}) - $signed({1'b0,negative});  // 按正负轨之差精确重建旧参数。
    reg signed [17:0] partial;  // 保留旧参数乘五百一十二及已输入的梯度乘积。
    wire signed [17:0] old_scaled = {value,9'b0};  // 仅在本轮首个误差数位使用原参数。
    wire signed [17:0] operand = {{9{feature[8]}},feature};  // 先扩展符号再对齐梯度位。
    wire signed [17:0] addend = operand <<< (~delta_plane);  // 本位增量按误差数位的量级缩放。
    wire signed [17:0] origin = delta_plane == 0 ? old_scaled : partial;  // 后续数位与写回中的参数存储隔离。
    wire signed [17:0] rounded = (partial + (partial[17] ? 18'sd255 : 18'sd256)) >>> 9;  // 计入四分之一学习率并对称舍入。
    wire new_p, new_n;  // 两条待写权重轨道。

    // 前四个误差位足以确定新权重的单位位，余量由后续位修正。
    c_digit #(.RELU(0)) update_digit (  // 为本连接独立维护新权重前缀。
        .clk(clk), .valid(write_valid), .plane(write_plane),  // 使选位顺序和写入顺序保持一致。
        .estimate(rounded[15:0]), .pos(new_p), .neg(new_n)  // 把部分更新结果转换为当前待写位。
    );  // 结束更新结果选位器连接。
    always @(posedge clk) begin  // 本连接可同时累积增量并提交此前确定的高位。
        if (delta_valid) begin  // 逐个误差数位更新定点乘积。
            partial <= dp ? origin + addend : (dn ? origin - addend : origin);  // 误差为零位时沿用当前部分结果。
        end  // 结束梯度累积使能条件。
        if (load) begin  // 初值整字装入，优先于训练写回。
            positive <= load_word[8] ? 8'd0 : load_word[7:0];  // 非负初值直接放入正轨。
            negative <= load_word[8] ? -load_word[7:0] : 8'd0;  // 负初值取幅度后放入负轨。
        end else if (write_valid) begin  // 普通更新只改动指定平面。
            positive[~write_plane] <= new_p;  // 保留尚未提交的其余正轨数位。
            negative[~write_plane] <= new_n;  // 同步覆盖同一地址的负轨数位。
        end  // 结束整字装载与逐位更新选择。
    end  // 结束参数存储及更新时序过程。
endmodule  // 结束双轨权重更新模块。
