`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

module c_train10 #(  // 模块用于十路输入的单隐藏层或双隐藏层全链路训练。
    parameter integer H = 3,  // 第一隐藏层的神经元个数。
    parameter integer M = 0,  // 设为零时省去第二隐藏层。
    parameter integer O = 1  // 每张样本返回的分数个数。
)(  // 声明参数装载及样本训练端口。
    input wire clk,  // 全网共用时钟。
    input wire reset,  // 高电平同步清除在途操作，训练中断后应重装参数。
    input wire load,  // 全部操作完成后才能进行整字装载。
    input wire [15:0] address,  // 各层权重和偏置按顺序从零开始编号。
    input wire signed [8:0] load_word,  // 权重及偏置的有符号初始值。
    input wire start,  // 就绪时在当前上升沿提交一张样本。
    input wire train,  // 随样本保存本次是否需要更新。
    input wire [89:0] sample,  // 十个九位输入，低地址特征置于低位。
    input wire [O-1:0] target,  // 单输出直接用零或一，双输出采用独热标签。
    output wire [9*O-1:0] scores,  // 每个分数为九位，完成脉冲期间有效。
    output wire ready,  // 仅表示可以接收样本，写回尾段也可能就绪。
    output reg done  // 按接收顺序逐样本指示训练或预测完成。
);  // 顶层接口定义完毕。
    localparam integer LAST = M > 0 ? M : H;  // 末层的输入宽度由隐藏层数量决定。
    localparam integer SIZE1 = 11*H;  // 首层每个神经元拥有十个权重和一个偏置。
    localparam integer SIZE2 = (H+1)*M;  // 单隐藏层网络无需中间参数区。
    localparam integer SIZE3 = (LAST+1)*O;  // 输出层的全部参数。
    localparam integer BASE3 = SIZE1+SIZE2;  // 输出层的首个权重地址。
    localparam integer COUNT = BASE3+SIZE3;  // 网络完整参数表长度。
    reg busy, training;  // 限制下次接收并保存当前样本训练方式。
    reg [89:0] features;  // 当前输入的并行寄存器。
    reg [O-1:0] labels;  // 标签仅需保留至输出误差形成。
    reg f1;  // 第一层实际读取数位的有效窗口。
    reg [2:0] i1;  // 首层输入的数位编号。
    wire f2, f3, score_v, d3, d2, d1;  // 各级独立的实际数位有效信号。
    wire [2:0] i2, i3, si, j3, j2, j1;  // 前向及反传随数据传递的位号。
    wire w1, w2, w3;  // 各层实际逐位写使能。
    wire [2:0] k1, k2, k3;  // 各层写入数位编号。
    wire [9:0] xp, xn;  // 十路输入的正负位。
    wire [H-1:0] a1p, a1n, gate1, e1p, e1n;  // 输入与第一隐藏层的双轨信号。
    wire [LAST-1:0] a2p, a2n, gate2, e2p, e2n;  // 第二隐藏层的特征、导数和反馈。
    wire [O-1:0] sp, sn, gate3, d3p, d3n;  // 输出、导数及已门控的目标差值。
    wire [9*COUNT-1:0] snapshot;  // 按原工程的行优先地址排列所有参数。
    wire writing = load && !busy && !w1 && !reset;  // 即使已提前就绪，尾部写完前也不能重载模型。
    assign ready = !reset && !load && !busy;  // 在可进入下一次前向时对上游放行。
    wire accept = ready && start;  // 实际接收事件同时锁存特征、标签及模式。
    wire predict_end = score_v && si == 7 && !training;  // 纯预测在最后一个分数位到达时结束。
    wire update_end = w1 && k1 == 7;  // 训练完成以首层最后一个写位为准。
    always @(posedge clk) begin  // 分离新样本启动和上一张完成通知。
        if (reset) begin  // 取消未完成的计数及有效信号。
            busy <= 0;  // 复位退出后可以装载或启动。
            done <= 0;  // 中止操作不发完成脉冲。
            training <= 0;  // 关闭输出误差入口。
            f1 <= 0;  // 暂停首层读取。
            i1 <= 0;  // 首位恢复为单位位。
        end else begin  // 常规模式下每层只依赖相邻层有效信号。
            done <= predict_end || update_end;  // 较早放行下一张不会抹掉前一张的完成通知。
            if (accept) begin  // 在上升沿固定本张的输入与标签。
                features <= sample;  // 输入总线可在握手后立即改变。
                labels <= target;  // 捕获当前样本的期望结果。
                training <= train;  // 下一次预测或训练互不影响。
                busy <= 1;  // 在安全窗口前不接收后续样本。
                f1 <= 1;  // 第一层从下一拍取最高位。
                i1 <= 0;  // 新样本每次从单位位开始。
            end else if (f1) begin  // 连续八拍将输入送往第一层。
                i1 <= i1 + 1'b1;  // 前进到下一位。
                if (i1 == 7) f1 <= 0;  // 最低位读完即停用首层输入。
            end  // 结束首层输入与启动选择。
            if (predict_end || (w1 && k1 == 1)) busy <= 0;  // 下一次握手最早在写第二号位，实际读取从第三号位起并行。
        end  // 结束控制复位与运行分支。
    end  // 结束样本接收及完成通知过程。

    genvar c, o;  // 输入特征及输出通道的展开索引。
    generate  // 仅在网络输入边界将有符号整数转换为双轨。
        for (c=0; c<10; c=c+1) begin : gen_encode  // 每个特征同时选择同一个数位。
            wire [8:0] word = features[9*c+:9];  // 取对应的原始九位数。
            wire [7:0] mag = word[8] ? -word[7:0] : word[7:0];  // 使用正幅度选择当前位。
            assign xp[c] = f1 && !word[8] && mag[~i1];  // 非负数送到正轨。
            assign xn[c] = f1 && word[8] && mag[~i1];  // 负数送到负轨。
        end  // 结束全部输入特征编码。
    endgenerate  // 结束输入双轨展开。

    reg [3:0] look_valid;  // 缓存四个有效时钟以启动输出反传。
    reg [11:0] look_index;  // 保存对应四个分数位号。
    assign d3 = look_valid[3];  // 分数低位仍在输出时启动误差流。
    assign j3 = look_index[11:9];  // 反传首位对应此前接收的分数首位。
    always @(posedge clk) begin  // 维护输出端固定四拍的前瞻窗口。
        if (reset) begin  // 清空在途标签差值。
            look_valid <= 0;  // 复位后无待发送误差。
            look_index <= 0;  // 清空有效位号标记。
        end else begin  // 预测样本不产生任何误差或写回。
            look_valid <= {look_valid[2:0],score_v && training};  // 仅延迟训练样本的有效分数。
            look_index <= {look_index[8:0],si};  // 位号和误差使能保持相同延迟。
        end  // 结束输出反传使能选择。
    end  // 结束四拍前瞻标志寄存。

    wire [O-1:0] decision;  // 将各输出通道的前瞻结果连接到观察总线。
    generate  // 分别处理各通道的分数和目标差。
        for (o=0; o<O; o=o+1) begin : gen_loss  // 各通道独立做边界判定。
            reg [3:0] delay_p, delay_n;  // 对齐分数双轨和反传窗口。
            reg [8:0] decoded;  // 恢复本通道的九位分数。
            reg gate;  // 记住本张样本的导数决定。
            wire [8:0] prefix = (si == 0 ? 9'd0 : decoded << 1) + {8'd0,sp[o]} - {8'd0,sn[o]};  // 拼入本拍的正负数位之差。
            wire inside_range = prefix > 0 && prefix < 8;  // 前四位严格在零和一之间时剩余四位无法触及边界。
            wire truth = (j3 == 0) && labels[o];  // 期望值一只在单位位上出现。
            always @(posedge clk) begin  // 分数恢复及目标差对齐。
                delay_p <= {delay_p[2:0],sp[o]};  // 缓存正轨的最近四位。
                delay_n <= {delay_n[2:0],sn[o]};  // 缓存负轨的最近四位。
                if (score_v) begin  // 仅对输出有效的数位推进分数。
                    decoded <= prefix;  // 低位抵达时进一步修正分数。
                    if (si == 3) gate <= inside_range ? 1'b1 : gate3[o];  // 未决边界直接查精确行和，避免默认导数造成误更新。
                end  // 结束有效分数处理。
            end  // 结束本通道分数寄存过程。
            assign decision[o] = gate;  // 保存本通道实测导数便于验证。
            assign scores[9*o+:9] = decoded;  // 送出与原工程一致的整数分数。
            assign d3p[o] = d3 && gate && (delay_n[3] || (truth && !delay_p[3]));  // 目标减输出为正时送正轨。
            assign d3n[o] = d3 && gate && delay_p[3] && !truth;  // 正输出抵消目标后剩余的负误差。
        end  // 结束各输出通道的目标差计算。
    endgenerate  // 结束输出前瞻和反馈网络。

    // 第1层独立响应前向和反传数位，无需等待其他层写完。
    c_layer #(.N(10), .M(H), .BASE(0), .FIRST(1)) l1 (  // 第一隐藏层读取十路原始特征。
        .clk(clk), .reset(reset), .load(writing), .address(address), .load_word(load_word),  // 分发参数及装载控制。
        .fv(f1), .fi(i1), .xp(xp), .xn(xn),  // 接收输入数位及其位置。
        .av(f2), .ai(i2), .ap(a1p), .an(a1n), .linear(gate1),  // 传递激活数位并保留导数结果。
        .dv(d1), .di(j1), .dp(e1p & gate1), .dn(e1n & gate1),  // 只让激活区间内的神经元传递误差。
        .bv(), .bi(), .ep(), .en(),  // 首层不向原始输入端输出误差。
        .we(w1), .wi(k1), .snapshot(snapshot[0+:9*SIZE1])  // 接出该层独立的写使能、地址及参数检查位段。
    );  // 结束第1层全部通路连接。

    generate  // 确保单隐藏层设计只实例化两个实际运算层。
        if (M > 0) begin : gen_middle  // 双隐藏层需要独立的一层前向、反馈和更新。
            // 第2层独立响应前向和反传数位，无需等待其他层写完。
            c_layer #(.N(H), .M(M), .BASE(SIZE1), .FIRST(0)) l2 (  // 第二隐藏层使用第一隐藏层的输出。
                .clk(clk), .reset(reset), .load(writing), .address(address), .load_word(load_word),  // 分发参数及装载控制。
                .fv(f2), .fi(i2), .xp(a1p), .xn(a1n),  // 接收输入数位及其位置。
                .av(f3), .ai(i3), .ap(a2p), .an(a2n), .linear(gate2),  // 传递激活数位并保留导数结果。
                .dv(d2), .di(j2), .dp(e2p & gate2), .dn(e2n & gate2),  // 只让激活区间内的神经元传递误差。
                .bv(d1), .bi(j1), .ep(e1p), .en(e1n),  // 向前一个隐藏层传递转置点积。
                .we(w2), .wi(k2), .snapshot(snapshot[9*SIZE1+:9*SIZE2])  // 接出该层独立的写使能、地址及参数检查位段。
            );  // 结束第2层全部通路连接。
        end else begin : gen_bypass  // 单隐藏层直接将两端相连，不插入额外时钟。
            assign f3 = f2;  // 首层输出直接触发末层前向。
            assign i3 = i2;  // 末层沿用第一层激活的数位编号。
            assign a2p = a1p;  // 转发首层激活正轨。
            assign a2n = a1n;  // 转发首层激活负轨。
            assign gate2 = gate1;  // 保留首层精确导数标志。
            assign d1 = d2;  // 输出层反馈直接到达首层。
            assign j1 = j2;  // 首层沿用末层反馈的位号。
            assign e1p = e2p;  // 转发误差正轨。
            assign e1n = e2n;  // 转发误差负轨。
            assign w2 = 1'b0;  // 未配置的中间层不产生写入。
            assign k2 = 3'd0;  // 禁用的写端没有有效位号。
        end  // 结束单隐藏层与双隐藏层互连选择。
    endgenerate  // 结束可选第二隐藏层生成。

    // 输出层独立响应前向和反传数位，无需等待其他层写完。
    c_layer #(.N(LAST), .M(O), .BASE(BASE3), .FIRST(0)) l3 (  // 输出层生成一个或两个分数。
        .clk(clk), .reset(reset), .load(writing), .address(address), .load_word(load_word),  // 分发参数及装载控制。
        .fv(f3), .fi(i3), .xp(a2p), .xn(a2n),  // 接收输入数位及其位置。
        .av(score_v), .ai(si), .ap(sp), .an(sn), .linear(gate3),  // 传递激活数位并保留导数结果。
        .dv(d3), .di(j3), .dp(d3p), .dn(d3n),  // 只让激活区间内的神经元传递误差。
        .bv(d2), .bi(j2), .ep(e2p), .en(e2n),  // 向前一个隐藏层传递转置点积。
        .we(w3), .wi(k3), .snapshot(snapshot[9*BASE3+:9*SIZE3])  // 接出该层独立的写使能、地址及参数检查位段。
    );  // 结束输出层全部通路连接。
endmodule  // 结束十路输入的全链路训练模块。
