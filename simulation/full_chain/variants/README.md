# 十路输入的 MSDF 全链路训练 · C 版

[三组网络共用时间轴的波形](../../../build/full_chain/variants/compare.png)

## 仿真结果

以第一张样本实际被接收的上升沿为第 0 拍，装载初始模型的时间单独计算。第一张的训练用时从接收算到首层最后一个参数位写完。连续启动间隔从第一张接收算到第二张接收。每张样本都使用上一张已经更新的参数。

| 网络 | 参数数 | 连续启动间隔 | 单张训练 | 单张预测 | 新旧同时读写 | 第一次交接中观察的偏置 |
|---|---:|---:|---:|---:|---|---|
| 10-3-1 | 37 | 33 拍 | 38 拍 | 24 拍 | 第 34–38 拍 | 地址 31，40 → 31 |
| 10-6-3-2 | 95 | 49 拍 | 54 拍 | 32 拍 | 第 50–54 拍 | 地址 60，40 → 39 |
| 10-50-1 | 601 | 36 拍 | 41 拍 | 27 拍 | 第 37–41 拍 | 地址 500，40 → 41 |

两组单隐藏层网络直接连接首层与输出层。各神经元并行计算，50 路合并时要多收低位以避免错误地提前送出高位。10-50-1 的启动间隔比 10-3-1 多 3 拍。10-6-3-2 多一层前向计算和一段反传。这里的 10 ns 是仿真时钟，尚未进行硬件综合、布线或实测频率验证。

### 看波形

| 网络 | 整网和交接 | 原始数据 |
|---|---|---|
| 10-3-1 | [整网](../../../build/full_chain/variants/10-3-1/overview.png) · [交接放大](../../../build/full_chain/variants/10-3-1/overlap.png) | [VCD](../../../build/full_chain/variants/10-3-1/full_train.vcd) · [逐拍表](../../../build/full_chain/variants/10-3-1/edges.csv) · [仿真记录](../../../build/full_chain/variants/10-3-1/run.log) |
| 10-6-3-2 | [整网](../../../build/full_chain/variants/10-6-3-2/overview.png) · [交接放大](../../../build/full_chain/variants/10-6-3-2/overlap.png) | [VCD](../../../build/full_chain/variants/10-6-3-2/full_train.vcd) · [逐拍表](../../../build/full_chain/variants/10-6-3-2/edges.csv) · [仿真记录](../../../build/full_chain/variants/10-6-3-2/run.log) |
| 10-50-1 | [整网](../../../build/full_chain/variants/10-50-1/overview.png) · [交接放大](../../../build/full_chain/variants/10-50-1/overlap.png) | [VCD](../../../build/full_chain/variants/10-50-1/full_train.vcd) · [逐拍表](../../../build/full_chain/variants/10-50-1/edges.csv) · [仿真记录](../../../build/full_chain/variants/10-50-1/run.log) |

- 三组均在分数输出的最后 4 拍启动反传。每层收到误差后第 4 拍开始写新权重，同时继续用旧权重的剩余数位反传。
- 第一层写第 3 位时，第二张读取第 0 位。相同地址先写后读，相隔 3 拍。新旧样本在 5 个上升沿同时读写。图中位号 0 代表最高位。
- 整网图按上升沿采样，完成信号取该沿更新后的值。放大图保留原始跳变时刻，每格右侧上升沿执行该格的读写。地址只在对应读写信号为高时有效。
- 在波形查看器中可观察 clk、accept、w1、write_idx、write_pair、f1、read_idx、read_pair、both 和 done。数位编码 10、01、00 分别为 +1、−1、0。10-3-1、10-6-3-2 和 10-50-1 的第一张分别在 415、995 和 6055 ns 接收。

### 数值检查

| 网络 | 训练 | 只预测 | 逐张比对的参数值 | 连续交接次数 |
|---|---:|---:|---:|---:|
| 10-3-1 | 41 | 15 | 2,072 | 37 |
| 10-6-3-2 | 41 | 15 | 5,320 | 37 |
| 10-50-1 | 45 | 17 | 37,262 | 40 |
| 总计 | 127 | 47 | 44,654 | 114 |

原工程软件使用种子 20261215 生成每组前 8 张输入、初始参数、分数和更新结果。另用 Python 整字模型逐张交叉核对。额外样本覆盖激活边界及其两侧、正负抵消、冻结预测、连续更新和上游停顿。50 路网络还覆盖同号满幅与低位抵消。全部 174 张的输出和参数比较通过。本次使用合成样本，未测试真实数据集分类精度。

## 使用源码

三个固定入口分别为 [full_train_10_3_1](rtl/full_train_10_3_1.v)、[full_train_10_6_3_2](rtl/full_train_10_6_3_2.v) 和 [full_train_10_50_1](rtl/full_train_10_50_1.v)。任选一个入口，加上 [c_train10.v](rtl/c_train10.v) 和上级 rtl 目录的 c_digit.v、c_dot.v、c_layer.v、c_weight.v，共六个设计文件。测试台单独放在 tb 下。

| 网络 | 各层起始地址 | 末地址 | 标签及分数 |
|---|---|---:|---|
| 10-3-1 | 0、33 | 36 | 1 位目标，9 位分数 |
| 10-6-3-2 | 0、66、87 | 94 | 2 位独热标签，两组 9 位分数 |
| 10-50-1 | 0、550 | 600 | 1 位目标，9 位分数 |

复位同步高有效，首次使用或训练中断后要装载完整初值。load 为高时按 address 和 load_word 写入，先逐行装权重，再装该层偏置。输入 sample 的低九位是第一个特征。数值范围为 −128 到 128，实数尺度为 1/128，学习率为 1/4。start 和 ready 同时为高时接收当前样本。train 为零时只预测。done 按接收顺序给出每张的完成通知，此时读取 scores。等所有已提交样本的 done 返回后再装入另一组参数。

## 复现

在仓库或解压目录的根目录执行下列命令。需要 Python 3.9 及以上、Icarus Verilog 和 vvp。使用 --lint 时额外需要 Verilator。绘图需要 Pillow 和中文字体。每组固定输入已随包附带，无需联网。

~~~sh
python3 -B simulation/full_chain/variants/run.py --lint
python3 -B simulation/full_chain/variants/draw.py
~~~

单独运行某组时两条命令均可加 --name 10-3-1、--name 10-6-3-2 或 --name 10-50-1。单组包只含所选模型，运行时需带对应的 --name。--out 可另选输出目录。Windows 上可用 Ubuntu 子系统跑仿真，再在带微软雅黑字体的 Windows Python 中画图。

~~~powershell
wsl.exe -d Ubuntu --exec python3 -B simulation/full_chain/variants/run.py --lint
python -B simulation/full_chain/variants/draw.py
~~~

每个结果目录的 measured.json 汇总实际波形测量值，edges.csv 为逐拍表。仿真端按样本比对全部参数和输出，分析脚本再从原始波形独立检查前向、反传、读写窗口和每一次交接。
