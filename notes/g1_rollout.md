# G1 连续行走与落脚评测

LifeAI 的 Julia Watch Your Step 策略在 DSW 上通过 18 个浮动基座 MuJoCo 行走回合。每一类地形使用 6 个固定初态，按种子变化起点、朝向和前进速度指令（0.60–0.85 m/s）。终点在起点前方 2 m，限时 6 秒，允许左右偏离中心线 1 m。骨盆离地不足 0.35 m 或倾角超过 70° 计为跌倒。 [逐回合数据](../benchmark_results/g1_mujoco_rollout/summary.json)

| 地形 | 完成 | 跌倒 | 可比较的完整摆动 | 平均落脚误差 |
| --- | ---: | ---: | ---: | ---: |
| 平地 | 6/6 | 0 | 76 | 3.90 cm |
| 三级台阶，每级升高 4 cm | 6/6 | 0 | 79 | 3.12 cm |
| 单次下降 8 cm | 6/6 | 0 | 80 | 4.11 cm |

误差取离地时 FPM 对该脚下一落点的预测，与下一次实际触地时同侧踝关节体原点在离地时骨盆坐标系中的 XY 距离。接触力模长超过 1 N 记为触地。统计量只使用有起止事件且持续至少两个控制周期的摆动。台阶前沿位于 x = 0.50、0.85、1.20 m，下降沿位于 x = 0.65 m。

## 运行与复核

评测使用官方 TGI 的 29 关节 G1 MJCF、由 Watch Your Step 演示权重转换得到的 `demo.safetensors` 和 MuJoCo 3.3.7。MuJoCo 负责物理积分，每 5 ms 刷新受力矩上限约束的关节 PD 控制。Julia 每 20 ms 更新一次动作。传感器使用与平面或台阶表面一致的解析高度、无噪声本体状态和躯干位姿。 [G1 XML](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi/src/tgi/assets/g1_kinematics.xml) · [原策略及执行器参数](https://github.com/leggedrobotics/foothold-prediction-model/tree/284555bddc9ef4817d82be0a3f6491fbe7a32af4)

```bash
python scripts/g1_mujoco_rollout.py g1_kinematics.xml demo.safetensors rollout-dir --julia julia
python scripts/verify_g1_rollout.py rollout-dir
```

原始 DSW 轨迹保存在 `/jfs/application/user/bgl/models/lifeai-oracles/g1-wys-rollout.yPoV6vxe/replay/trajectory.jsonl`，SHA-256 为 `d996b9518bb8c255eeaf3ec1b2157d2cefad210fe4621a4f5665d91a9f626ea1`。独立复核从原始位姿、FPM 输出和接触力重新计算了全部落脚误差、终止条件和汇总结果。同机重复运行的 3,307 组状态、动作、接触和力完全一致。

每条记录含地形、种子、回合、控制步、状态转移、当前和上步动作、速度指令与下一状态下两脚的世界系接触力。状态和动作按 MJCF 关节顺序排列，四元数按 `wxyz` 排列。每类地形种子 0–3 的 12 个完整回合划入训练集（2,153 步），种子 4–5 的 6 个完整回合划入留出集（1,154 步），用于连续预测评测。

## TGI 八步预测

在同一份 MuJoCo 轨迹上，用 12 个训练回合拟合 Julia 接触冲量世界模型。这个小数据实验使用 96 个固定 SiLU 隐藏特征，岭回归拟合接触概率、法向力、自由运动增量及常量广义力响应。训练只使用单步标签。预测时给定实测动作序列，第一帧后由模型递推状态和地形特征。DSW 保存了可重载的参数和归一化统计量。官方大规模在线策略训练属于另一项实验。

6 个留出回合共提供 140 个互不重叠的八步窗口，每个窗口覆盖 0.16 秒。下表给出窗口末端骨盆三维位置的均方根距离，以及 29 个关节角度的均方根误差。匀速基线从相同初始状态积分初始速度。 [完整指标](../benchmark_results/g1_mujoco_rollout/tgi-eight-step.json)

| 地形 | 窗口数 | TGI 骨盆位置 | 匀速骨盆位置 | TGI 关节角 | 匀速关节角 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 平地 | 46 | 4.80 mm | 19.48 mm | 0.0203 rad | 0.1853 rad |
| 三级台阶 | 46 | 10.50 mm | 18.05 mm | 0.0502 rad | 0.1930 rad |
| 单次下降 | 48 | 7.80 mm | 22.78 mm | 0.0391 rad | 0.1858 rad |

```bash
julia -O1 --project=. scripts/evaluate_g1_tgi_rollout.jl g1_kinematics.xml \
  rollout-dir/trajectory.jsonl rollout-dir/tgi-eight-step.json rollout-dir/tgi-offline-model.jls
```

运行时从同目录的 `summary.json` 读取地形剖面、控制周期与关节顺序，并核对 XML 和原始轨迹的 SHA-256。DSW 的 `replay` 目录包含这次评测的报告和 `tgi-offline-model.jls`。

## 接触、垂直受力与状态漂移

用原来的 12 个训练回合拟合模型，留出种子 4 和 5 的 6 个回合。每个窗口从已经观察过一次接触力的状态开始，首个起点比上面的八步基准晚一个控制周期。每一步输入对应的记录动作，机器人状态由模型自己递推。接触标签取动作执行后同一只脚的世界系合力模长是否超过 1 N。接触概率用 Brier 分数衡量，即概率与二元标签之间的平均平方误差。垂直力误差为两只脚世界系 Z 方向的平均绝对误差。

32 步后，模型有时把正在支撑身体的脚预测得过高。原模型在 962 个滚动窗口中漏报 465 次接触。其中 363 次在实测状态下脚底间隙小于 4 cm，而递推状态的间隙达到或超过 4 cm。此时几何门控会把接触概率限制到 0.5 以下。用修正模型后，总漏报降到 179 次，上述情形降到 81 次。

### 拟合与选择

[拟合脚本](../scripts/fit_g1_tgi_motion.jl)用训练轨迹生成 32 步预测。输入中加入递推产生的状态偏差，让运动预测层学习逐步回到实测轨迹。拟合时冻结隐藏特征、接触概率、力与力矩预测参数。只重新估计自由运动增量和广义力对状态变化的影响。

在训练集内部轮流留出一个种子，每折拟合 9 个回合，验证 3 个回合。共 447 个验证窗口。所有候选按第 1、8、32 步的骨盆位置、关节角、接触 Brier 分数和垂直力四项误差与原模型的比值计算几何平均。单步位置和关节角均方根误差的增幅均须在 5% 以内。

第一轮的 20% 和 50% 递推样本权重均未满足单步条件。第二轮向下扩展权重范围，22 个候选中有 7 个符合条件。最终选择递推样本占总拟合权重 2.5%，每次修正 12.5% 的偏差。这个选择来自训练集内部的验证结果。留出集曾用于识别原模型的长期漂移，未参与拟合或候选评分。

### 留出集结果

下表中每个指标均按原模型 → 修正模型列出，数值越低越好。32 步是 0.64 秒。

| 窗口 | 起点数 | 骨盆位置 RMS（毫米） | 关节角 RMS（弧度） | 接触 Brier | 垂直力 MAE（牛顿） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单步 | 1,148 | 1.288 → 1.287 | 0.00746 → 0.00743 | 0.0394 → 0.0394 | 30.82 → 30.82 |
| 8 步不重叠 | 140 | 8.50 → 7.98 | 0.0387 → 0.0330 | 0.0539 → 0.0520 | 47.36 → 44.79 |
| 32 步不重叠 | 33 | 43.15 → 32.64 | 0.1734 → 0.0754 | 0.2271 → 0.0994 | 100.93 → 72.02 |
| 32 步滚动 | 962 | 47.31 → 28.49 | 0.1775 → 0.0770 | 0.2408 → 0.1049 | 97.23 → 62.62 |

![G1 递推模型的误差随时域变化。32 步时的位置误差从 47.3 降至 28.5 毫米。](../benchmark_results/g1_mujoco_rollout/tgi-contact-motion.svg)

[绘图脚本](../scripts/plot_g1_tgi_motion.py)直接读取仓库中的对照报告，使用 Python 标准库生成 SVG。

按相同的 962 个起点比较，32 步时脚底间隙与实测状态计算值的平均绝对差从 36.66 mm 降到 16.27 mm。三类地形和两个留出种子上的接触 Brier 分数都降低了。修正后，台阶仍是误差最大的地形，Brier 为 0.1441。落地瞬间仍是最难的阶段，81 个脚部样本的 Brier 为 0.3631。8 步不重叠窗口的接触漏报从 9 次增至 10 次。

滚动窗口高度重叠，不能按 962 个独立样本推断泛化能力。录制的动作序列带有行走策略的状态反馈。仅使用训练集拟合当前和上一步动作的线性回归，在 32 步滚动窗口终点的接触 Brier 为 0.0323，垂直力 MAE 为 20.3 N，比两个世界模型更准。该对照只输出接触和力，无法生成机器人状态。这里的结果属于动作已知的离线预测，尚未验证使用预测状态闭环执行策略的效果。

### 复现

设置 `XML` 和 `TRACE` 指向同一个 G1 机器人文件及轨迹。轨迹同目录要有原始 `summary.json`。比较脚本使用 Python 3.10 以上与 NumPy，独立核对每个预测终点、划分、动作对照、四折选取过程和分项汇总。Julia 拟合时使用单线程 BLAS。

```sh
mkdir original corrected
export OPENBLAS_NUM_THREADS=1
julia --startup-file=no -O1 --project=. scripts/evaluate_g1_tgi_contacts.jl "$XML" "$TRACE" original/contacts.json original/forecasts.jsonl
julia --startup-file=no -O1 --project=. scripts/fit_g1_tgi_motion.jl "$XML" "$TRACE" corrected/contacts.json corrected/forecasts.jsonl corrected/model.jls
python3 scripts/compare_g1_tgi_motion.py "$TRACE" original corrected comparison.json
```

[逐项对照与训练集选取记录](../benchmark_results/g1_mujoco_rollout/tgi-contact-motion.json)。DSW 目录 `/jfs/application/user/bgl/models/lifeai-oracles/g1-tgi-horizons.zaO6WUba/` 保存原模型预测、两轮选择和独立复核日志。最终模型为其中的 `refined/model.jls`，SHA-256 为 `c3649d1e47a0011c6a73d1c50ac75a40edf1b1ca3488a1590063590a88459349`。

在 DSW 新进程中重新加载冻结运动模型，在原轨迹上重算全部 6,263 个终点。预测文件和汇总文件与拟合时逐字节相同。预测 SHA-256 为 `ba840899fd276db0ce2d74eb2c15935d4dc632190dfaef5e487ec645c4a38638`，汇总为 `e2f35f60fd9feacf624e10a7dfbf6fe785ba3f5dfccf25f678291047d62f37ef`。

## 固定模型后的新种子复验

在选定并保存上述模型之后，用种子 6–11 重新生成三种地形上的 18 个留出回合。原先用于检查漂移的种子 4、5 没有进入此轮训练或测试。机器人、控制器、地形、控制周期和 MuJoCo 3.3.7 均保持一致。校验器逐条确认了 12 个训练回合的 2,153 次转移完全相同。修正模型直接从已记录哈希的检查点恢复，未重新选取参数。

行走策略完成了全部 18 个新仿真回合，共 3,221 次转移，无跌倒。平地、三级台阶和下落地形分别观察到 74、75、74 次完整摆动，平均落脚误差分别为 3.59、3.16、3.46 cm。运动模型使用这些轨迹离线打分，行走策略在仿真中使用的是实测状态。

| 预测终点 | 窗口 | 骨盆位置 RMS（毫米） | 关节角 RMS（弧度） | 接触 Brier | 垂直力 MAE（牛顿） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单步 | 3,203 | 1.240 → 1.248 | 0.00739 → 0.00738 | 0.0388 → 0.0388 | 31.04 → 31.04 |
| 8 步不重叠 | 396 | 8.72 → 7.86 | 0.0376 → 0.0307 | 0.0597 → 0.0564 | 45.49 → 43.07 |
| 32 步不重叠 | 90 | 55.01 → 28.04 | 0.1817 → 0.0777 | 0.2572 → 0.0990 | 101.54 → 62.88 |
| 32 步滚动 | 2,645 | 56.19 → 29.23 | 0.1870 → 0.0751 | 0.2522 → 0.0984 | 102.09 → 61.83 |

32 步不重叠窗口的骨盆位置 RMS 降低 49.0%，关节角 RMS 降低 57.2%。单步骨盆位置 RMS 上升 0.67%。32 步滚动窗口的接触 Brier 在三个地形和六个新种子上均降低。已知动作的线性对照在该组上的 Brier 为 0.0286，垂直力 MAE 为 19.33 N，仍优于两个运动模型的接触和力输出。滚动窗口相互重叠，测试只改变了初态和速度指令的采样种子。

### 复现独立留出集

用 `DEMO` 指定行走策略的 safetensors 权重，用 `ORIGINAL` 指定原始轨迹和 `summary.json` 所在目录。保持单线程 BLAS。只加载自己生成或信任的 Julia 序列化检查点，`MODEL_SHA256` 使用生成时独立保存的哈希。

```sh
python3 scripts/g1_mujoco_rollout.py "$XML" "$DEMO" new-seeds --julia julia --test-seeds 6 7 8 9 10 11
python3 scripts/verify_g1_rollout.py new-seeds --training-reference "$ORIGINAL"
julia -O1 --project=. scripts/evaluate_g1_tgi_frozen.jl "$XML" new-seeds/trajectory.jsonl \\
  corrected/model.jls "$MODEL_SHA256" frozen
python3 scripts/compare_g1_tgi_motion.py new-seeds/trajectory.jsonl frozen/original frozen/corrected frozen/comparison.json
```

[17,274 个预测终点的独立对照](../benchmark_results/g1_mujoco_rollout/tgi-frozen-seeds.json)。DSW 原始记录、Python 依赖版本、轨迹和检查点哈希位于 `/jfs/application/user/bgl/models/lifeai-oracles/g1-tgi-new-seeds.5KfRKXkp/`。新轨迹的 SHA-256 为 `ccdee3fa5f38f377fd5d5929087c2de6d6f7f1b28ac93984efeadc64e4ba0862`。


### 冻结运动模型的第二次复验

在新的种子 12–23 上，使用同一冻结运动检查点，重新对齐 35,883 个终点。[逐项记录](../benchmark_results/g1_mujoco_rollout/tgi-motion-confirmation.json) 与下文动作估计器使用同一批轨迹。

| 窗口 | 终点数 | 骨盆位置 RMS（毫米） | 关节角 RMS（弧度） | 接触 Brier | 垂直力 MAE（牛顿） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单步 | 6,616 | 1.215 → 1.231 | 0.00693 → 0.00697 | 0.0386 → 0.0386 | 30.16 → 30.16 |
| 8 步不重叠 | 812 | 8.12 → 7.53 | 0.03683 → 0.03064 | 0.0491 → 0.0472 | 46.34 → 43.17 |
| 32 步不重叠 | 191 | 48.67 → 29.34 | 0.17596 → 0.07303 | 0.2462 → 0.0725 | 100.01 → 60.44 |
| 32 步滚动 | 5,500 | 54.15 → 27.92 | 0.18542 → 0.07179 | 0.2464 → 0.0909 | 100.55 → 61.51 |

在 191 个不重叠的长窗口上，接触漏报从 101 次降至 18 次。单步骨盆位置 RMS 则上升 1.28%，关节角 RMS 上升 0.61%。本次两组各 35,883 个终点独立复算通过。修正模型在 DSW 上分批恢复，恢复后的预测文件与中断前保留的 15,954,898 字节逐字节相同。

## 从记录动作估计双脚接触和垂直力

在已记录的行走控制序列上，只读相邻两次动作就能得到有用的接触估计。这里单独训练四个输出，分别为左右脚接触概率和两个世界坐标系垂直力。这个估计器不修改 TGI 的状态更新、接触门或物理作用力。预测第 32 步时，它能读到第 31、32 步的反馈动作。若起点处没有后续动作，下面的成绩不能用于判断自主预测能力。

### 训练与冻结

训练数据仍为种子 0–3 的 12 个仿真回合，共 2,153 次转移。在四折验证中，同一个种子的三种地形一并留出，每折分别估计均值和标准差。验证从每段轨迹的第二次转移开始，共 2,141 个目标。基线将当前和上一次动作拼接，拟合标准化线性岭回归，正则系数 0.01。28 个候选覆盖单次动作、两次动作、差分、绝对值、二次项和高斯核。两个指标都不高于基线的候选才有资格入选。按两个误差比的几何平均值最小选取，平局取先出现者。

选中的核岭回归使用 87 个输入，依次为两组 29 维动作及其差。核函数为 `exp(-0.5 * mean((x - y).^2))`，对角正则项为 `1e-5 * n`。估计的接触概率截断到 [0, 1]，垂直力下限为 0。四折 Brier 从 0.02837 降至 0.02188，垂直力平均绝对误差从 20.46 降至 11.88 N。独立 NumPy 复算全部候选并选择了同一组参数。最终用全部训练数据拟合一次，冻结后再生成种子 12–23 的轨迹。

### 新种子确认

三种地形上的 36 个新仿真回合全部完成。6,652 次转移中，每个回合的第一个目标只提供初始观测，实际核对 6,616 对双脚输出。下表用同一组预测对齐 TGI 的窗口终点。滚动窗口有重叠，各行会重复使用某些转移，不能相加当作独立样本。

| 窗口 | 终点数 | 接触 Brier，线性 → 核 | 垂直力 MAE，线性 → 核（N） | 漏报，线性 → 核 | 误报，线性 → 核 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单步 | 6,616 | 0.02707 → 0.01634 | 19.09 → 9.17 | 204 → 163 | 140 → 99 |
| 8 步不重叠 | 812 | 0.02227 → 0.01529 | 19.56 → 9.83 | 15 → 19 | 16 → 10 |
| 32 步不重叠 | 191 | 0.02341 → 0.01559 | 20.44 → 9.42 | 1 → 1 | 5 → 5 |
| 32 步滚动 | 5,500 | 0.03026 → 0.01937 | 19.28 → 10.00 | 200 → 163 | 135 → 98 |

单步 Brier 降低 39.6%，垂直力 MAE 降低 51.9%，两个指标在 12 个种子和三种地形上分别都降低。32 步不重叠的 Brier 在 10 个种子上降低，垂直力 MAE 在 12 个种子上降低。固定 0.5 判别阈值时，8 步不重叠的漏报仍增加 4 次。将相同估计器的两组动作都延迟一步，单步 Brier 升至 0.05987，垂直力 MAE 升至 33.49 N，表明同步反馈动作是重要的信息来源。

[新种子的逐项对照](../benchmark_results/g1_mujoco_rollout/tgi-action-confirmation.json) 包含分地形、分种子统计及错位动作对照。[种子 6–11 的复核](../benchmark_results/g1_mujoco_rollout/tgi-action-replication.json) 共 3,203 对双脚输出，单步 Brier 从 0.02581 降至 0.01741，垂直力 MAE 从 19.13 降至 9.90 N。在这批已有轨迹的 90 个 32 步不重叠窗口上，Brier 只在 4 个种子上降低。

### 复现动作估计

沿用上文的环境、`TRACE`、`ORIGINAL`、`XML`、`DEMO` 和冻结运动模型。先运行拟合，将终端打印的 SHA-256 独立保存为 `READOUT_SHA256`。只加载可信的 Julia 序列化文件。校验程序需要 Python 3.10 以上和 NumPy。

```sh
export OPENBLAS_NUM_THREADS=1
julia -O1 --project=. scripts/fit_g1_tgi_readout.jl fit "$TRACE" actions-fit
python3 scripts/g1_mujoco_rollout.py "$XML" "$DEMO" confirm-walks \
  --julia julia --test-seeds 12 13 14 15 16 17 18 19 20 21 22 23
python3 scripts/verify_g1_rollout.py confirm-walks --training-reference "$ORIGINAL"
julia -O1 --project=. scripts/evaluate_g1_tgi_frozen.jl "$XML" confirm-walks/trajectory.jsonl \
  corrected/model.jls "$MODEL_SHA256" confirm-motion
julia -O1 --project=. scripts/fit_g1_tgi_readout.jl predict confirm-walks/trajectory.jsonl \
  actions-fit/readout.jls "$READOUT_SHA256" confirm-actions
python3 scripts/verify_g1_tgi_readout.py confirm-walks/trajectory.jsonl \
  actions-fit confirm-actions confirm-motion/corrected confirm.json
```

DSW 的实测目录为 `/jfs/application/user/bgl/models/lifeai-oracles/g1-contact-readout.EfekDm6R/`。训练行 SHA-256 为 `20ec06cea63404fc62242143dfd2b4d86eedd28c5dbe08acdb45de0226944adc`，冻结估计器为 `9a48f8cedad340d83116dd9cc51bf5ce12e49b3e79e17a11bce4ed6fe01c50bf`。独立检查程序会重新建立四折划分、拟合 28 组候选、验证每个转移的预测数值，并拒绝少行、多行、目标错位和非有限值。


### 轨迹读取内存

接触评估和动作估计只保留模型实际需要的轨迹字段。对包含 8,805 次转移的确认集，
`Base.summarysize` 从 106,563,601 降到 20,668,817 字节，减少 80.6%。
这是 Julia 中轨迹对象的大小，不含仿真环境、模型、编译器和工作缓冲区。
预热一次后，四次计时的中位数显示，完整读取从 0.192 秒增至 0.233 秒，
反复访问当前动作、前一动作、下一状态和力的耗时从 0.449 秒降到 0.222 秒。
两种表示的字段内容一致。重新拟合时，核岭回归模型和四折报告与原版本逐字节相同。新的 6,616 条动作预测也与原文件逐字节相同。

批量打包按具体字段生成专用代码。每个回合按 64 条转移分批，打包当前动作并求和，
对全体回合连续执行 20 遍。预热后交替测试四对，单次测量中位数从 435.2 ms 降到
12.8 ms，Julia 分配量从 186.6 MB 降到 20.9 MB。此计时只覆盖打包和求和。
48 个回合各取五个字段，逐位核对整个回合和非首列起始的视图，共 480 项。
DSW 逐次记录位于上述目录的 `fast.log` 和 `lean/memory.json`。

```sh
julia --project=. -e '
    include("scripts/g1_tgi_episodes.jl")
    for T in (JSON3.Object, G1ContactTransition)
        data = read_episodes(only(ARGS), T)
        println(T, "  ", Base.summarysize(data))
    end
' confirm-walks/trajectory.jsonl
```
