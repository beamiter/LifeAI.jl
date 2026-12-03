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
