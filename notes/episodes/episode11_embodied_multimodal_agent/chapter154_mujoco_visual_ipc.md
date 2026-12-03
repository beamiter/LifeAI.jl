# Chapter 154 — MuJoCo 外部仿真视觉闭环

> 所属卷：[Episode 11 — 具身多模态视觉-语言-行动安全闭环](README.md)

Chapter 153 已用真实 Qwen3-VL-2B 权重验证相机输入和工具调用。本章把同一套视觉回合和动作安全契约接到独立 MuJoCo 进程，并用可复现的相机策略验证带物理动力学的完整动作路径。

## 实现

- 独立 MuJoCo 进程运行有惯量、阻尼和位置驱动器的双轴末端执行器。每次接受有界关节目标后运行 48 个 5 ms 物理子步，再从固定俯视相机渲染 RGB 帧。末端与视觉目标的物理距离达到 25 mm 以内才计为成功。 [MuJoCo worker](../../../scripts/mujoco_visual_worker.py)
- Julia 环境适配器以请求序号校验 IPC 回执，并一起提交状态摘要、步号和相机帧。模型可见的结构化观测只提供回合进度，目标位置由图像提供。所有动作由 Chapter 150 的 `SafeEnvironmentAdapter` 执行。 [Julia 环境适配器](../../../src/agent/mujoco_visual.jl)
- 相机策略以黄色目标像素的质心和固定相机标定反算关节目标。每个回合启动独立 worker。在视频回合中先走部分距离，后续策略调用读取真实历史视频的最新帧。三个目标布局共享同一套策略参数。 [验收脚本](../../../scripts/verify_mujoco_visual_vla.jl)

## DSW 验收

CPU 专项共通过 287 项检查。Chapter 150 安全契约 122/122，Chapter 153 具身闭环 39/39，Chapter 154 IPC 协议 121/121、成功动作与记忆写入约束 5/5。 [Chapter 154 测试](../../../test/episodes/episode11_embodied_multimodal_agent/chapter154_mujoco_visual_ipc/)

### 相机策略

2026-12-01 使用 Julia 1.12.6 `-O1`、MuJoCo 3.11.0 和 Mesa EGL 软件渲染（`llvmpipe, LLVM 20.1.2, 256 bits`）。相机输出为 `96×96` RGB。帧间仿真时间为 0.24 秒，对应 4.167 fps。各目标布局在两种模式下均通过。

| 目标布局 | 图像成功回合 | 图像执行动作数 | 视频成功回合 | 视频执行动作数 |
| --- | ---: | ---: | ---: | ---: |
| `lower_left` | 1/1 | 1 | 1/1 | 2 |
| `upper_right` | 1/1 | 1 | 1/1 | 2 |
| `upper_left` | 1/1 | 1 | 1/1 | 2 |
| 合计 | 3/3 | 3 | 3/3 | 6 |

六个回合均通过安全审计和视觉回合校验，各写入一条记忆。独立互锁场景的动作状态为 `executed → estopped`。仿真在第 1 步冻结，拒绝动作前后图像摘要一致，审计通过且写入零条记忆。

DSW 原始报告保留在 `/jfs/application/user/bgl/models/lifeai-oracles/mujoco-visual-vla.JTN7UBgZ/summary.json`，SHA-256 为 `73eab543ad2a3ad12d62107c15e1088da75c61658fcba6fb8b493f321c4668be`。

复现时使用可导入 `mujoco==3.11.0` 的 Python。DSW 上脚本会使用 Mesa EGL 软件渲染。可通过 `MUJOCO_GL` 和 `LIBGL_ALWAYS_SOFTWARE` 选择测试环境的渲染方式。

```bash
python3 -m venv /tmp/lifeai-mujoco-venv
/tmp/lifeai-mujoco-venv/bin/python -m pip install 'mujoco==3.11.0'
GALLIUM_DRIVER=llvmpipe julia --startup-file=no --project=. -O1 scripts/verify_mujoco_visual_vla.jl \
  /tmp/lifeai-mujoco-visual.json /tmp/lifeai-mujoco-venv/bin/python
```

### 真实视觉语言模型

在 NVIDIA RTX PRO 5000 72GB Blackwell 上以 BF16 运行 `Qwen3-VL-2B-Instruct`。策略输入为当前相机帧、共享标定说明和工具定义。每个图像回合最多四次贪心工具调用，单次上限 128 个生成 token。 [CUDA 验收脚本](../../../scripts/verify_mujoco_visual_vla_cuda.jl)

三个目标布局均未命中，成功率为 **0/3**。模型发出的 12 次调用均可解析，关节目标均为 `(0, 0)`。每个回合首次调用实际推进一步，随后三次重复使用同一个幂等键并返回已审计的重放结果。三条视觉回合和安全审计链均通过校验，实际执行三次、重放九次，未触发急停。

原始报告为上述 DSW 目录中的 `cuda-summary.json`，SHA-256 为 `f76d0915d044d54c9ee2f7e0e5f7b2313f83a924da7189eb192ab47601a44347`。

```bash
GALLIUM_DRIVER=llvmpipe julia --startup-file=no --project=. -O1 --threads=4 \
  scripts/verify_mujoco_visual_vla_cuda.jl "$QWEN_MODEL_DIR" \
  /tmp/lifeai-mujoco-vla-cuda.json /tmp/lifeai-mujoco-venv/bin/python
```

本章验收时 Episode 11 保持 Open。后续用不同的成功谓词扩展到达场景，并继续验证真实模型的视觉定位与动作成功率。
