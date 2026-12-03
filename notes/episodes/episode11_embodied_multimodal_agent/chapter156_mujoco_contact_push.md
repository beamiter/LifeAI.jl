# Chapter 156 — MuJoCo 接触推物与双任务验收

LifeAI.jl 的相机闭环现在覆盖末端到达与接触推物。推物场景的圆盘有两个无驱动滑动自由度。只有 MuJoCo 记录到推杆与圆盘的有效接触，且圆盘中心与目标的距离不超过 40 mm 时，仿真才报告成功。原有到达场景继续以末端进入 25 mm 目标圈计分。两类场景共享 IPC 和安全工具。 [MuJoCo 接触计算](https://mujoco.readthedocs.io/en/stable/computation.html#collision-detection)

推物策略每步读取新画面。Qwen3-VL 针对圆盘和目标各输出一个定位框，Julia 在框周边的有界区域用 RGB 像素细化中心，并按相机标定更新规划。对位用圆盘和推杆半径检查规划线段的净空。第二步沿目标方向接触推动。控制器只生成已有安全工具的参数，回合提供幂等键。脚本在运行时用原始画面和模型回复重算决策，并核对动作审计。 [接触策略](../../../src/agent/mujoco_push_policy.jl) [CUDA 验收](../../../scripts/verify_mujoco_visual_push_cuda.jl)

## DSW 实测

2026-12-01 使用 Julia 1.12.6、MuJoCo 3.11.0 和 RTX PRO 5000 Blackwell。模型为 Qwen3-VL-2B-Instruct BF16。相机输出 96×96 RGB，模型定位输入由同一画面最近邻放大至 384×384。

| 任务 | Qwen3-VL 成功 | 实际执行动作 |
| --- | ---: | ---: |
| 末端到达 | 9/9 | 9 |
| 接触推物 | 3/3 | 6 |

同一工作区的复测覆盖九个到达布局，其中六个为固定留出布局。推物的三个布局分别向右、向左、向上移动圆盘，每个回合执行两步。以下距离由相机标定换算，任务成败由 MuJoCo 判定。

| 推物布局 | RGB 基准动作 | RGB 基准终点误差（mm） | 模型动作 | 模型终点误差（mm） |
| --- | ---: | ---: | ---: | ---: |
| `push01` | 2 | 22.59 | 2 | 22.59 |
| `push02` | 2 | 23.23 | 2 | 23.23 |
| `push03` | 2 | 26.32 | 2 | 25.48 |

无接触对照中，推杆绕开圆盘并抵达距目标约 5.82 mm 的位置。圆盘位移为零，回合保持失败。联锁对照在第一次对位后阻止推物，仿真停在第 1 步，前后画面摘要一致。两条探针均写入零条记忆，三个成功的模型推物回合各写入一条。 [CPU 验收](../../../scripts/verify_mujoco_visual_push.jl)

459 项相关 CPU 回归通过，其中 101 项验证推物规划与工具参数。既有真实相机 CPU 到达基准再通过 6/6，联锁通过。各回合均通过轨迹与安全审计。Episode 11 于 2026-12-01 完成固定仿真布局的验收。

## 复现

`MUJOCO_PYTHON` 指向已安装 `mujoco==3.11.0` 的 Python。

```bash
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
julia --startup-file=no --project=. -O1 --threads=4 \
  scripts/verify_mujoco_visual_push.jl /tmp/lifeai-push-cpu.json "$MUJOCO_PYTHON"
julia --startup-file=no --project=. -O1 --threads=4 \
  scripts/verify_mujoco_visual_push_cuda.jl "$QWEN_MODEL_DIR" /tmp/lifeai-push-cuda.json "$MUJOCO_PYTHON"
julia --startup-file=no --project=. -O1 --threads=4 \
  scripts/verify_mujoco_visual_vla_cuda.jl "$QWEN_MODEL_DIR" /tmp/lifeai-reach-cuda.json "$MUJOCO_PYTHON" --grounded
```

仓库收录了 Blackwell 的[模型推物报告](../../../benchmark_results/embodied_vla/mujoco/grounded-push.json)、[模型到达报告](../../../benchmark_results/embodied_vla/mujoco/grounded-reach.json)和 [RGB 推物与联锁对照](../../../benchmark_results/embodied_vla/mujoco/rgb-push.json)。DSW 存档路径与 SHA-256 如下。

- CUDA 推物 `/jfs/application/user/bgl/models/lifeai-oracles/mujoco-grounded-push.DobxwY80/summary.json`，SHA-256 `c8b31751259f647335a1d21f41bceac3123555d2802fe2fba8f6c50a8e4e1b69`
- RGB 推物与联锁 `/jfs/application/user/bgl/models/lifeai-oracles/mujoco-visual-push.00vyrlj0/summary.json`，SHA-256 `f7318cf0fede0db767da88d87822e387e786067a38fb3db74732cdd07604ef9f`
- CUDA 到达复测 `/jfs/application/user/bgl/models/lifeai-oracles/mujoco-grounded-push.DobxwY80/reach-cuda-regression.json`，SHA-256 `54f9bd0ca755e10ef219368c57fb69747db20066ecad1c60ccd4abd0657ed6cb`
