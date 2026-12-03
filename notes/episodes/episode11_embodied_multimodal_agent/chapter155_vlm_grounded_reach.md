# Chapter 155 — Qwen3-VL 相机定位与标定控制

Chapter 154 的模型直接生成关节指令，三个布局均停在零位。本章让同一模型只输出图像目标框，Julia 用固定俯视相机标定把框的中心换算为关节目标。模型收到当前图像和统一的定位提示。布局名、目标坐标和工具协议由执行端持有。

`parse_qwen3_vl_grounding_box` 从单对象或单元素数组读取归一化到 0–1000 的 `bbox_2d`。格式错误、重复字段、多个目标框和超出工作区的关节目标会被拒绝。有效坐标通过现有安全适配器执行，回合负责生成每步幂等键。每条轨迹记录原始识别响应的摘要，验收程序重新解析原文并把换算结果与动作审计核对。 [Qwen 2D 定位示例](https://github.com/QwenLM/Qwen3-VL/blob/599ce6104cab6e111f40a30e786561e41b9731ba/cookbooks/2d_grounding.ipynb)

## DSW 实测

2026-12-01 使用 Qwen3-VL-2B-Instruct BF16、NVIDIA RTX PRO 5000 Blackwell、Julia 1.12.6 和 MuJoCo 3.11.0。原始相机为 96×96 RGB。384×384 输入通过最近邻复制同一张原始画面得到。调用使用贪心生成且单次最多 128 个生成 token。到达条件由 MuJoCo 检查，末端与目标中心距离需不超过 25 mm。

| 策略 | 布局 | 到达 | 实际执行动作 |
| --- | --- | ---: | ---: |
| 模型直接调用工具（Chapter 154） | 原有 | 0/3 | 3 |
| 目标框加标定，96×96 | 原有 | 0/3 | 0 |
| 目标框加标定，384×384 | 原有 | 3/3 | 3 |
| 目标框加标定，384×384 | 固定留出 | 6/6 | 6 |

放大组每个布局执行一次动作，九个回合的轨迹、动作审计和定位收据均通过。原图组的 12 个框均能解析，但换算出的关节目标超出工作区，所有动作均被拒绝。六个留出布局在模型运行前冻结，均属于同一种到达任务。本章验收时 Episode 11 保持 Open。

CPU 回归覆盖工具解析、错误幂等键、定位框、MuJoCo IPC 和 VLA 回合，共通过 **587** 项检查。Chapter 154 的真实相机基准也再次通过，图像和视频回合合计 6/6，外部联锁阻止了第二次动作。

原始报告保存在 DSW 的 `/jfs/application/user/bgl/models/lifeai-oracles/mujoco-grounded-reach.g4xHTxV7/verified-summary.json`，SHA-256 为 `097540f9bd737c22d30ea74c07a416c938fc21a6c6772d6b667f16260418c7a5`。

## 复现

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe \
  julia --startup-file=no --project=. -O1 --threads=4 \
  scripts/verify_mujoco_visual_vla_cuda.jl "$QWEN_MODEL_DIR" \
  /tmp/lifeai-mujoco-grounded.json /tmp/lifeai-mujoco-venv/bin/python --grounded
```
