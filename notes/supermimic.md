# SuperMimic in LifeAI.jl

`LifeAI.SuperMimic` implements online model-based G1 motion tracking in Julia.
The CPU MuJoCo simulator collects transitions. A Lux world model learns
multi-step velocity changes from replay. Zygote differentiates the actor's
discounted return through the world model, including survival probabilities
and a terminal critic value. The critic learns GAE targets from the imagined
rollout.

| Task | State and world-model prediction |
| --- | --- |
| `gencoord` | Floating-base pose and twist, joint positions and velocities. Predicts root and joint velocity increments. |
| `maxcoord` | Positions, orientations and twists for all 30 G1 bodies. Predicts a separate twist increment per body and recovers joint states from relative body rotations and angular velocities. |

The CLI also accepts `SuperMimic-GenCoord-G1` and `SuperMimic-MaxCoord-G1`.
Both tasks use future motion goals, the same 14 tracked bodies for reward,
and the same MuJoCo and motion-data interfaces. The upstream MaxCoord model
uses a 14-body state and solves IK over reduced chains. LifeAI uses the full
body tree for single-hinge reconstruction. This version uses CPU MuJoCo,
compact network and batch defaults, Adam and uniform reference resets.
Upstream checkpoints use a different layout and format.

Algorithm reference and attribution. HybridRobotics/SuperMimic, Apache-2.0,
[upstream revision 5fb9229](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f),
[paper](https://arxiv.org/abs/2610.28480).

## Train and replay

Use Julia 1.12 with the LifeAI project, a native MuJoCo library, the
[mjlab G1 XML and its mesh directory](https://github.com/HybridRobotics/mjlab_research/tree/main/src/mjlab/asset_zoo/robots/unitree_g1/xmls),
and a Python executable with NumPy for one-time XML and NPZ loading.
Simulation and learning run in Julia after loading.

Reference NPZ files use the mjlab format with `fps`, `joint_pos`, `joint_vel`,
and the four world-frame body arrays, or their `root_*_w` equivalents.
Quaternions use scalar-first order. The clip rate must match `--fps` (50 by
default). Named joint columns are reordered automatically. For a legacy
archive, provide a file with the source joint names in order, or
`--motion-joint-order model` when its order matches the MJCF.

```bash
export MUJOCO_LIBRARY=/path/to/libmujoco.so

for task in gencoord maxcoord; do
  julia --project=. scripts/supermimic.jl train \
    --task "$task" --xml /path/to/g1.xml --smoke \
    --checkpoint "runs/$task/policy.jls" /path/to/motion.npz
done

julia --project=. scripts/supermimic.jl play \
  --xml /path/to/g1.xml --checkpoint runs/maxcoord/policy.jls \
  /path/to/motion.npz
```

The collector discards numerical resets before recording transitions.
The training command prints simulator reward, dynamics loss, imagined return,
actor gradient norm, critic loss and checkpoint replay metrics. A checkpoint
stores the inference policy, normalization statistics and representation.
Load it with the same G1 model and reference rate used for training.

For the [60 Hz HandsUp example](https://huggingface.co/datasets/exptech/g1-moves/tree/main/bonus/B_HandsUp/training),
add `--fps 60 --motion-joint-order model` to both commands. The focused CPU
tests cover geometry, gradients, replay and both training loops.

```bash
julia --project=. test/supermimic/runtests.jl
```
