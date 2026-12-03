#!/usr/bin/env julia
# Line-oriented policy worker used by g1_mujoco_rollout.py.
using LifeAI.WatchYourStep
using LifeAI.TerrainGroundedImagination: load_g1_kinematics
using LinearAlgebra: BLAS
using JSON3

function reply(value)
    JSON3.write(stdout, value)
    println()
    flush(stdout)
end

function main(args)
    length(args) == 2 || error("Usage: g1_rollout_policy.jl CHECKPOINT.safetensors G1.xml")
    BLAS.set_num_threads(1)
    predictor, actor = load_watch_your_step(args[1])
    g1 = load_g1_kinematics(args[2])
    order = g1.joint_order
    rest = g1.kinematics.task.neutral_position
    reply((; joint_names=g1.joint_names, neutral_position=rest))
    for line in eachline(stdin)
        frame = JSON3.read(line)
        state = foothold_state(frame.v_b, frame.w_b, frame.gravity_b, frame.command,
            (Float32.(frame.joint_position) .- rest)[order.to_isaac],
            Float32.(frame.joint_velocity)[order.to_isaac])
        last_action = Float32.(frame.previous_action)[order.to_isaac]
        result = watch_your_step_action(predictor, actor, state, last_action, Float32.(frame.ray_height);
            root_pos_w=Float32.(frame.pelvis_p), root_quat_w=Float32.(frame.pelvis_q),
            sensor_pos_w=Float32.(frame.sensor_p), sensor_quat_w=Float32.(frame.sensor_q))
        action = result.action[order.to_skeleton]
        reply((; action, target=g1_joint_targets(action, rest), result.footholds))
    end
end

main(ARGS)
