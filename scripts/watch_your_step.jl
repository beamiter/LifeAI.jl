#!/usr/bin/env julia
using LifeAI.WatchYourStep
using JSON3

function evaluate_frame(model, frame)
    return watch_your_step_action(model.predictor, model.actor,
        frame.system_state, frame.last_action, Float32.(frame.ray_hit_z_w);
        root_pos_w=Float32.(frame.root_pos_w), root_quat_w=Float32.(frame.root_quat_w),
        sensor_pos_w=Float32.(frame.sensor_pos_w), sensor_quat_w=Float32.(frame.sensor_quat_w))
end

function main(args)
    length(args) in (2, 3) || error("Usage: watch_your_step.jl CHECKPOINT.safetensors INPUT.json [OUTPUT.json]")
    model = load_watch_your_step(args[1])
    input = JSON3.read(read(args[2], String))
    output = haskey(input, :frames) ? (results=[evaluate_frame(model, frame) for frame in input.frames],) : evaluate_frame(model, input)
    if length(args) == 3
        open(args[3], "w") do io
            JSON3.write(io, output)
            println(io)
        end
    else
        JSON3.write(stdout, output)
        println()
    end
end

main(ARGS)
