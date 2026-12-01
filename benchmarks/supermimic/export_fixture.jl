import LifeAI
using LifeAI.SuperMimic, JSON3
const SM = LifeAI.SuperMimic

function main(args)
    length(args) == 4 || error("usage: export_fixture.jl G1_XML MUJOCO_LIBRARY MOTION_NPZ OUTPUT_DIRECTORY")
    xml, library, motion, output = args
    ENDIAN_BOM == 0x04030201 || error("The shared fixture format requires a little-endian host")
    skeleton = load_skeleton(xml; tracked_body_names=G1_TRACKED_BODIES)
    env = MuJoCoEnv(xml; library, dt=1f0/60, skeleton)
    try
        clip = load_motion(motion, env; joint_order=env.joint_names)
        size(clip, 2) >= 71 || error("The benchmark fixture requires at least 71 frames at 60 Hz")
        maximal_clip = SM.model_state(MaxCoordTask(env.task), clip)
        batch = 64
        indices = collect(1:batch)
        generalized = cat([clip[:, indices .+ step] for step in 0:7]...; dims=3)
        maximal = cat([maximal_clip[:, indices .+ step] for step in 0:7]...; dims=3)
        references = cat([clip[:, min.(indices .+ 5step, size(clip, 2))] for step in 0:9]...; dims=3)
        arrays = (; generalized, maximal, references, actions=zeros(Float32, 29, batch, 7),
            scale=env.task.action_scale, offset=env.task.neutral_position)
        mkpath(output)
        metadata = Dict{String,Any}()
        for (name, values) in pairs(arrays)
            filename = string(name) * ".f32"
            open(io -> write(io, values), joinpath(output, filename), "w")
            metadata[string(name)] = Dict("path"=>filename,
                "julia_shape"=>collect(size(values)), "numpy_shape"=>reverse(collect(size(values))))
        end
        open(io -> JSON3.write(io, metadata), joinpath(output, "fixture.json"), "w")
    finally
        close(env)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
