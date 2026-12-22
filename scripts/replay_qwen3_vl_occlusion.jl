#!/usr/bin/env julia
# Apply an optional, fixed-scale area constraint to the original detections.
# No target positions, visibility labels or video-specific decisions are read.
using JSON3
using SHA: sha256
include(joinpath(@__DIR__, "qwen3_vl_occlusion.jl"))

function replay_occlusion(path; max_area_ratio=4.0)
    data = JSON3.read(read(path, String))
    indices = Int[r.frame for r in data.records]
    reason = nothing
    result = if any(isnothing(r.boxes) for r in data.records)
        reason = "invalid detection response"
        nothing
    else
        detections = [[Tuple(Int.(box)) for box in r.boxes] for r in data.records]
        try
            res = associate_occluded_pairs(indices, detections; max_gap=4, max_area_ratio)
            swapped = [isodd(i) ? reverse(d) : d for (i,d) in enumerate(detections)]
            alternate = associate_occluded_pairs(indices, swapped; max_gap=4, max_area_ratio)
            res.tracks == alternate.tracks || error("unstable assignment under permutation")
            res
        catch err
            err isa ArgumentError || rethrow()
            reason = sprint(showerror, err)
            nothing
        end
    end
    return (; trace_sha256=bytes2hex(open(sha256, path)), result, reason)
end

function replay_main(args)
    length(args) == 2 || error("usage: TRACE_DIR OUT_JSON")
    names = ("single_gap", "both_gap", "cross", "too_long")
    results = Dict(name=>replay_occlusion(joinpath(args[1], "$name.json")) for name in names)
    open(args[2], "w") do io
        JSON3.pretty(io, (; max_area_ratio=4.0, results,
            script_sha256=bytes2hex(open(sha256, @__FILE__)),
            association_sha256=bytes2hex(open(sha256, joinpath(@__DIR__,"qwen3_vl_occlusion.jl")))))
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && replay_main(ARGS)
