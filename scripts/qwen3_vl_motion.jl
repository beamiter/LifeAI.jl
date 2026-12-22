"""
    motion_turns(indices, values; threshold=120.0)

Infer the initial direction and confirmed turning frames of a single axis
in Qwen3-VL's normalized 0–1000 image coordinates. A reversal is recorded
at the first occurrence of the extremum once the signal has retreated by
at least `threshold`. Stationary and sub-threshold tracks have direction 0.
"""
function motion_turns(indices, values; threshold=120.0)
    length(indices) == length(values) >= 2 ||
        throw(ArgumentError("need at least two paired frame numbers and coordinates"))
    threshold isa Real && !(threshold isa Bool) && isfinite(threshold) && 0 < threshold <= 1000 ||
        throw(ArgumentError("threshold must lie in (0, 1000]"))
    all(i -> i isa Integer && !(i isa Bool) && 0 <= i <= typemax(Int), indices) ||
        throw(ArgumentError("expected nonnegative frame numbers"))
    all(x -> x isa Real && !(x isa Bool) && isfinite(x) && 0 <= x <= 1000, values) ||
        throw(ArgumentError("expected finite normalized coordinates"))
    turns = Int[]
    initial = direction = 0
    extreme = Float64(first(values))
    peak = first(indices)
    previous = -1
    for (frame, value) in zip(indices, values)
        frame > previous || throw(ArgumentError("frame indices must strictly increase"))
        previous = frame
        x = Float64(value)
        if direction == 0
            abs(x - extreme) >= threshold || continue
            initial = direction = x > extreme ? 1 : -1
        elseif direction * (x - extreme) <= -threshold
            push!(turns, peak)
            direction = -direction
        elseif direction * (x - extreme) <= 0
            continue
        end
        extreme, peak = x, frame
    end
    return (; initial, turns)
end
