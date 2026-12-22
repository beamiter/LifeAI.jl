"""
    associate_occluded_pairs(indices, detections; max_gap=3,
                             max_distance=250.0, min_margin=20.0, max_area_ratio=nothing)

Associate two unordered boxes through partial or complete occlusions. Distances
are Euclidean center residuals in normalized image coordinates. Histories use
only observed boxes and actual source-frame intervals. Ambiguous assignments
and gaps exceeding `max_gap` sampled positions raise `ArgumentError`.
For fixed-scale scenes, optionally discard boxes outside the first frame's
area range expanded by a factor `max_area_ratio`. Assignments and discarded
indices always refer to the original detections, with 0 reserved for absence.
"""
function associate_occluded_pairs(indices, detections; max_gap=3,
                                  max_distance=250.0, min_margin=20.0, max_area_ratio=nothing)
    indices isa AbstractVector && detections isa AbstractVector ||
        throw(ArgumentError("indices and detections must be vectors"))
    Base.require_one_based_indexing(indices, detections)
    length(indices) == length(detections) && !isempty(indices) ||
        throw(ArgumentError("indices and detections must have the same positive length"))
    max_gap isa Integer && !(max_gap isa Bool) && 0 <= max_gap <= typemax(Int) ||
        throw(ArgumentError("max_gap must be a nonnegative host integer"))
    for (value, label) in ((max_distance, "max_distance"), (min_margin, "min_margin"))
        value isa Real && !(value isa Bool) && isfinite(value) && value >= 0 &&
            isfinite(Float64(value)) || throw(ArgumentError("$label must be finite and nonnegative"))
    end
    if max_area_ratio !== nothing
        max_area_ratio isa Real && !(max_area_ratio isa Bool) && isfinite(max_area_ratio) &&
            max_area_ratio >= 1 && isfinite(Float64(max_area_ratio)) ||
            throw(ArgumentError("max_area_ratio must be finite and at least one"))
    end
    frames = Int[]
    for frame in indices
        frame isa Integer && !(frame isa Bool) && 0 <= frame <= typemax(Int) ||
            throw(ArgumentError("source frame indices must be nonnegative host integers"))
        isempty(frames) || frame > last(frames) ||
            throw(ArgumentError("source frame indices must be strictly increasing"))
        push!(frames, Int(frame))
    end
    for boxes in detections
        boxes isa AbstractVector || boxes isa Tuple ||
            throw(ArgumentError("each detection frame must be a vector or tuple"))
        boxes isa AbstractVector && Base.require_one_based_indexing(boxes)
        length(boxes) <= 2 || throw(ArgumentError("at most two detections are supported"))
        for box in boxes
            box isa NTuple{4,Int} || throw(ArgumentError("detections must be NTuple{4,Int}"))
            x1, y1, x2, y2 = box
            0 <= x1 < x2 <= 1000 && 0 <= y1 < y2 <= 1000 ||
                throw(ArgumentError("invalid normalized bounding box"))
        end
        length(unique(boxes)) == length(boxes) || throw(ArgumentError("duplicate detections"))
    end
    length(first(detections)) == 2 || throw(ArgumentError("first frame requires two detections"))
    center(box) = ((box[1] + box[3]) / 2, (box[2] + box[4]) / 2)
    center(detections[1][1]) != center(detections[1][2]) ||
        throw(ArgumentError("initial identities have the same center"))
    initial = sortperm(1:2; by=i -> reverse(center(detections[1][i])))
    tracks = (Union{Nothing,NTuple{4,Int}}[], Union{Nothing,NTuple{4,Int}}[])
    histories = (Tuple{Int,NTuple{2,Float64}}[], Tuple{Int,NTuple{2,Float64}}[])
    gaps = [0, 0]
    area(b) = (b[3] - b[1]) * (b[4] - b[2])
    smallest, largest = extrema(area, first(detections))
    discarded = Vector{Int}[]
    assignments = NTuple{2,Int}[]
    reacquired = (Int[], Int[])
    for step in eachindex(frames)
        raw = detections[step]
        keep = [j for j in eachindex(raw) if max_area_ratio === nothing ||
                smallest / max_area_ratio <= area(raw[j]) <= largest * Float64(max_area_ratio)]
        push!(discarded, [j for j in eachindex(raw) if !(j in keep)])
        boxes = [raw[j] for j in keep]
        assignment = if step == 1
            (initial[1], initial[2])
        elseif isempty(boxes)
            (0, 0)
        else
            predictions = map(histories) do history
                time, point = last(history)
                if length(history) == 1
                    point
                else
                    oldtime, oldpoint = history[end - 1]
                    ratio = (frames[step] - time) / (time - oldtime)
                    (point[1] + (point[1] - oldpoint[1]) * ratio,
                     point[2] + (point[2] - oldpoint[2]) * ratio)
                end
            end
            distance(identity, detection) = hypot(
                predictions[identity][1] - center(boxes[detection])[1],
                predictions[identity][2] - center(boxes[detection])[2])
            candidates = length(boxes) == 1 ? [(1, 0), (0, 1)] : [(1, 2), (2, 1)]
            feasible = Tuple{Float64,NTuple{2,Int}}[]
            for candidate in candidates
                residuals = [distance(identity, candidate[identity]) for identity in 1:2 if candidate[identity] != 0]
                all(d -> d <= max_distance, residuals) && push!(feasible, (sum(residuals), candidate))
            end
            isempty(feasible) && throw(ArgumentError("no feasible association at source frame $(frames[step])"))
            sort!(feasible; by=first)
            if length(feasible) == 2
                delta = feasible[2][1] - feasible[1][1]
                delta > 0 && delta >= min_margin ||
                    throw(ArgumentError("ambiguous association at source frame $(frames[step])"))
            end
            feasible[1][2]
        end
        push!(assignments, map(j -> iszero(j) ? 0 : keep[j], assignment))
        for identity in 1:2
            detection = assignment[identity]
            if detection == 0
                gaps[identity] += 1
                gaps[identity] <= max_gap || throw(ArgumentError("occlusion exceeds max_gap"))
                push!(tracks[identity], nothing)
            else
                gaps[identity] > 0 && push!(reacquired[identity], frames[step])
                gaps[identity] = 0
                box = boxes[detection]
                push!(tracks[identity], box)
                history = histories[identity]
                push!(history, (frames[step], center(box)))
                length(history) > 2 && popfirst!(history)
            end
        end
    end
    return (; tracks, assignments, reacquired, discarded)
end
