"""Undo a horizontal flip in normalized image-edge coordinates."""
unmirror_boxes(boxes) = [(1000 - x2, y1, 1000 - x1, y2) for (x1, y1, x2, y2) in boxes]

"""Associate two unordered detections per frame by minimum center displacement.

Coordinates are normalized integers in 0:1000. The first identity is the box
with the smaller (center y, center x). Every selected displacement must fit
`max_distance`, and the two assignment costs must differ by at least
`min_margin`. Exact cost ties are always rejected.
"""
function associate_box_pairs(indices, detections; max_distance=550.0, min_margin=10.0)
    for (value, name, positive) in ((max_distance, "max_distance", true),
                                   (min_margin, "min_margin", false))
        value isa Real && !(value isa Bool) && isfinite(value) &&
            (positive ? value > 0 : value >= 0) ||
            throw(ArgumentError("$name must be finite and $(positive ? "positive" : "nonnegative")"))
    end
    indices isa AbstractVector && detections isa AbstractVector ||
        throw(ArgumentError("indices and detections must be vectors"))
    Base.require_one_based_indexing(indices, detections)
    !isempty(indices) && length(indices) == length(detections) ||
        throw(ArgumentError("indices and detections must have equal nonzero length"))
    all(i -> i isa Integer && !(i isa Bool) && 0 <= i <= typemax(Int), indices) ||
        throw(ArgumentError("frame indices must be nonnegative integers representable as Int"))
    all(i -> indices[i] > indices[i - 1], 2:length(indices)) ||
        throw(ArgumentError("frame indices must strictly increase"))
    boxes = Vector{NTuple{2,NTuple{4,Int}}}(undef, length(indices))
    for (frame, pair) in enumerate(detections)
        (pair isa AbstractVector || pair isa Tuple) && length(pair) == 2 ||
            throw(ArgumentError("each frame must contain exactly two boxes"))
        converted = map(pair) do box
            box isa Tuple && length(box) == 4 &&
                all(v -> v isa Integer && !(v isa Bool) && 0 <= v <= 1000, box) ||
                throw(ArgumentError("boxes must contain four integer coordinates in 0:1000"))
            x1, y1, x2, y2 = Int.(box)
            x1 < x2 && y1 < y2 || throw(ArgumentError("boxes must have positive width and height"))
            (x1, y1, x2, y2)
        end
        boxes[frame] = (converted[1], converted[2])
    end
    center(box) = ((box[1] + box[3]) / 2, (box[2] + box[4]) / 2)
    distance(a, b) = hypot(center(a)[1] - center(b)[1], center(a)[2] - center(b)[2])
    first_centers = center.(boxes[1])
    first_centers[1] != first_centers[2] || throw(ArgumentError("initial identities have identical centers"))
    first_swap = reverse(first_centers[2]) < reverse(first_centers[1])
    tracks = (NTuple{4,Int}[], NTuple{4,Int}[])
    swapped = Bool[]
    margins = Float64[]
    for frame in eachindex(boxes)
        pair = boxes[frame]
        swap = first_swap
        if frame > 1
            d11, d12 = distance(tracks[1][end], pair[1]), distance(tracks[1][end], pair[2])
            d21, d22 = distance(tracks[2][end], pair[1]), distance(tracks[2][end], pair[2])
            direct, crossed = d11 + d22, d12 + d21
            margin = abs(direct - crossed)
            margin > 0 && margin >= min_margin || throw(ArgumentError("ambiguous identity assignment at frame $(indices[frame])"))
            swap = crossed < direct
            max(swap ? d12 : d11, swap ? d21 : d22) <= max_distance ||
                throw(ArgumentError("identity displacement exceeds max_distance at frame $(indices[frame])"))
            push!(margins, Float64(margin))
        end
        push!(swapped, swap)
        push!(tracks[1], pair[swap ? 2 : 1])
        push!(tracks[2], pair[swap ? 1 : 2])
    end
    return (; tracks, swapped, margins)
end
