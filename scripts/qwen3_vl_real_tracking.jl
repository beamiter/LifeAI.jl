# Constant-space, single-target tracking from normalized Qwen3-VL detections.
# Keep the online algorithm independent of the archive and the scorer.

function _track_integer(value, lower, label)
    value isa Integer && !(value isa Bool) && lower <= value <= typemax(Int) ||
        throw(ArgumentError("$label must be an integer in $lower:typemax(Int)"))
    return Int(value)
end

function _track_pixels(box, width, height)
    box === nothing && return nothing
    (box isa Tuple || box isa AbstractVector) && length(box) == 4 &&
        all(v -> v isa Integer && !(v isa Bool) && 0 <= v <= 1000, box) ||
        throw(ArgumentError("expected four integer coordinates in 0:1000 or nothing"))
    l, t, r, b = box
    l < r && t < b || throw(ArgumentError("detection must have positive area"))
    pixel(v, extent) = v == 1000 ? Float64(extent) : Int(v) * (extent / 1000)
    return (pixel(l, width), pixel(t, height), pixel(r, width), pixel(b, height))
end

function _track_annotation(gt, width, height)
    (gt isa Tuple || gt isa AbstractVector) && length(gt) == 4 &&
        all(v -> v isa Real && !(v isa Bool) && isfinite(v), gt) ||
        throw(ArgumentError("expected a finite (x, y, width, height) annotation"))
    x, y, w, h = Float64.(Tuple(gt))
    0 <= x < x+w <= width && 0 <= y < y+h <= height ||
        throw(ArgumentError("annotation must have positive area inside the image"))
    return (x, y, w, h)
end

function _track_clip(cx, cy, w, h, width, height)
    l, t = max(0.0, cx - w/2), max(0.0, cy - h/2)
    r, b = min(Float64(width), cx + w/2), min(Float64(height), cy + h/2)
    return l < r && t < b ? (l, t, r, b) : nothing
end

"""
    Qwen3VLScaleTracker(frame, detection, first_gt; width, height)

Initialize on the first source frame. `detection` is a normalized integer
(left, top, right, bottom) box in 0:1000 or `nothing`. The only annotation
`first_gt` is (x, y, width, height) in original image pixels. A missing initial
detection disables calibration until an explicit reset for a new sequence.
"""
mutable struct Qwen3VLScaleTracker
    width::Int
    height::Int
    last_frame::Int
    first_gt::NTuple{4,Float64}
    calibration::Union{Nothing,NTuple{4,Float64}}
    scale::Float64

    function Qwen3VLScaleTracker(frame, detection, first_gt; width, height)
        width = _track_integer(width, 1, "width")
        height = _track_integer(height, 1, "height")
        frame = _track_integer(frame, 0, "frame")
        x, y, w, h = _track_annotation(first_gt, width, height)
        raw = _track_pixels(detection, width, height)
        calibration = if raw !== nothing
            l, t, r, b = raw
            (w/(r-l), h/(b-t), (x+w/2-(l+r)/2)/(r-l), (y+h/2-(t+b)/2)/(b-t))
        end
        return new(width, height, frame, (x,y,w,h), calibration, 1.0)
    end
end

"""Start a new video, discarding all calibration and scale history after validation."""
function reset_qwen3_vl_tracker!(state::Qwen3VLScaleTracker, frame, detection, first_gt;
                                 width=state.width, height=state.height)
    fresh = Qwen3VLScaleTracker(frame, detection, first_gt; width, height)
    state.width, state.height, state.last_frame = fresh.width, fresh.height, fresh.last_frame
    state.first_gt, state.calibration, state.scale = fresh.first_gt, fresh.calibration, fresh.scale
    return state
end

"""
    track_qwen3_vl_box!(state, frame, detection; controls=false)

Return a pixel (left, top, right, bottom) box or `nothing` on a miss.
Source frame numbers must strictly increase. With `controls=true`, return
a named tuple containing this result as `smoothed` plus five comparison
boxes. Missing or fully clipped detections consume the frame without
changing the scale. Invalid inputs throw before mutating the state.
"""
Base.@constprop :aggressive function track_qwen3_vl_box!(state::Qwen3VLScaleTracker, frame, detection; controls::Bool=false)
    frame = _track_integer(frame, 0, "frame")
    frame > state.last_frame || throw(ArgumentError("frame indices must strictly increase"))
    (; width, height, calibration) = state
    x, y, w, h = state.first_gt
    raw = _track_pixels(detection, width, height)
    fixed_first_gt = (x, y, x+w, y+h)
    calibrated = if raw !== nothing && calibration !== nothing
        l, t, r, b = raw
        sw, sh, dx, dy = calibration
        _track_clip((l+r)/2 + dx*(r-l), (t+b)/2 + dy*(b-t),
                    sw*(r-l), sh*(b-t), width, height)
    end
    state.last_frame = frame
    if calibrated === nothing
        controls || return nothing
        return (; raw, fixed_first_gt, calibrated, fixed_size=nothing,
                aspect_locked=nothing, smoothed=nothing)
    end

    l, t, r, b = calibrated
    cx, cy = (l+r)/2, (t+b)/2
    # The median of 1 and the two axis ratios rejects single-axis changes.
    low, high = minmax((r-l)/w, (b-t)/h)
    observed = clamp(1.0, low, high)
    state.scale = (state.scale + observed)/2
    resize(s) = _track_clip(cx, cy, w*s, h*s, width, height)
    controls || return resize(state.scale)
    return (; raw, fixed_first_gt, calibrated, fixed_size=resize(1.0),
            aspect_locked=resize(observed), smoothed=resize(state.scale))
end
