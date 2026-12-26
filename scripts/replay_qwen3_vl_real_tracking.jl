#!/usr/bin/env julia
# Re-score the pinned Chapter 167 detections, optionally checking the independent
# Python implementation. No original video, model or GPU is required.
using JSON3
using SHA: sha256
include(joinpath(@__DIR__, "qwen3_vl_real_tracking.jl"))

const REAL_VIDEO_ARCHIVE = joinpath(@__DIR__, "..", "benchmark_results", "qwen3_vl_real_video", "summary.json")
const REAL_VIDEO_SHA256 = "1e8ee6fa4adb18ef14933bfb26d4863c814c79c1f6b7991c4e72ccdd32525ce1"

function _tracking_metrics(box, annotation)
    box === nothing && return (; box_pixels=nothing, iou=0.0, center_error_pixels=nothing)
    x, y, w, h = annotation
    l, t, r, b = box
    overlap = max(0.0, min(r, x+w) - max(l, x)) * max(0.0, min(b, y+h) - max(t, y))
    iou = overlap / ((r-l)*(b-t) + w*h - overlap)
    center_error_pixels = hypot((l+r)/2 - x - w/2, (t+b)/2 - y - h/2)
    return (; box_pixels=box, iou, center_error_pixels)
end

function _tracking_summary(values)
    n = length(values)
    return (; mean_iou=sum(v.iou for v in values)/n,
            iou_ge_05=count(v -> v.iou >= 0.5, values)/n,
            center_le_20=count(v -> v.center_error_pixels !== nothing && v.center_error_pixels <= 20, values)/n,
            valid=count(v -> v.box_pixels !== nothing, values))
end

function evaluate_real_tracking(rows; width, height, frames=false)
    length(rows) >= 2 || throw(ArgumentError("expected an initial frame and at least one evaluation frame"))
    first_row = first(rows)
    tracker = Qwen3VLScaleTracker(first_row.frame, first_row.box, first_row.gt_xywh; width, height)
    details = map(Iterators.drop(rows, 1)) do row
        predictions = track_qwen3_vl_box!(tracker, row.frame, row.box; controls=true)
        # Validate once even when the detector missed. Labels are scoring-only.
        gt = _track_annotation(row.gt_xywh, width, height)
        methods = map(box -> _tracking_metrics(box, gt), predictions)
        (; row.frame, methods)
    end
    groups = Dict(key => _tracking_summary([row.methods[key] for row in details])
                  for key in keys(first(details).methods))
    report = (; evaluation_frames=length(details), initialization_available=tracker.calibration !== nothing, groups)
    return frames ? merge(report, (; frames=details)) : report
end

function replay_real_tracking(; frames=false, path=REAL_VIDEO_ARCHIVE)
    data = replace(read(path, String), "\r\n" => "\n")
    archive_sha256 = bytes2hex(sha256(data))
    archive_sha256 == REAL_VIDEO_SHA256 || error("Chapter 167 archive differs")
    archive = JSON3.read(data)
    runs = map((archive.original_input, archive.upscaled_input)) do input
        results = Dict(name => Dict(precision => (;
            mode.trace_sha256, evaluate_real_tracking(mode.frames; width=320, height=240, frames)...)
            for (precision, mode) in pairs(clip.modes)) for (name, clip) in pairs(input.results))
        (; input.scale, input.model_sha256, input.prompt, first_frame_excluded=true, results)
    end
    return (; archive_sha256, runs)
end

# Compare complete JSON trees, including frame numbers, missing values, controls,
# thresholds and aggregate scores. Only floating-point values get a tolerance.
function _check_tracking_reference(actual, expected, path="report", continuous=false)
    if actual isa JSON3.Object && expected isa JSON3.Object
        Set(keys(actual)) == Set(keys(expected)) || error("keys differ at $path")
        for k in keys(actual)
            metric = k in (:box_pixels, :iou, :center_error_pixels, :mean_iou, :iou_ge_05, :center_le_20)
            _check_tracking_reference(actual[k], expected[k], "$path.$k", metric)
        end
    elseif actual isa JSON3.Array && expected isa JSON3.Array
        length(actual) == length(expected) || error("lengths differ at $path")
        for i in eachindex(actual)
            _check_tracking_reference(actual[i], expected[i], "$path[$i]", continuous)
        end
    elseif actual isa Number || expected isa Number
        if continuous && actual isa Real && expected isa Real && !(actual isa Bool || expected isa Bool)
            isapprox(actual, expected; rtol=0, atol=1e-10) || error("values differ at $path: $actual vs $expected")
        else
            actual === expected || error("values differ at $path: $actual vs $expected")
        end
    else
        isequal(actual, expected) || error("values differ at $path: $actual vs $expected")
    end
end

function real_tracking_main(args)
    if args == ["--check-python"]
        script = joinpath(@__DIR__, "replay_qwen3_vl_real_video.py")
        expected = JSON3.read(read(`python3 $script --frames`, String))
        actual = JSON3.read(JSON3.write(replay_real_tracking(; frames=true)))
        _check_tracking_reference(actual, expected)
        println("Chapter 170 Julia and Python tracking reports agree, including all frames.")
    elseif isempty(args) || args == ["--frames"]
        JSON3.pretty(stdout, replay_real_tracking(; frames=!isempty(args)))
        println()
    else
        error("usage: replay_qwen3_vl_real_tracking.jl [--frames | --check-python]")
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && real_tracking_main(ARGS)
