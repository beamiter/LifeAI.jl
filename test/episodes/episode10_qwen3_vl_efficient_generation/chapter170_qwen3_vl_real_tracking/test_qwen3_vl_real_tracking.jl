module Chapter170RealTracking
using Test
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "replay_qwen3_vl_real_tracking.jl"))

@testset "Chapter 170 streaming scale and initialization" begin
    first_box = (400, 400, 600, 600)
    gt = (128, 96, 64, 48)
    tracker = Qwen3VLScaleTracker(0, first_box, gt; width=320, height=240)
    # Changing only one axis cannot move the median scale.
    @test track_qwen3_vl_box!(tracker, 5, [300,400,700,600]) == (128,96,192,144)
    out = track_qwen3_vl_box!(tracker, 8, (300,300,700,700); controls=true)
    @test out.fixed_size == (128,96,192,144)
    @test out.aspect_locked == (96,72,224,168)
    @test out.smoothed == (112,84,208,156)
    @test track_qwen3_vl_box!(tracker, 9, nothing) === nothing
    @test tracker.scale == 1.5
    @test track_qwen3_vl_box!(tracker, 23, first_box) == (120,90,200,150)

    # Reset permits a lower frame index, new geometry, and no initial detection.
    @test reset_qwen3_vl_tracker!(tracker, 0, nothing, (0,0,100,50);
        width=640, height=200) === tracker
    @test tracker.scale == 1.0
    @test track_qwen3_vl_box!(tracker, 1, first_box) === nothing
    reset_qwen3_vl_tracker!(tracker, 0, (0,0,1000,1000), (0,0,640,200))
    @test track_qwen3_vl_box!(tracker, 1, (0,0,500,500)) == (0,0,400,125)
    @test track_qwen3_vl_box!(tracker, 2, (500,500,1000,1000)) == (280,87.5,640,200)

    # A fitted offset can move a subsequent box completely outside the image.
    reset_qwen3_vl_tracker!(tracker, 0, (900,900,1000,1000), (0,0,32,24);
        width=320, height=240)
    @test track_qwen3_vl_box!(tracker, 10, (0,0,100,100)) === nothing
    @test tracker.scale == 1.0
    @test track_qwen3_vl_box!(tracker, 11, (900,900,1000,1000)) == (0,0,32,24)
end

@testset "Chapter 170 invalid inputs leave the tracker unchanged" begin
    box = (400,400,600,600)
    gt = [128,96,64,48]
    tracker = Qwen3VLScaleTracker(4, box, gt; width=320, height=240)
    gt[1] = 50
    @test tracker.first_gt == (128,96,64,48)
    for frame in (4, 3, false, 5.0, big(typemax(Int))+1)
        @test_throws ArgumentError track_qwen3_vl_box!(tracker, frame, box)
    end
    for invalid in ((1,2,3), (-1,2,3,4), (1,2,3,1001), (3,2,3,4),
                    (1,4,3,2), (1.0,2,3,4), (true,2,3,4), NaN, missing)
        @test_throws ArgumentError track_qwen3_vl_box!(tracker, 5, invalid)
    end
    for annotation in ((0,0,1), (0,0,1,Inf), (0,0,1,NaN), (1,1,true,1),
                       (319,0,2,2), (0,-1,1,1), (0,0,0,1))
        @test_throws ArgumentError reset_qwen3_vl_tracker!(tracker, 0, box, annotation)
    end
    for options in ((; width=0), (; height=true), (; width=320.0))
        @test_throws ArgumentError reset_qwen3_vl_tracker!(tracker, 0, box, gt; options...)
    end
    @test tracker.last_frame == 4
    @test track_qwen3_vl_box!(tracker, 5, box) == (128,96,192,144)
end

@testset "Chapter 170 scoring, misses and frozen Chapter 167 controls" begin
    rows = [(; frame=i, box, gt_xywh=(0,0,320,240))
            for (i, box) in enumerate((nothing, (0,0,1000,1000), nothing))]
    scores = evaluate_real_tracking(rows; width=320, height=240)
    @test scores.evaluation_frames == 2
    @test !scores.initialization_available
    @test scores.groups[:raw].mean_iou == 0.5
    @test scores.groups[:fixed_first_gt].valid == 2
    @test scores.groups[:smoothed] == (; mean_iou=0.0, iou_ge_05=0.0, center_le_20=0.0, valid=0)
    @test_throws ArgumentError evaluate_real_tracking(rows[1:1]; width=320, height=240)
    @test_throws ErrorException replay_real_tracking(; path=@__FILE__)
    for invalid in (nothing, (0,0,1), (0,0,1,1,1), (0,0,NaN,1), (0,Inf,1,1),
                    (0,0,1,true), (0,0,0,1), (0,0,1,-1), (0,239,1,2))
        # This row has no detection, but the scorer must still validate its label.
        bad_row = merge(rows[end], (; gt_xywh=invalid))
        @test_throws ArgumentError evaluate_real_tracking([rows[1], bad_row]; width=320, height=240)
    end
    ref = JSON3.read("""{"frame":12,"valid":1,"iou":0.5,"box_pixels":[0,0,1,1]}""")
    close = JSON3.read("""{"frame":12,"valid":1,"iou":0.50000000001,"box_pixels":[0,0,1,1.00000000001]}""")
    @test _check_tracking_reference(close, ref) === nothing
    for (field, value) in ((:frame, 12.00000000001), (:valid, 1.00000000001), (:valid, true), (:iou, 0.51))
        changed = Dict{Symbol,Any}(pairs(ref))
        changed[field] = value
        @test_throws ErrorException _check_tracking_reference(JSON3.read(JSON3.write(changed)), ref)
    end

    reference = JSON3.read(read(REAL_VIDEO_ARCHIVE, String))
    report = replay_real_tracking(; frames=true)
    @test length(report.runs) == 2
    for (run, input) in zip(report.runs, (reference.original_input, reference.upscaled_input))
        @test run.scale == input.scale
        for clip in (:david, :faceocc2), precision in (:bf16, :mixed)
            result = run.results[clip][precision]
            original = input.results[clip].modes[precision]
            @test result.evaluation_frames == 31
            @test [r.frame for r in result.frames] == [r.frame for r in original.frames][2:end]
            for (key, group) in pairs(original.first_frame_initialized.groups)
                actual = result.groups[key == :uncalibrated ? :raw : key]
                @test actual.mean_iou ≈ group.mean_iou atol=1e-12
                @test actual.iou_ge_05 == group.iou_ge_05
                @test actual.center_le_20 == group.center_le_20
            end
        end
    end
    @test report.runs[2].results[:david][:bf16].groups[:smoothed].mean_iou ≈ 0.7003 atol=5e-5
    @test report.runs[2].results[:faceocc2][:bf16].groups[:smoothed].mean_iou ≈ 0.5666 atol=5e-5
end
end
