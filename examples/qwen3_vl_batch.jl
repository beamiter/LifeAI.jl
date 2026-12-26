#!/usr/bin/env julia
# Run independent first-frame and video chats together. The second pass reuses
# the first pass's K/V allocation and saves one replayable draw per step/column.
# With --prepare, all three passes also share the same merged visual features.
using LifeAI, CUDA, JSON3
using BFloat16s: BFloat16
using Random: MersenneTwister

# A single limit applies to both chats. "8,32" budgets them separately.
function batch_token_limits(value)
    limits = parse.(Int, split(value, ','))
    length(limits) == 1 && push!(limits, only(limits))
    length(limits) == 2 && all(>=(0), limits) && maximum(limits) > 0 ||
        throw(ArgumentError("expected one positive limit or two nonnegative limits with at least one positive"))
    return limits
end

function main(args)
    prepare = !isempty(args) && last(args) == "--prepare"
    prepare && (args = args[1:end-1])
    length(args) in 2:4 || error("usage: julia --project=. examples/qwen3_vl_batch.jl MODEL_DIR VIDEO [MAX_NEW_TOKENS|FIRST_FRAME,VIDEO [uniform|adjacent_pairs]] [--prepare]")
    dir, video_path = abspath.(args[1:2])
    limits = batch_token_limits(length(args) >= 3 ? args[3] : "32")
    frame_sampling = length(args) == 4 ? args[4] : "uniform"
    video = qwen3_vl_decode_video_file(video_path; target_fps=2.0, max_frames=16, frame_sampling)
    chats = [
        [(role="user", content=Any[
            (type="image", image=first(video.frames)),
            (type="text", text="用一句中文说明图中物体的颜色、形状和位置。"),
        ])],
        [(role="user", content=Any[
            (type="video", video=video),
            (type="text", text="用一句中文描述视频里物体的运动。"),
        ])],
    ]

    CUDA.functional() || error("This example requires CUDA")
    vision = load_hf_qwen3_vl_vision_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu)
    decoder = load_hf_qwen3_vl_text_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu)
    tokenizer = load_hf_qwen3_vl_tokenizer(dir)
    specs = (;
        processor_spec=load_hf_qwen3_vl_processor_config(joinpath(dir, "preprocessor_config.json")),
        video_processor_spec=load_hf_qwen3_vl_video_processor_config(joinpath(dir, "video_preprocessor_config.json")))
    if prepare
        for (chat, limit) in zip(chats, limits)
            limit == 0 && continue
            items = only(chat).content
            media = Qwen3VLPreparedMedia(vision, first(items); specs...)
            items[1] = media.kind === :image ? (type="image", image=media) : (type="video", video=media)
        end
    end
    inputs = (vision, decoder, tokenizer, chats)
    options = (; max_new_tokens=limits, specs...)
    greedy = generate_hf_qwen3_vl_batch(inputs...; options..., cache=:static)
    draws = rand(MersenneTwister(160), Float64, maximum(limits), length(chats))
    sample_options = (; strategy=:sample, temperature=0.85f0, top_k=32, top_p=0.92f0,
        sample_uniforms=draws, cache=greedy.cache)
    sampled = generate_hf_qwen3_vl_batch(inputs...; options..., sample_options...)
    replay = generate_hf_qwen3_vl_batch(inputs...; options..., sample_options...)
    sampled.cache === greedy.cache === replay.cache || error("expected a shared cache")
    rows = map(eachindex(chats)) do i
        sampled.results[i].generated_ids == replay.results[i].generated_ids || error("replay failed")
        (; input=i == 1 ? "first_frame" : "video", prompt_tokens=greedy.prompt_lengths[i],
           max_new_tokens=limits[i], greedy=greedy.results[i].completion, sampled=sampled.results[i].completion,
           draws=draws[:, i])
    end
    JSON3.pretty(stdout, (; frame_sampling, prepared_media=prepare, frame_indices=video.frame_indices, capacity=greedy.cache.capacity,
        replay_exact=true, rows))
    println()
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
