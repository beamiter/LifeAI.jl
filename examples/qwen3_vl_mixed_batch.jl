#!/usr/bin/env julia
# One prepared image, two decoding strategies. Requires the local 2B checkpoint
# and enough host memory for both Float32 towers. No GPU or input file needed.
using LifeAI, JSON3
using Random: MersenneTwister

function main(args)
    length(args) == 1 || error("usage: julia --project=. examples/qwen3_vl_mixed_batch.jl MODEL_DIR")
    dir = abspath(only(args))
    @info "Checking Qwen3-VL-2B-Instruct assets"
    report = verify_qwen3_vl_checkpoint(dir)
    @info "Loading Float32 weights on CPU"
    decoder = load_hf_qwen3_vl_text_parameters(dir; target_dtype=Float32)
    vision = load_hf_qwen3_vl_vision_parameters(dir; target_dtype=Float32)
    tokenizer = load_hf_qwen3_vl_tokenizer(dir)
    processor_spec = load_hf_qwen3_vl_processor_config(joinpath(dir, "preprocessor_config.json"))

    rgb = zeros(UInt8, 256, 256, 3)
    rgb[:, :, 3] .= 180
    rgb[65:192, 65:192, :] .= reshape(UInt8[255, 230, 0], 1, 1, 3)
    image = Qwen3VLPreparedMedia(vision, (type="image", image=rgb); processor_spec)
    questions = ["What color is the square? Answer with a single English word.",
                 "用一句中文说明图中物体的形状、颜色和位置。"]
    chats = [[(role="user", content=Any[
        (type="image", image=image), (type="text", text=q)])] for q in questions]
    limits = [4, 24]
    policy = (; strategy=:sample, temperature=0.8f0, top_k=32, top_p=0.92f0)
    draws = rand(MersenneTwister(190), Float64, maximum(limits), length(chats))
    inputs = (vision, decoder, tokenizer, chats)
    options = (; processor_spec, max_new_tokens=limits, stop_token_ids_by_request=[Int[], nothing],
        sampling_by_request=[nothing, policy], sample_uniforms=draws)
    @info "Generating a baseline, then stopping the first chat after one token"
    baseline = generate_hf_qwen3_vl_batch(inputs...; options..., cache=:static)
    seen = [Int[] for _ in chats]
    pieces = [String[] for _ in chats]
    function receive(column, token_id)
        push!(seen[column], token_id)
        return column == 1 ? :stop : nothing
    end
    function receive_text(column, piece)
        isvalid(piece) && !isempty(piece) || error("invalid text fragment")
        push!(pieces[column], piece)
    end
    replay = generate_hf_qwen3_vl_batch(inputs...; options..., cache=baseline.cache,
        on_token=receive, on_text=receive_text)
    first_row, second_row = replay.results
    replay.cache === baseline.cache || error("cache was replaced")
    seen == [r.generated_ids for r in replay.results] || error("stream differs from output")
    join.(pieces) == [r.completion for r in replay.results] || error("text differs from completion")
    first_row.stop_reason === :callback && first_row.trace == baseline.results[1].trace[1:1] ||
        error("unexpected greedy prefix")
    second_row.trace == baseline.results[2].trace || error("early stop changed the sampled trace")
    rows = [(; question=q, r.strategy, r.completion, r.generated_ids, r.stop_reason, fragments)
            for (q, r, fragments) in zip(questions, replay.results, pieces)]
    JSON3.pretty(stdout, (; report.model_id, report.hf_revision, julia=string(VERSION),
        device="cpu", dtype="Float32", replay.prompt_lengths, token_id_base=1,
        sampled_trace_equal=true, rows))
    println()
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
