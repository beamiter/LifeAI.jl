using Test, LifeAI
using BFloat16s: BFloat16
using Random: MersenneTwister

@testset "Chapter 198 — independent sequence cursors in a mixed batch" begin
    for T in (Float32, BFloat16)
        model = _ch158_convert(_ch45_tiny_text_parameters(), T)
        p = merge(model, (; final_norm=zero.(model.final_norm)))
        requests = [_ch159_text(n) for n in (2, 4, 1, 3, 2, 4, 1, 2)]
        sequences = [[3, 5], [3, 7, 9], [18, 21, 22, 24]]
        custom = [[8, 9]]
        bias = Dict(3 => 1, 7 => 10, 32 => 100)
        overrides = [nothing, nothing, nothing, (; strategy=:greedy, logit_bias=bias),
            (; allowed_token_sequences=custom),
            (; allowed_token_sequences=nothing, allowed_token_ids=[10]),
            nothing, (; allowed_token_sequences=[[3, 9]])]
        draws = fill(0.1, 5, 8)
        draws[2, 2] = draws[1, 3] = 0.9
        stops = [nothing, nothing, [24], nothing, nothing, nothing, nothing, nothing]
        batch(; kw...) = generate_hf_qwen3_vl_batch_tokens(p, requests;
            max_new_tokens=[4, 4, 5, 4, 2, 2, 0, 2], stop_token_ids=Int[],
            stop_token_ids_by_request=stops, strategy=:sample, sample_uniforms=draws,
            allowed_token_sequences=sequences, sampling_by_request=overrides,
            top_logprobs=3, capture_distribution=true,
            on_token=(b, id) -> b == 8 && id == 9 ? :stop : nothing, kw...)
        out = batch(; cache=:static)
        rows = out.results
        @test [r.generated_ids for r in rows] == [
            [3, 5], [3, 7, 9], [18, 21, 22, 24], [3, 7, 9], [8, 9], [10, 10], Int[], [3, 9]]
        @test [r.stop_reason for r in rows] == [
            :sequence, :sequence, :eos, :sequence, :sequence, :length, :length, :callback]
        @test vec(sum(out.cache_mask; dims=1)) == [3, 6, 4, 5, 3, 5, 0, 3]
        @test out.cache.position == 7
        @test batch().results == rows
        for b in 1:3
            row = rows[b]
            for t in row.trace
                prefix = row.generated_ids[1:t.step-1]
                choices = sort(unique([s[t.step] for s in sequences
                    if length(s) >= t.step && s[1:t.step-1] == prefix]))
                @test t.distribution.token_ids == choices
                @test t.sampled_probability ≈ 1 / length(choices)
                @test t.model_logprob ≈ -log(p.spec.vocab_size)
            end
            req = requests[b]
            single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
                strategy=:sample, sample_uniforms=draws[:, b], allowed_token_sequences=sequences,
                max_new_tokens=5, stop_token_ids=stops[b], capture_distribution=true,
                top_logprobs=3, cache=:static)
            @test single.stop_reason == row.stop_reason
            @test single.trace == row.trace
            @test single.cache.position == length(row.token_ids) - 1
        end

        # Mutating nested inputs during the first callback must not affect
        # another column, a later step or the already returned snapshots.
        function mutate(b, id)
            if b == 1 && !isempty(sequences)
                fill!(first(sequences), 31)
                empty!(sequences)
                empty!(first(custom))
                empty!(bias)
                empty!(stops[3])
                empty!(overrides)
            end
            return b == 8 && id == 9 ? :stop : nothing
        end
        @test batch(; cache=out.cache, on_token=mutate).results == rows
        @test isempty(sequences)
    end
end

@testset "Chapter 198 — terminal text flush, callbacks and preflight" begin
    f = _ch151_video_fixture()
    args = (f.tower, f.parameters, f.tokenizer)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    ids(text) = encode(f.tokenizer, text; add_special_tokens=false)
    left, right = ids("A你"), ids("🌍XY")
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        cache=:static, max_new_tokens=8, stop_token_ids=Int[])
    single(; kw...) = generate_hf_qwen3_vl(args..., chats[1]; options..., kw...)
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; options..., kw...)
    pieces = [String[], String[]]
    out = batch(; allowed_token_sequences=[left],
        sampling_by_request=[nothing, (; allowed_token_sequences=[right])],
        on_text=(b, piece) -> push!(pieces[b], piece), stop_strings_by_request=["你!", "XY"])
    @test [r.generated_ids for r in out.results] == [left, right]
    @test [r.stop_reason for r in out.results] == [:sequence, :stop_string]
    @test [r.completion for r in out.results] == join.(pieces) == ["A你", "🌍"]
    @test out.cache.position == maximum(out.prompt_lengths) + length(right) - 1
    ended = single(; allowed_token_sequences=[left], stop_strings="你!",
        on_text=piece -> piece == "你" ? :stop : nothing)
    @test ended.completion == "A你"
    @test ended.stop_reason === :callback
    eos = single(; allowed_token_sequences=[left], stop_token_ids=[last(left)],
        on_token=id -> id == last(left) ? :stop : nothing)
    @test eos.stop_reason === :eos
    @test eos.generated_ids == left

    cache = out.cache
    before, calls = _ch159_snapshot(cache), f.tower.calls[]
    rng = MersenneTwister(198)
    for bad in ((; allowed_token_sequences=[Int[]]),
                (; allowed_token_sequences=[[3], [3, 4]]),
                (; allowed_token_sequences=[[1, 0]]),
                (; allowed_token_ids=[2], allowed_token_sequences=[[3, 4]]))
        @test_throws ArgumentError batch(; rng, cache, strategy=:sample, max_new_tokens=[8, 0],
            sampling_by_request=[nothing, bad])
        @test_throws ArgumentError single(; rng, bad...)
    end
    @test_throws ArgumentError batch(; rng, cache, allowed_token_sequences=[left],
        max_new_tokens=[8, 3])
    @test_throws ArgumentError batch(; rng, cache, allowed_token_sequences=[left],
        stop_token_ids_by_request=[nothing, [first(left)]])
    @test_throws ArgumentError batch(; rng, cache, allowed_token_sequences=[left],
        sampling_by_request=[nothing, (; allowed_token_ids=[1])])
    @test_throws ArgumentError batch(; rng, cache, allowed_token_ids=[1],
        sampling_by_request=[nothing, (; allowed_token_sequences=[right])])
    @test_throws ArgumentError single(; allowed_token_sequences=[left], max_new_tokens=3)
    @test_throws ArgumentError single(; allowed_token_sequences=[left], stop_token_ids=[first(left)])
    @test isequal(_ch159_snapshot(cache), before)
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(198))
end
