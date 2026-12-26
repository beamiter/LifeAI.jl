using Test, LifeAI
using Random: MersenneTwister

@testset "Chapter 191 — incremental UTF-8 decoding" begin
    pending = UInt8[]
    piece! = LifeAI._qwen3_utf8_piece!
    @test piece!(pending, UInt8[0x41, 0xe4]) == "A"
    @test piece!(pending, UInt8[0xbd]) == ""
    @test piece!(pending, UInt8[0xa0, 0xff, 0x21, 0xf0]) == "你�!"
    @test piece!(pending, (); final=true) == "�"
    @test isempty(pending)
    @test_throws ArgumentError piece!(pending, UInt8[0xf0, 0x9f]; final=true, errors=:strict)

    # Include malformed, overlong and truncated encodings. Chunk boundaries
    # must not change the number of replacement characters.
    rng = MersenneTwister(191)
    for _ in 1:64
        bytes = rand(rng, UInt8, rand(rng, 0:64))
        pieces = String[]
        empty!(pending)
        for chunk in Iterators.partition(bytes, rand(rng, 1:5))
            push!(pieces, piece!(pending, chunk))
            @assert length(pending) <= 3
        end
        push!(pieces, piece!(pending, (); final=true))
        @test join(pieces) == LifeAI._decode_utf8(bytes; errors=:replace)
    end
end

@testset "Chapter 191 — text callbacks follow the generated IDs" begin
    f = _ch151_video_fixture()
    # With equal logits a midpoint draw selects the desired 1-based ID.
    tied = merge(f.parameters, (; final_norm=zero.(f.parameters.final_norm)))
    args = (f.tower, tied, f.tokenizer)
    vocab = tied.spec.vocab_size
    draws(ids) = (ids .- 0.5) ./ vocab
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        strategy=:sample, top_k=vocab, top_p=1f0, cache=:static)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    eos = first(f.tokenizer.eos_ids)
    ids(s) = encode(f.tokenizer, s; add_special_tokens=false)
    left, right = ids("你!!"), ids("🌍!")
    @test length(left) == length(right) == 5
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; options...,
        max_new_tokens=5, sample_uniforms=draws(hcat(left, right)), kw...)
    single(tokens; kw...) = generate_hf_qwen3_vl(args..., chats[1]; options...,
        max_new_tokens=length(tokens), sample_uniforms=draws(tokens), kw...)

    seen = [Int[], Int[]]
    events = Tuple{Int,Int,String}[]
    function receive(b, piece)
        push!(events, (b, length(seen[b]), piece))
        return b == 1 ? :stop : nothing
    end
    result = batch(; on_token=(b, id) -> push!(seen[b], id), on_text=receive)
    @test events == [(1, 3, "你"), (2, 4, "🌍"), (2, 5, "!")]
    @test seen == [left[1:3], right] == [r.generated_ids for r in result.results]
    @test [r.completion for r in result.results] == ["你", "🌍!"]
    @test [r.stop_reason for r in result.results] == [:callback, :length]
    @test vec(sum(result.cache_mask; dims=1)) == result.prompt_lengths + [2, 4]

    cache = result.cache
    before = _ch159_snapshot(cache)
    calls = f.tower.calls[]
    @test_throws ArgumentError batch(; cache, on_text=s -> nothing)
    @test_throws ArgumentError single(left; on_text=(b, s) -> nothing)
    @test f.tower.calls[] == calls
    @test isequal(_ch159_snapshot(cache), before)
    @test_throws ErrorException batch(; cache, on_text=(b, s) -> error("cancel"))
    @test cache.position == cache.active_batch_size == 0
    empty!(events)
    short = batch(; cache, max_new_tokens=[0, 2], sample_uniforms=draws(hcat(left, right)[1:2, :]),
        on_text=(b, s) -> push!(events, (b, 0, s)))
    @test events == [(2, 0, "�")]
    @test [r.completion for r in short.results] == ["", "�"]
    @test_throws ArgumentError batch(; cache, max_new_tokens=[1, 5],
        on_text=(b, s) -> error("unexpected fragment"), decode_errors=:strict)
    @test cache.position == cache.active_batch_size == 0

    pieces = String[]
    output = single(vcat(left, eos); on_text=s -> push!(pieces, s))
    @test pieces == ["你", "!", "!"]
    @test output.completion == join(pieces)
    @test output.stop_reason === :eos
    empty!(pieces)
    visible = single([eos]; cache=:dynamic, skip_special_tokens=false,
        on_text=s -> (push!(pieces, s); :stop))
    @test only(pieces) == visible.completion == decode(f.tokenizer, [eos])
    @test visible.stop_reason === :eos
    empty!(pieces)
    truncated = single(left; on_token=id -> :stop, on_text=s -> push!(pieces, s))
    @test only(pieces) == truncated.completion == "�"
    @test truncated.generated_ids == left[1:1]
    @test truncated.stop_reason === :callback
    cache = output.cache
    @test_throws ArgumentError single(left[1:2]; cache, decode_errors=:strict,
        on_text=s -> error("unexpected fragment"))
    @test isempty(cache)
    @test_throws ErrorException single(left; cache, on_text=s -> error("cancel"))
    @test isempty(cache)
    stopped = single(left; cache, on_text=s -> :stop)
    @test stopped.stop_reason === :callback
    @test stopped.completion == "你"
    @test stopped.generated_ids == left[1:3]
end
