using Test, LifeAI
using Random: MersenneTwister

# Reference implementation checks whole prefixes one character at a time.
function _ch192_reference(text, stops)
    prefix = ""
    for ch in text
        prefix *= ch
        matches = filter(stop -> endswith(prefix, stop), stops)
        if !isempty(matches)
            return String(chop(prefix; tail=maximum(length, matches))), true
        end
    end
    return prefix, false
end

@testset "Chapter 192 — literal overlaps, malformed bytes and arbitrary chunks" begin
    rng = MersenneTwister(192)
    word(n) = String(rand(rng, collect("aab你🌍�"), n))
    cases = [
        ("XabababacY", ["ababac", "abac"]),
        ("Z你好🌍xyz", ["🌍x", "好🌍x", "你好🌍x"]),
        ("abcde", ["abcde", "bc"]),
        ("你🌍", ["你🌍!"]),
        ("x.*y", [".*"]),
    ]
    for _ in 1:64
        push!(cases, (word(24), [word(rand(rng, 1:7)) for _ in 1:4]))
    end
    for (text, stops) in cases, errors in (:strict, :replace)
        bytes = collect(codeunits(text))
        if errors === :replace
            insert!(bytes, rand(rng, eachindex(bytes)), 0xff)
            push!(bytes, 0xe4)
        end
        expected, hit = _ch192_reference(LifeAI._decode_utf8(bytes; errors), stops)
        matcher = only(LifeAI._qwen3_text_matchers(stops, nothing, 1))
        chunks = collect(Iterators.partition(bytes, rand(rng, 1:8)))
        pending, pieces = UInt8[], String[]
        for (i, chunk) in enumerate(chunks)
            piece = LifeAI._qwen3_stream_piece!(pending, matcher, chunk, i == length(chunks), errors)
            push!(pieces, piece)
            matcher.matched && break
        end
        @test all(isvalid, pieces)
        @test matcher.matched == hit
        @test join(pieces) == expected
    end
end

@testset "Chapter 192 — independent Qwen3-VL stop strings" begin
    f = _ch151_video_fixture()
    tied = merge(f.parameters, (; final_norm=zero.(f.parameters.final_norm)))
    args = (f.tower, tied, f.tokenizer)
    vocab = tied.spec.vocab_size
    ids(s) = encode(f.tokenizer, s; add_special_tokens=false)
    draws(tokens) = (tokens .- 0.5) ./ vocab
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        strategy=:sample, top_k=vocab, top_p=1f0, cache=:static)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    left, right = ids("A你!B"), ids("🌍XY")
    @test length(left) == length(right) == 6
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; options...,
        max_new_tokens=6, sample_uniforms=draws(hcat(left, right)), kw...)
    single(tokens; kw...) = generate_hf_qwen3_vl(args..., chats[1]; options...,
        max_new_tokens=length(tokens), sample_uniforms=draws(tokens), kw...)
    baseline = batch()
    cache = baseline.cache
    shared, override = ["你!", "🌍"], ["XY"]
    seen = [Int[], Int[]]
    events = Tuple{Int,Int,String}[]
    function receive(b, id)
        push!(seen[b], id)
        empty!(shared)
        empty!(override)
    end
    replay = batch(; cache, stop_strings=shared, stop_strings_by_request=[nothing, override],
        on_token=receive, on_text=(b, s) -> push!(events, (b, length(seen[b]), s)))
    @test isempty(shared) && isempty(override)
    @test events == [(1, 1, "A"), (2, 4, "🌍")]
    @test seen == [left[1:5], right] == [r.generated_ids for r in replay.results]
    @test [r.completion for r in replay.results] == ["A", "🌍"]
    @test all(r -> r.stop_reason === :stop_string, replay.results)
    @test vec(sum(replay.cache_mask; dims=1)) == replay.prompt_lengths + [4, 5]
    for b in 1:2
        result = replay.results[b]
        @test result.trace == baseline.results[b].trace[1:length(seen[b])]
        prompt = decode(f.tokenizer, result.prompt_ids; skip_special_tokens=true)
        @test result.text == prompt * result.completion
    end

    # Disable inherited stops in one column and finish the other at its
    # first character. No callback is needed to enable matching.
    dynamic = batch(; cache=:dynamic, stop_strings=["A", "🌍"],
        stop_strings_by_request=["A", String[]])
    @test isempty(dynamic.results[1].completion)
    @test dynamic.results[1].generated_ids == left[1:1]
    @test dynamic.results[2].trace == baseline.results[2].trace
    @test dynamic.results[2].completion == "🌍XY"
    @test dynamic.results[2].stop_reason === :length

    before, calls = _ch159_snapshot(cache), f.tower.calls[]
    rng = MersenneTwister(192)
    for invalid in ((; stop_strings=""), (; stop_strings=String(UInt8[0xff])),
                    (; stop_strings=["a", 1]), (; stop_strings=42),
                    (; stop_strings_by_request=["one"]), (; stop_strings_by_request="ab"),
                    (; stop_strings_by_request=fill("a", 1, 2)),
                    (; stop_strings_by_request=[nothing, [""]]))
        @test_throws ArgumentError batch(; cache, rng, sample_uniforms=nothing,
            max_new_tokens=[6, 0], invalid...)
        @test isequal(_ch159_snapshot(cache), before)
    end
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(192))
    @test_throws ErrorException batch(; cache, stop_strings="你!",
        on_text=(b, s) -> error("cancel"))
    @test cache.position == cache.active_batch_size == 0
    recovered = batch(; cache, stop_strings="absent")
    for (actual, expected) in zip(recovered.results, baseline.results)
        @test actual.trace == expected.trace
        @test actual.completion == expected.completion
        @test actual.text == expected.text
    end

    pieces = String[]
    eos = first(f.tokenizer.eos_ids)
    for tokens in (left[1:4], vcat(left[1:4], eos))
        empty!(pieces)
        short = single(tokens; stop_strings=("你!",), on_text=s -> push!(pieces, s))
        @test pieces == ["A", "你"]
        @test short.completion == join(pieces)
        @test short.stop_reason === (last(tokens) == eos ? :eos : :length)
    end
    # Skipped special tokens contribute no text and cannot break a match.
    hidden = single(vcat(left[1:4], eos, left[5:6]); stop_token_ids=Int[], stop_strings="你!")
    @test hidden.completion == "A"
    @test hidden.stop_reason === :stop_string
    @test last(hidden.generated_ids) == left[5]
    visible = single([eos]; cache=:dynamic, skip_special_tokens=false,
        stop_strings=decode(f.tokenizer, [eos]), on_token=id -> :stop)
    @test visible.stop_reason === :eos && isempty(visible.completion)
    priority = single(left; on_token=id -> id == left[5] ? :stop : nothing, stop_strings="你!")
    @test priority.stop_reason === :stop_string
    @test priority.completion == "A"
    @test length(priority.cache) == length(priority.prompt_ids) + 4
    @test_throws ArgumentError single(left[1:2]; cache=priority.cache, decode_errors=:strict,
        stop_strings="你!")
    @test isempty(priority.cache)
    @test single(left[1:2]; stop_strings="�").completion == "A"
end
