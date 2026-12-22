using Test, LifeAI
using BFloat16s: BFloat16
if !isdefined(@__MODULE__, :_ch45_tiny_text_parameters)
    include(joinpath(@__DIR__, "..", "..", "episode09_qwen3_vl_multimodal_perception",
        "chapter45_qwen3_vl_dynamic_decode", "test_qwen3_vl_dynamic_decode.jl"))
end
function _ch158_convert(x, T)
    x isa NamedTuple && return NamedTuple{keys(x)}(map(v -> _ch158_convert(v, T), values(x)))
    x isa Tuple && return map(v -> _ch158_convert(v, T), x)
    x isa AbstractArray{<:AbstractFloat} && return T.(x)
    return x
end
@testset "Chapter 158 left-padded batched generation" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        visual = _ch45_tiny_prefill_inputs()
        visual = merge(visual, (; vision_features=_ch158_convert(visual.vision_features, T)))
        n = 3
        layout = Qwen3VLRopeLayout(repeat(reshape(0:(n-1), 1, n, 1), 3, 1, 1),
            zeros(Int, 1, 1), falses(n, 1), trues(n, 1))
        text = (;input_ids=[2, 3, 4], rope_layout=layout)
        requests = [visual, text]
        out = generate_hf_qwen3_vl_batch_tokens(p, requests; max_new_tokens=4,
            stop_token_ids=Int[], capture_logits=true)
        @test out.attention_mask[:, 2] == [false, false, false, false, false, true, true, true]
        @test all(size(layer.keys, 4) == 2 for layer in out.cache_layers)
        for b in 1:2
            request = requests[b]
            single = generate_hf_qwen3_vl_tokens(p, request.input_ids, request.rope_layout;
                vision_features=get(request, :vision_features, nothing), max_new_tokens=4,
                stop_token_ids=Int[], capture_logits=true)
            @test out.results[b].generated_ids == single.generated_ids
            for (batched, individual) in zip(out.results[b].trace, single.trace)
                @test Float32.(batched.logits) ≈ Float32.(individual.logits) atol=(T === Float32 ? 2f-6 : 0.002f0)
                @test all(isfinite, batched.logits)
            end
        end
        zero = generate_hf_qwen3_vl_batch_tokens(p, requests; max_new_tokens=0)
        @test all(isempty(r.generated_ids) for r in zero.results)
        @test size(zero.cache_mask) == (0, 2)
        @test all(layer -> layer.keys === nothing, zero.cache_layers)
        eos = out.results[1].generated_ids[1]
        stopped = generate_hf_qwen3_vl_batch_tokens(p, requests; max_new_tokens=4, stop_token_ids=[eos])
        @test stopped.results[1].stop_reason == :eos
        @test length(stopped.results[1].generated_ids) == 1
        @test count(stopped.cache_mask[:, 1]) == 8
        @test stopped.results[2].generated_ids == first(out.results[2].generated_ids,
            something(findfirst(==(eos), out.results[2].generated_ids), 4))
        @test count(stopped.cache_mask[:, 2]) == 2 + length(stopped.results[2].generated_ids)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, [(;input_ids=[1])])
        invalid = deepcopy(text)
        invalid.rope_layout.attention_mask[1, 1] = false
        @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, [visual, invalid])
        @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, [])
        @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, requests; max_new_tokens=-1)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, requests; pad_token_id=0)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, requests; max_prefill_tokens=7)
    end
end
