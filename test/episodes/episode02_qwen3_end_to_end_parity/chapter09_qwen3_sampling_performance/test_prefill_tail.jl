using Test
using Random: Xoshiro
using Lux
using LifeAI: GPTModel, init_kv_cache, init_static_kv_cache, prefill, decode_step
import LifeAI

@testset "GPT prefill projects the requested tail and retains the full KV prefix" begin
    models = (
        GPTModel(37, 16, 4, 2; max_seq_len=8, num_kv_heads=2, use_qk_norm=true,
                 norm_type=:rmsnorm, mlp_type=:swiglu, tie_embeddings=true),
        GPTModel(37, 16, 4, 2; max_seq_len=8, use_rope=false,
                 position_embedding_type=:learned_absolute, use_bias=true),
    )
    for model in models
        ps, st = Lux.setup(Xoshiro(200), model)
        for init in (init_kv_cache, init_static_kv_cache), batch_size in (1, 2)
            prompt = batch_size == 1 ? [7, 1, 3, 2, 4] : [7 3; 1 5; 3 9; 2 6; 4 8]
            n = size(prompt, 1)
            tokens = reshape(prompt, n, batch_size)
            fresh() = init(model; batch_size)
            full, ref_cache, ref_state = prefill(model, ps, st, prompt, fresh())
            @test size(full) == (model.vocab_size, n, batch_size)

            # The five-argument kernels are also called directly by XLA.
            kernel = init === init_kv_cache ? LifeAI._dynamic_gpt_prefill_kernel :
                     LifeAI._static_gpt_prefill_kernel!
            @test first(kernel(model, tokens, ps, st, fresh())) == full
            next_token = batch_size == 1 ? 5 : [5, 11]
            ref_next, _, ref_next_state = decode_step(model, ps, ref_state, next_token, ref_cache)

            for keep in (0, 1, Int32(2), big(n))
                logits, cache, state = prefill(model, ps, st, prompt, fresh(); logits_to_keep=keep)
                k = keep == 0 ? n : Int(keep)
                @test size(logits) == (model.vocab_size, k, batch_size)
                if k == n
                    @test logits == full
                else
                    @test logits ≈ full[:, (end - k + 1):end, :] atol=2f-5
                end
                @test state == ref_state
                @test cache.position == n
                # Compare just the prompt. Static decode has already written
                # the next position in the reference buffers.
                for (layer, expected) in zip(cache.layers, ref_cache.layers)
                    @test layer.keys[:, :, 1:n, :] == expected.keys[:, :, 1:n, :]
                    @test layer.values[:, :, 1:n, :] == expected.values[:, :, 1:n, :]
                end
                next_logits, next_cache, next_state = decode_step(model, ps, state, next_token, cache)
                @test next_cache.position == n + 1
                @test next_logits == ref_next
                @test next_state == ref_next_state
            end
        end
    end
end

@testset "Invalid prefill tails do not touch cache buffers or transfer tokens" begin
    model = GPTModel(19, 8, 2, 1; max_seq_len=4)
    ps, st = Lux.setup(Xoshiro(201), model)
    for init in (init_kv_cache, init_static_kv_cache)
        cache = init(model)
        device = _ -> error("unexpected device transfer")
        for bad in (false, true, -1, 4, 1.0, nothing, big(2)^100)
            @test_throws ArgumentError prefill(
                model, ps, st, [1, 2, 3], cache; logits_to_keep=bad, device)
        end
        @test isempty(cache)
        for layer in cache.layers
            @test layer.keys === nothing || all(iszero, layer.keys)
            @test layer.values === nothing || all(iszero, layer.values)
        end
        logits, populated, _ = prefill(model, ps, st, [4], cache; logits_to_keep=1)
        @test size(logits) == (model.vocab_size, 1, 1)
        @test populated.position == 1
    end
end
