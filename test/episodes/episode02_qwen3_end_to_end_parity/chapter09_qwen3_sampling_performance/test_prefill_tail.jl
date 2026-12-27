using Test
using Random: Xoshiro
using Lux
using LifeAI: GPTModel, init_kv_cache, init_static_kv_cache, prefill, decode_step, generate_cached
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
            if init === init_kv_cache
                # Training still sees every position. Generation needs just
                # the last one, for both tied and independent output heads.
                train_logits, train_state = model(tokens, ps, st)
                tail, tail_state = LifeAI._generation_forward(model, tokens, ps, st)
                @test size(train_logits) == (model.vocab_size, n, batch_size)
                @test size(tail) == (model.vocab_size, 1, batch_size)
                @test tail ≈ train_logits[:, end:end, :] atol=2f-5
                @test tail_state == train_state
            end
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

        # A full-window request uses N prompt slots and all but the final
        # generated token. Smaller requests must not reserve the whole window.
        prompt = [7, 1, 3, 2, 4]
        for budget in (1, 4)
            slots = Int[]
            device(x) = (ndims(x) == 4 && push!(slots, size(x, 3)); x)
            opts = (; max_new_tokens=budget, temperature=0.8, top_k=9, top_p=0.95, min_p=0.2)
            left, right = Xoshiro(47), Xoshiro(47)
            expected = generate_cached(model, ps, st, prompt; opts..., rng=left)
            actual = generate_cached(model, ps, st, prompt; opts..., rng=right, cache=:static, device)
            @test actual == expected
            @test rand(left, UInt64) == rand(right, UInt64)
            @test slots == fill(length(prompt) + budget - 1, 2 * model.num_layers)
        end
        fail = _ -> error("unexpected cache allocation or device transfer")
        run_cached(n; cache=:static) = generate_cached(
            model, ps, st, prompt; cache, max_new_tokens=n, device=fail)
        @test run_cached(0) == (prompt, st)
        @test_throws ArgumentError run_cached(1; cache=:other)
        @test_throws ArgumentError run_cached(5)
        @test_throws ArgumentError run_cached(typemax(Int))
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
