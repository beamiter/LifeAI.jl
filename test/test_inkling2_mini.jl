using Test, Random, JSON3, LifeAI
import NNlib

function inkling2_test_weights(path; window=2, local_heads=2, local_kv_heads=1, max_context=16)
    cfg = (
        model_type="inkling2_loop", eos_token_id=31, image_token_id=30,
        quantization_config=(quant_method="modelopt", quant_algo="NVFP4"),
        text_config=(
            hidden_size=16, num_hidden_layers=5, vocab_size=32, unpadded_vocab_size=32,
            model_max_length=max_context, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            swa_num_attention_heads=local_heads, swa_num_key_value_heads=local_kv_heads, swa_head_dim=4,
            local_layer_ids=[0,2,4], sliding_window_size=window, d_rel=3, rel_extent=3,
            sconv_kernel_size=3, n_layers_per_attn_res_block=1,
            loop_config=(core_start=1, core_end=4, num_passes=3, gate_rank=4),
            n_routed_experts=3, num_experts_per_tok=2, intermediate_size=16,
            rms_norm_eps=1f-6, qk_l2_clip_threshold=2f0, rel_l2_clip_threshold=2f0,
            log_scaling_n_floor=2, log_scaling_alpha=0.1f0, route_scale=3f0,
            mlp_gate_softcap=4f0, mlp_up_softcap=25f0, final_logit_softcapping=30f0,
        ),
        vision_config=(
            text_hidden_size=16, hidden_size=8, num_hidden_layers=2,
            num_attention_heads=2, native_patch_size=2, adapter_merge_size=2,
            posemb_grid_size=4, mlp_ratio=2.0, projection_hidden_dim=12, layer_norm_eps=1f-5,
        ),
    )
    write(joinpath(path, "config.json"), JSON3.write(cfg))
    rng = Xoshiro(56)
    header = Dict{String,Any}()
    data = UInt8[]
    function tensor(name, shape; dtype="F32", values=nothing)
        if values === nothing
            values = dtype == "F32" ? 0.2f0 .* randn(rng, Float32, shape) : rand(rng, UInt8, shape)
            endswith(name, "norm.weight") && (values .+= 1f0)
        end
        start = length(data)
        append!(data, reinterpret(UInt8, vec(permutedims(values, reverse(1:length(shape))))))
        header[name] = (; dtype, shape, data_offsets=(start, length(data)))
    end

    p = "model.llm"
    for (name, shape) in (
            ("embed.weight", (32,16)), ("unembed.weight", (32,16)), ("embed_norm.weight", (16,)),
            ("norm.weight", (16,)), ("attn_res.output_query", (16,)),
            ("middle_cycle_cross_pass_queries", (6,16)), ("middle_cycle_cross_pass_kv_queries", (6,16)))
        tensor("$p.$name", shape)
    end
    for i in 0:4
        l = "$p.layers.$i"
        local_layer = iseven(i)
        heads, kv = local_layer ? (local_heads, local_kv_heads) : (4,2)
        for (name, shape) in (
                ("wq_du.weight", (4heads,16)), ("wk_dv.weight", (4kv,16)), ("wv_dv.weight", (4kv,16)),
                ("wo_ud.weight", (16,4heads)), ("gate_attn.weight", (4heads,16)),
                ("attn_sink_proj.weight", (heads,16)), ("q_l2_clip.scale", (heads,4)),
                ("wr_du.weight", (3heads,16)), ("rel_l2_clip.scale", (heads,3)),
                ("rel_logits_proj.proj", (3,local_layer ? window : 3)))
            tensor("$l.attn.$name", shape)
        end
        for kind in ("k", "v")
            if local_layer
                tensor("$l.attn.$(kind)_sconv.weight", (4kv,1,3))
            else
                tensor("$l.attn.$(kind)_sconv.static_w", (3,4kv))
                tensor("$l.attn.$(kind)_sconv.weight_proj", (3kv,16))
            end
        end
        for norm in (local_layer ? ("attn_norm",) : ("q_input_norm", "k_input_norm", "v_input_norm"))
            tensor("$l.$norm.weight", (16,))
        end
        for name in ("attn_sconv", "mlp_sconv")
            tensor("$l.$name.weight", (16,1,3))
        end
        tensor("$l.mlp_norm.weight", (16,))
        tensor("$p.attn_res.mlp_queries.$i", (16,))
        i == 0 || tensor("$p.attn_res.attn_queries.$(i-1)", local_layer ? (16,) : (3,16))
        if 1 <= i <= 3
            for kind in ("attn", "k", "v", "mlp"), (name, shape) in
                    (("down", (4,32)), ("forget", (16,4)), ("gain", (16,4)))
                tensor("$l.controllers.$kind.$(name)_weight", shape)
            end
        end
        tensor("$l.mlp.gate.weight", (3,16))
        tensor("$l.mlp.gate.bias", (3,))
        for (name, rows) in (("w13_weight", 32), ("w2_weight", 16))
            pre = "$l.mlp.experts.$name"
            tensor(pre, (3,rows,8); dtype="U8")
            tensor(pre*"_scale", (3,rows,1); dtype="F8_E4M3",
                values=rand(rng, 0x2e:0x35, 3, rows, 1))
            tensor(pre*"_amax", (3,); values=Float32[0.8, 0.9, 1.0])
            tensor(pre*"_outer_scale_denominator", (1,); values=Float32[4])
        end
    end

    p = "model.visual"
    for (name, shape) in (
            ("backbone.embeddings.patch_embedding.weight", (8,12)),
            ("backbone.embeddings.position_embedding", (16,8)),
            ("backbone.embeddings.class_embedding", (8,)), ("backbone.embeddings.cls_position_embedding", (8,)),
            ("backbone.ln_pre.weight", (8,)), ("backbone.ln_pre.bias", (8,)),
            ("proj_in.weight", (12,32)), ("proj_out.weight", (16,12)))
        tensor("$p.$name", shape)
    end
    for i in 0:1
        l = "$p.backbone.layers.$i"
        for kind in ("q", "k", "v", "out")
            tensor("$l.self_attn.$(kind)_proj.weight", (8,8))
            tensor("$l.self_attn.$(kind)_proj.bias", (8,))
        end
        for j in 1:2
            tensor("$l.ln_$j.weight", (8,))
            tensor("$l.ln_$j.bias", (8,))
            tensor("$l.ls_$j.gamma", (8,))
        end
        tensor("$l.mlp.c_fc.weight", (16,8))
        tensor("$l.mlp.c_fc.bias", (16,))
        tensor("$l.mlp.c_proj.weight", (8,16))
        tensor("$l.mlp.c_proj.bias", (8,))
    end
    json = JSON3.write(header)
    open(joinpath(path, "model.safetensors"), "w") do io
        write(io, htol(UInt64(ncodeunits(json))), json, data)
    end
end

function inkling2_test_failed_append(cache, tokens, slots)
    model = cache.model
    position = cache.position
    previous_visits = cache.visits
    saved = [(Array(cache.visits[slot].keys), Array(cache.visits[slot].values)) for slot in slots]
    bad_output = similar(model.text.output, size(model.text.output, 1), size(model.text.output, 2) + 1)
    cache.model = LifeAI.Inkling2MiniModel(model.config, merge(model.text, (; output=bad_output)),
        model.vision, model.device)
    try
        @test_throws DimensionMismatch inkling2_forward!(cache, tokens)
    finally
        cache.model = model
    end
    @test cache.position == position
    @test cache.visits === previous_visits
    for (slot, (keys, values)) in zip(slots, saved)
        @test Array(cache.visits[slot].keys) == keys
        @test Array(cache.visits[slot].values) == values
    end
end

function inkling2_test_global_kv(model)
    @testset "Lazy global KV growth and rollback" begin
        ids = [3, 9, 1, 7, 8, 3, 6, 4, 11, 10, 9, 5, 2, 7]
        limit = length(ids)
        cache = Inkling2MiniCache(model; capacity=limit)
        global_slots = [2, 4, 5, 7, 8, 10]
        sliding_slots = [1, 3, 6, 9, 11]

        function check_layout(position, backing_capacity)
            @test cache.position == position
            for slot in global_slots
                visit = cache.visits[slot]
                @test size(visit.keys, 2) == size(visit.values, 2) == position
                @test visit.kv_range == 1:position
                @test size(visit.kv_storage.keys, 2) ==
                    size(visit.kv_storage.values, 2) == backing_capacity
            end
            for slot in sliding_slots
                visit = cache.visits[slot]
                @test length(visit.kv_range) == 1
                @test size(visit.kv_storage.keys, 2) <= 3
                @test size(visit.keys, 2) == size(visit.values, 2) == 1
            end
            return [cache.visits[slot].kv_storage for slot in global_slots]
        end

        first = inkling2_forward!(cache, ids[1:3])
        exact = check_layout(3, 3)
        @test all(cache.visits[slot].keys === storage.keys &&
            cache.visits[slot].values === storage.values for (slot, storage) in zip(global_slots, exact))
        # Slots 2 and 5 revisit the same physical layer and need distinct storage.
        @test exact[1].keys !== exact[3].keys
        @test exact[1].values !== exact[3].values

        second = inkling2_forward!(cache, ids[4:5])
        grown = check_layout(5, 6)
        @test all(a.keys !== b.keys && a.values !== b.values for (a, b) in zip(exact, grown))

        # Fail at the vocabulary projection, after every decoder visit can write
        # position 6 into spare backing storage. The live prefix must stay valid.
        inkling2_test_failed_append(cache, ids[7:7], global_slots)

        third = inkling2_forward!(cache, ids[6:6])
        reused = check_layout(6, 6)
        @test all(a.keys === b.keys && a.values === b.values for (a, b) in zip(grown, reused))

        fourth = inkling2_forward!(cache, ids[7:9])
        check_layout(9, 12)
        fifth = inkling2_forward!(cache, ids[10:12])
        check_layout(12, 12)
        sixth = inkling2_forward!(cache, ids[13:14])
        check_layout(limit, limit)
        @test_throws ArgumentError inkling2_forward!(cache, [2])

        expected = inkling2_forward!(Inkling2MiniCache(model; capacity=limit), ids)
        @test Array(hcat(first, second, third, fourth, fifth, sixth)) ≈ Array(expected) atol=5f-5 rtol=5f-5

        @test reset_inkling2_cache!(cache) === cache
        @test cache.position == 0
        @test all(isnothing, cache.visits)
        @test Array(inkling2_forward!(cache, ids[1:3])) ≈ Array(first) atol=5f-5 rtol=5f-5
        reset = check_layout(3, 3)
        @test all(a.keys !== b.keys && a.values !== b.values for (a, b) in zip(exact, reset))
    end
end

function inkling2_test_strided_kv(model, visit)
    k, v = Array(visit.keys), Array(visit.values)
    d, n, heads = size(k)
    @test heads == 2
    queries = reshape(Float32.(1:(4d*heads)) ./ 37f0, d, 4, heads)
    weights = reshape(Float32.(1:(4n*heads)) ./ 19f0, n, 4, heads)
    scores = Array(LifeAI._inkling2_key_scores(visit.keys, model.device(queries)))
    context = Array(LifeAI._inkling2_value_context(visit.values, model.device(weights)))
    for head in 1:heads
        @test scores[:, :, head] ≈ transpose(k[:, :, head]) * queries[:, :, head] atol=1f-6 rtol=1f-5
        @test context[:, :, head] ≈ v[:, :, head] * weights[:, :, head] atol=1f-6 rtol=1f-5
    end
end

function inkling2_test_sliding_kv(model)
    @testset "Sliding KV reuse, compaction and rollback" begin
        ids = [3, 9, 1, 7, 8, 3, 6, 4, 11, 10, 9, 5, 2, 7, 12, 13, 14, 6]
        chunks = (1:2, 3:3, 4:4, 5:5, 6:6, 7:7, 8:8, 9:9, 10:15, 16:16, 17:17, 18:18)
        cache = Inkling2MiniCache(model; capacity=length(ids))
        sliding_slots = (1, 3, 6, 9, 11)
        c = model.config.text
        budget = min(cache.capacity, c.window + max(1, c.window ÷ 4))
        failed_reuse = false
        failed_compaction = false
        checked_stride = false
        logits = Matrix{Float32}[]

        for chunk in chunks
            before = [cache.visits[slot] for slot in sliding_slots]
            previous = first(before)
            if previous !== nothing && length(chunk) == 1
                allocated = size(previous.kv_storage.keys, 2)
                has_room = last(previous.kv_range) < allocated
                if has_room && !failed_reuse
                    # The decoder will write a spare slot in the live backing
                    # before the vocabulary projection fails. Retry with a different token.
                    inkling2_test_failed_append(cache, [30], sliding_slots)
                    failed_reuse = true
                elseif !has_room && allocated == budget && !failed_compaction
                    # A full backing forces a fresh buffer and a suffix copy.
                    inkling2_test_failed_append(cache, [30], sliding_slots)
                    failed_compaction = true
                end
            end

            push!(logits, Array(inkling2_forward!(cache, ids[chunk])))
            @test cache.position == last(chunk)
            retained = min(cache.position, c.window - 1)
            for (slot, old) in zip(sliding_slots, before)
                visit = cache.visits[slot]
                storage = visit.kv_storage
                @test size(visit.keys) == size(visit.values) == (c.local_dim, retained, 2)
                @test retained <= size(storage.keys, 2) == size(storage.values, 2) <= budget
                @test length(visit.kv_range) == retained
                for (active, backing) in ((visit.keys, storage.keys), (visit.values, storage.values))
                    if active === backing
                        @test visit.kv_range == axes(backing, 2)
                    else
                        @test parent(active) === backing
                        @test parentindices(active)[2] == visit.kv_range
                    end
                end

                if old === nothing
                    @test size(storage.keys, 2) == length(chunk)
                elseif length(chunk) == 1
                    allocated = size(old.kv_storage.keys, 2)
                    if last(old.kv_range) < allocated
                        @test storage.keys === old.kv_storage.keys
                        @test storage.values === old.kv_storage.values
                        @test last(visit.kv_range) == last(old.kv_range) + 1
                    else
                        @test storage.keys !== old.kv_storage.keys
                        @test storage.values !== old.kv_storage.values
                        @test last(visit.kv_range) == length(old.kv_range) + 1
                        if allocated == budget
                            @test last(visit.kv_range) < last(old.kv_range)
                            @test size(storage.keys, 2) == budget
                        end
                    end
                elseif length(chunk) > budget
                    @test storage.keys !== old.kv_storage.keys
                    @test storage.values !== old.kv_storage.values
                end
            end

            visit = cache.visits[first(sliding_slots)]
            if !checked_stride && first(visit.kv_range) > 1
                inkling2_test_strided_kv(model, visit)
                checked_stride = true
            end
        end
        @test failed_reuse && failed_compaction && checked_stride

        complete = Inkling2MiniCache(model; capacity=length(ids))
        expected = Array(inkling2_forward!(complete, ids))
        @test hcat(logits...) ≈ expected atol=5f-5 rtol=5f-5
        for slot in sliding_slots
            @test Array(cache.visits[slot].keys) ≈ Array(complete.visits[slot].keys) atol=5f-5 rtol=5f-5
            @test Array(cache.visits[slot].values) ≈ Array(complete.visits[slot].values) atol=5f-5 rtol=5f-5
        end
    end
end

function inkling2_test_residual_mix(device)
    rng = Xoshiro(218)
    hidden = 16
    bits(x) = reinterpret(UInt32, Array(x))

    @testset "Prepared residual mixing" begin
        for tokens in (1, 7), history in (0, 1, 3)
            partial_host = randn(rng, Float32, hidden, tokens)
            partial_host[1:2, 1] = Float32[0, -0.0]
            partial = device(partial_host)
            blocks = typeof(partial)[device(randn(rng, Float32, hidden, tokens)) for _ in 1:history]

            # Use the unchanged RMS primitive. Keep the old permutations
            # and output slices as the reference for the new reshape paths.
            count = history + 1
            source = reshape(hcat(blocks..., partial), hidden, tokens, count)
            reference = permutedims(LifeAI._inkling2_rms(source, 1f-6), (1, 3, 2))
            prepared = LifeAI._inkling2_prepare_mix(blocks, partial)
            snapshot = copy(bits(prepared))
            @test size(prepared) == (hidden, count, tokens)
            @test snapshot == bits(reference)

            for queries in (1, 3, 1)
                q = device(randn(rng, Float32, hidden, queries))
                scores = transpose(q) * reshape(reference, hidden, :)
                weights = NNlib.softmax(
                    permutedims(reshape(scores, queries, count, tokens), (2, 1, 3)) .*
                    inv(sqrt(Float32(hidden))); dims=1,
                )
                mixed = NNlib.batched_mul(reference, weights)
                expected = ntuple(i -> mixed[:, i, :], queries)
                reused = LifeAI._inkling2_mix_prepared(prepared, q)
                normal = LifeAI._inkling2_mix(blocks, partial, q)
                @test map(size, reused) == ntuple(_ -> (hidden, tokens), queries)
                @test map(bits, reused) == map(bits, expected)
                @test map(bits, normal) == map(bits, expected)
                @test bits(prepared) == snapshot
            end
        end
    end

    @testset "Residual gate normalization reuse" begin
        rank, eps = 4, 1f-6
        for tokens in (1, 7)
            input = device(randn(rng, Float32, hidden, tokens))
            normalized = LifeAI._inkling2_rms(input, eps)
            snapshot = copy(bits(normalized))
            for _ in 1:3
                controller = (
                    down=device(randn(rng, Float32, rank, 2hidden)),
                    forget=device(randn(rng, Float32, hidden, rank)),
                    gain=device(randn(rng, Float32, hidden, rank)),
                )
                message = device(randn(rng, Float32, hidden, tokens))
                gate_hidden = controller.down * vcat(
                    LifeAI._inkling2_rms(input, eps), LifeAI._inkling2_rms(message, eps),
                )
                expected = (1f0 .- tanh.(controller.forget * gate_hidden)) .* input .+
                    tanh.(controller.gain * gate_hidden) .* message
                @test bits(LifeAI._inkling2_gate(controller, input, message, eps)) == bits(expected)
                @test bits(LifeAI._inkling2_gate(controller, input, message, eps, normalized)) == bits(expected)
            end
            @test bits(normalized) == snapshot
        end
    end
end

inkling2_test_residual_mix(identity)

@testset "Inkling 2 Mini packed checkpoint and looped cache" begin
    mktempdir() do path
        inkling2_test_weights(path)
        model = load_hf_inkling2_mini(path)
        p = "model.llm.layers.0.mlp.experts.w13_weight"
        reader = open_safetensors_reader(path)
        packed = read_safetensors_tensor(reader, p; target_dtype=UInt8)
        scales = read_safetensors_tensor(reader, p*"_scale"; target_dtype=UInt8)
        block = model.text.layers[1].gate_up
        reconstructed = LifeAI._inkling2_dequantize(block, 2, reshape(UInt8[0,4], 2,1,1,1))
        fp4 = Float32[0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6]
        code = packed[2,4,8]
        scale_code = scales[2,4,1]
        scale = (1f0 + Float32(scale_code & 7)/8f0) * 2f0^(Int(scale_code >> 3)-7)
        @test reconstructed[4,15] ≈ fp4[(code & 15)+1] * scale * 0.225f0
        @test reconstructed[4,16] ≈ fp4[(code >> 4)+1] * scale * 0.225f0
        @test_throws ArgumentError read_safetensors_tensor(reader, "model.llm.norm.weight"; target_dtype=UInt8)

        image = reshape(UInt8.(0:44), 3, 5, 3)
        @test size(inkling2_image_features(model, image)) == (16,2)
        features = inkling2_image_features(model, image)
        @test all(isfinite, features)
        @test features != inkling2_image_features(model, reverse(image; dims=1))
        ids = [3, 31, 31, 9, 1, 7, 8, 3]
        complete = Inkling2MiniCache(model; capacity=8)
        logits = inkling2_forward!(complete, ids; image_features=features)
        @test size(logits) == (32,8)
        @test all(isfinite, logits)
        @test length(complete.visits) == 11
        @test size(complete.visits[1].keys,2) == 1
        @test size(complete.visits[2].keys,2) == length(ids)
        @test complete.visits[2].keys != complete.visits[5].keys
        @test_throws ArgumentError inkling2_forward!(complete, [2])
        @test complete.position == 8

        chunked = Inkling2MiniCache(model; capacity=8)
        a = inkling2_forward!(chunked, ids[1:2]; image_features=features[:,1:1])
        @test_throws DimensionMismatch inkling2_forward!(chunked, [31]; image_features=features)
        @test chunked.position == 2
        b = inkling2_forward!(chunked, ids[3:6]; image_features=features[:,2:2])
        c = inkling2_forward!(chunked, ids[7:8])
        @test hcat(a,b,c) ≈ logits atol=2f-5 rtol=2f-5
        @test reset_inkling2_cache!(chunked) === chunked
        @test chunked.position == 0
        @test all(isnothing, chunked.visits)
        @test inkling2_forward!(chunked, ids; image_features=features, last_only=true) ≈ logits[:,end:end]
        inkling2_test_global_kv(model)

        @testset "Native backend selection" begin
            @test_throws ArgumentError load_hf_inkling2_mini(path; expert_backend=:native)
            @test_throws ArgumentError load_hf_inkling2_mini(path; expert_backend=:native,
                native_library_dir="")
            @test_throws ArgumentError load_hf_inkling2_mini(path; expert_backend=:native,
                native_library_dir=path, device=identity)
            @test_throws ArgumentError load_hf_inkling2_mini(path; native_library_dir=path)
        end

        @testset "Prefill expert budget on CPU" begin
            for invalid in (-1, true, big(typemax(Int)) + 1)
                @test_throws ArgumentError Inkling2MiniCache(model; capacity=8,
                    prefill_expert_cache_bytes=invalid)
            end
            tokens = [3, 9, 1, 7, 8, 3]
            for budget in (0, 1 << 20)
                budgeted = Inkling2MiniCache(model; capacity=8, prefill_expert_cache_bytes=budget)
                baseline = Inkling2MiniCache(model; capacity=8)
                @test isequal(inkling2_forward!(budgeted, tokens), inkling2_forward!(baseline, tokens))
                @test budgeted.prefill_experts === nothing
                @test LifeAI._inkling2_generate(model, tokens; max_new_tokens=2, prefill_chunk=3,
                    prefill_expert_cache_bytes=budget) ==
                    LifeAI._inkling2_generate(model, tokens; max_new_tokens=2, prefill_chunk=3)
            end
        end
    end
end

mktempdir() do path
    inkling2_test_weights(path; window=4, local_heads=4, local_kv_heads=2, max_context=20)
    inkling2_test_sliding_kv(load_hf_inkling2_mini(path))
end

@testset "Inkling 2 Mini MXFP8 expert import" begin
    mktempdir() do path
        shape = (2,2,64)
        scale_shape = (2,2,2)
        # Stored layout is input-first. 0x38 and 0xc0 encode +1 and -2.
        weights = fill(UInt8(0x38), 64, 2, 2)
        weights[33:64,2,2] .= 0xc0
        scale = fill(UInt8(127), 2, 2, 2)
        scale[:,2,2] = UInt8[126, 129]
        header = Dict(
            "expert" => (dtype="F8_E4M3", shape=shape, data_offsets=(0, length(weights))),
            "expert_scale" => (dtype="U8", shape=scale_shape,
                data_offsets=(length(weights), length(weights)+length(scale))),
        )
        json = JSON3.write(header)
        open(joinpath(path, "model.safetensors"), "w") do io
            write(io, htol(UInt64(ncodeunits(json))), json, vec(weights), vec(scale))
        end
        reader = open_safetensors_reader(path)
        expert = LifeAI._inkling2_load_experts(reader, "expert", 2, 64, 2, identity)
        dense = LifeAI._inkling2_dequantize(expert, 2, nothing)
        @test size(dense) == (2,64)
        @test all(==(1f0), dense[1,:])
        @test all(==(0.5f0), dense[2,1:32])
        @test all(==(-8f0), dense[2,33:64])
    end
end

if get(ENV, "LIFEAI_TEST_CUDA", "false") == "true"
    using CUDA
    using BFloat16s: BFloat16

    function inkling2_test_prepare_mix_cuda()
        @testset "Dense CUDA residual preparation" begin
            rng = Xoshiro(2304)
            bits(x) = reinterpret(UInt32, Array(x))
            cases = ((1024, 1, 2), (2048, 9, 1), (2304, 1, 0),
                (2304, 1, 4), (2304, 17, 0), (2304, 17, 4))
            for (hidden, tokens, history) in cases
                host_partial = randn(rng, Float32, hidden, tokens)
                host_partial[1:2, 1] = Float32[0, -0.0]
                tokens > 1 && fill!(view(host_partial, :, tokens), 0f0)
                partial = CUDA.cu(host_partial)
                blocks = typeof(partial)[CUDA.cu(randn(rng, Float32, hidden, tokens)) for _ in 1:history]
                count = history + 1
                source = reshape(hcat(blocks..., partial), hidden, tokens, count)
                reference = permutedims(LifeAI._inkling2_rms(source, 1f-6), (1, 3, 2))

                prepared = LifeAI._inkling2_prepare_mix(blocks, partial)
                @test prepared isa CUDA.CuArray{Float32,3}
                @test size(prepared) == (hidden, count, tokens)
                @test strides(prepared) == (1, hidden, hidden * count)
                @test bits(prepared) == bits(reference)

                if (hidden, tokens, history) == (2304, 17, 4)
                    fallback = LifeAI._inkling2_prepare_mix(Tuple(blocks), partial)
                    @test bits(fallback) == bits(reference)
                    queries = CUDA.cu(randn(rng, Float32, hidden, 3))
                    @test map(bits, LifeAI._inkling2_mix_prepared(prepared, queries)) ==
                        map(bits, LifeAI._inkling2_mix_prepared(reference, queries))
                end
            end
        end
    end

    function inkling2_test_mix_workspace(extension)
        @testset "CUDA residual mix workspace" begin
            rng = Xoshiro(812)
            rows, tokens = 2304, 7
            matrix(cols) = CUDA.cu(randn(rng, Float32, rows, cols))
            bits(x) = reinterpret(UInt32, Array(x))
            partial1, partial2 = matrix(tokens), matrix(tokens)
            blocks = [matrix(tokens), matrix(tokens)]
            other_blocks = [matrix(tokens), matrix(tokens)]
            single, multiple = matrix(1), matrix(3)
            cases = ((blocks, partial1, single), (blocks, partial2, single),
                (other_blocks, partial2, single), (blocks, partial2, single),
                (blocks, partial1, multiple))

            @test LifeAI._inkling2_mix_workspace(single) === nothing
            workspace = LifeAI._inkling2_mix_workspace(partial1)
            @test workspace isa extension._Inkling2MixWorkspace
            actual = try
                first = LifeAI._inkling2_mix(cases[1]..., workspace)
                stack, flat = workspace.stack, workspace.flat
                @test workspace.blocks === blocks
                @test UInt(pointer(stack)) == UInt(pointer(flat))

                second = LifeAI._inkling2_mix(cases[2]..., workspace)
                @test workspace.stack === stack && workspace.flat === flat

                third = LifeAI._inkling2_mix(cases[3]..., workspace)
                @test workspace.blocks === other_blocks && workspace.stack !== stack

                fourth = LifeAI._inkling2_mix(cases[4]..., workspace)
                @test workspace.blocks === blocks
                fifth = LifeAI._inkling2_mix(cases[5]..., workspace)
                selected = LifeAI._inkling2_mix(cases[5]..., workspace;
                    select_member=LifeAI._inkling2_layer_mix_member)
                (first, second, third, fourth, fifth, selected)
            finally
                LifeAI._inkling2_release_mix_workspace!(workspace)
            end
            @test all(isnothing, (workspace.blocks, workspace.stack, workspace.flat))

            # Do not synchronize or read the queued mixes until all scratch
            # overwrites and the workspace release have been submitted.
            reference = map(case -> map(bits, LifeAI._inkling2_mix(case...)), cases)
            @test reference[1] != reference[2]
            @test reference[2] != reference[3]
            @test reference[2] == reference[4]
            @test all(x -> x isa SubArray && size(x) == (rows, tokens), last(actual))
            @test map(bits, last(actual)) == last(reference)
            for (outputs, expected) in zip(actual[1:5], reference)
                @test all(x -> x isa CUDA.CuArray{Float32,2} && size(x) == (rows, tokens), outputs)
                @test map(bits, outputs) == expected
            end
        end
    end

    function inkling2_test_strided_prefill_consumers()
        @testset "CUDA strided loop messages and K/V projections" begin
            rng = Xoshiro(801)
            bits(x) = reinterpret(UInt32, vec(Array(x)))
            for (rows, tokens) in ((17, 1), (31, 2), (2304, 17))
                members = 4
                result = randn(rng, Float32, rows, members, tokens)
                result[1, 3, 1] = -0f0
                source = CUDA.cu(result)
                hidden = CUDA.cu(randn(rng, Float32, rows, tokens))
                matrix(m, n) = CUDA.cu(randn(rng, Float32, m, n) ./ sqrt(Float32(n)))
                controller = (; down=matrix(8, 2rows), forget=matrix(rows, 8), gain=matrix(rows, 8))
                for index in (1, 3, members)
                    actual = LifeAI._inkling2_loop_message_member(source, index)
                    baseline = LifeAI._inkling2_mix_member(source, index)
                    @test size(actual) == (rows, tokens)
                    @test bits(actual) == bits(baseline)
                    if tokens > 1
                        @test actual isa SubArray && parent(actual) === source
                    else
                        @test actual isa CUDA.CuMatrix{Float32}
                    end
                    for normalized in (nothing, LifeAI._inkling2_rms(hidden, 1f-5))
                        actual_input = LifeAI._inkling2_gate_input(hidden, actual, 1f-5, normalized)
                        baseline_input = LifeAI._inkling2_gate_input(hidden, baseline, 1f-5, normalized)
                        @test bits(actual_input) == bits(baseline_input)
                        @test bits(LifeAI._inkling2_gate(controller, hidden, actual, 1f-5, normalized)) ==
                            bits(LifeAI._inkling2_gate(controller, hidden, baseline, 1f-5, normalized))
                    end
                end
            end

            for (width, tokens) in ((17, 1), (17, 2), (1024, 37))
                rows = 7:6+width
                source = CUDA.cu(randn(rng, Float32, width+13, tokens))
                weights = CUDA.cu(randn(rng, Float32, width, 4))
                actual = LifeAI._inkling2_kv_projection_rows(source, rows, weights)
                baseline = LifeAI._inkling2_projection_rows(source, rows)
                @test bits(actual) == bits(baseline)
                if tokens > 1
                    @test actual isa SubArray && parent(actual) === source
                else
                    @test actual isa CUDA.CuMatrix{Float32}
                end
                for history in (nothing, CUDA.cu(randn(rng, Float32, width, 3)))
                    output, tail = LifeAI._inkling2_convolve(actual, history, weights)
                    expected, expected_tail = LifeAI._inkling2_convolve(baseline, history, weights)
                    @test output isa CUDA.CuMatrix{Float32}
                    @test tail isa CUDA.CuMatrix{Float32}
                    @test bits(output) == bits(expected)
                    @test bits(tail) == bits(expected_tail)
                end
            end
        end
    end

    function inkling2_test_strided_attention_mixer()
        @testset "CUDA strided attention mixer consumers" begin
            rng = Xoshiro(920)
            bits(x) = reinterpret(UInt32, vec(Array(x)))
            for (rows, tokens) in ((17, 1), (31, 2), (2304, 17))
                hidden_values = randn(rng, Float32, rows, 3, tokens)
                hidden_values[1, 2, 1] = -0f0
                hidden_source = CUDA.cu(hidden_values)
                message_source = CUDA.cu(randn(rng, Float32, rows, 4, tokens))
                hidden = LifeAI._inkling2_layer_mix_member(hidden_source, 2)
                message = LifeAI._inkling2_loop_message_member(message_source, 3)
                dense_hidden = LifeAI._inkling2_mix_member(hidden_source, 2)
                dense_message = LifeAI._inkling2_mix_member(message_source, 3)
                @test size(hidden) == (rows, tokens)
                @test bits(hidden) == bits(dense_hidden)
                if tokens > 1
                    @test hidden isa SubArray && parent(hidden) === hidden_source
                else
                    @test hidden isa CUDA.CuMatrix{Float32}
                end
                weights = (1f0, -0.25f0, CUDA.cu(randn(rng, Float32, rows)),
                    CUDA.cu(randn(rng, Float32, rows, tokens)))
                for weight in weights
                    actual = LifeAI._inkling2_rms(hidden, 1f-5, weight)
                    expected = LifeAI._inkling2_rms(dense_hidden, 1f-5, weight)
                    @test actual isa CUDA.CuMatrix{Float32}
                    @test bits(actual) == bits(expected)
                end
                weight64 = CUDA.CuArray(randn(rng, Float64, rows, tokens))
                wrapped = CUDA.cu(randn(rng, Float32, rows+4, tokens))
                for weight in (-0.125, weight64, view(wrapped, 3:rows+2, :))
                    @test isequal(Array(LifeAI._inkling2_rms(hidden, 1f-5, weight)),
                        Array(LifeAI._inkling2_rms(dense_hidden, 1f-5, weight)))
                end
                matrix(m, n) = CUDA.cu(randn(rng, Float32, m, n) ./ sqrt(Float32(n)))
                controller = (; down=matrix(8, 2rows), forget=matrix(rows, 8), gain=matrix(rows, 8))
                for normalized in (nothing, LifeAI._inkling2_rms(dense_hidden, 1f-5))
                    expected_input = LifeAI._inkling2_gate_input(dense_hidden, dense_message, 1f-5, normalized)
                    expected_gate = LifeAI._inkling2_gate(controller, dense_hidden, dense_message, 1f-5, normalized)
                    for input_message in (message, dense_message)
                        @test bits(LifeAI._inkling2_gate_input(hidden, input_message, 1f-5, normalized)) ==
                            bits(expected_input)
                        @test bits(LifeAI._inkling2_gate(controller, hidden, input_message, 1f-5, normalized)) ==
                            bits(expected_gate)
                    end
                end
            end
        end
    end

    function inkling2_test_attention_workspace(extension)
        @testset "CUDA attention workspace" begin
            rng = Xoshiro(144)
            d, heads, kv_heads, relative_dim, extent = 32, 6, 2, 5, 9
            group = heads ÷ kv_heads
            device_array(dims...) = CUDA.cu(randn(rng, Float32, dims...))
            cases = ((5, 3, 0, false), (49, 9, 6, true), (11, 3, 0, true), (11, 3, 6, false))
            rel_proj = device_array(extent, relative_dim)
            partial = device_array(d, 9)
            @test LifeAI._inkling2_attention_workspace(device_array(d, 1)) === nothing
            @test LifeAI._inkling2_attention_workspace(zeros(Float32, d, 9)) === nothing

            fixtures = map(cases) do case
                keys, tokens, window, strided = case
                kv() = strided ? view(device_array(d, keys + 7, kv_heads), :, 3:(keys + 2), :) :
                    device_array(d, keys, kv_heads)
                k, v = kv(), kv()
                if strided
                    @test first(parentindices(k)[2]) == 3
                    @test stride(k, 3) == stride(v, 3) == d * (keys + 7)
                end
                return (k, v, device_array(d, tokens * group, kv_heads), rel_proj,
                    device_array(relative_dim, tokens * heads), device_array(1, tokens, heads),
                    tokens, heads, window, CUDA.cu, inv(sqrt(Float32(d))))
            end
            arguments = (fixtures..., last(fixtures))
            workspace = LifeAI._inkling2_attention_workspace(partial)
            @test workspace isa extension._Inkling2AttentionWorkspace
            owners = arrays = (nothing, nothing)
            outputs = try
                map(eachindex(arguments)) do i
                    args = arguments[i]
                    output = LifeAI._inkling2_attention_context(args..., workspace)
                    keys, tokens = size(args[1], 2), args[7]
                    scores, bias = workspace.scores, workspace.bias
                    @test size(scores.array) == (keys, tokens * group, kv_heads)
                    @test size(bias.array) == (extent, tokens * heads)
                    @test strides(scores.array) == (1, keys, keys * tokens * group)
                    @test strides(bias.array) == (1, extent)
                    @test all(buffer -> UInt(pointer(buffer.array)) == UInt(pointer(buffer.owner)), (scores, bias))
                    current_owners = (scores.owner, bias.owner)
                    current_arrays = (scores.array, bias.array)
                    if i == 2
                        @test all(new !== old for (new, old) in zip(current_owners, owners))
                    elseif i >= 3
                        @test all(new === old for (new, old) in zip(current_owners, owners))
                    end
                    if i == 3
                        @test all(length(buffer.owner) > length(buffer.array) for buffer in (scores, bias))
                    elseif i >= 4
                        @test all(new === old for (new, old) in zip(current_arrays, arrays))
                    end
                    owners, arrays = current_owners, current_arrays
                    @test size(output) == (d, tokens * group, kv_heads)
                    return output
                end
            finally
                LifeAI._inkling2_release_attention_workspace!(workspace)
            end
            @test all(buffer -> buffer.owner === nothing && buffer.array === nothing,
                (workspace.scores, workspace.bias))

            # Read the output only after later attention calls have reused the
            # buffers and the workspace has been released.
            bits(x) = reinterpret(UInt32, Array(x))
            expected = map(args -> bits(LifeAI._inkling2_attention_context(args..., nothing)), arguments)
            @test expected[3] != expected[4]
            @test expected[4] == expected[5]
            for (output, reference) in zip(outputs, expected)
                @test bits(output) == reference
            end
        end
    end

    function inkling2_test_gate_input_cuda()
        @testset "Dense CUDA controller input" begin
            rng = Xoshiro(95)
            eps = 1f-6
            bits(x) = reinterpret(UInt32, Array(x))
            for rows in (16, 257, 2304), tokens in (1, 7)
                hidden_host = randn(rng, Float32, rows, tokens)
                message_host = randn(rng, Float32, rows, tokens)
                hidden_host[1:2, 1] = Float32[0, -0.0]
                message_host[1:2, 1] = Float32[-0.0, 0]
                hidden, message = CUDA.cu(hidden_host), CUDA.cu(message_host)
                normalized = LifeAI._inkling2_rms(hidden, eps)
                snapshot = copy(bits(normalized))
                for prior in (nothing, normalized)
                    expected = invoke(LifeAI._inkling2_gate_input, Tuple{Any,Any,Any,Any},
                        hidden, message, eps, prior)
                    joined = LifeAI._inkling2_gate_input(hidden, message, eps, prior)
                    @test joined isa CUDA.CuArray{Float32,2}
                    @test size(joined) == (2rows, tokens)
                    @test bits(joined) == bits(expected)
                end
                @test bits(normalized) == snapshot
            end

            hidden = CUDA.cu(randn(rng, Float32, 257, 3))
            message = CUDA.cu(randn(rng, Float32, 129, 3))
            expected = invoke(LifeAI._inkling2_gate_input, Tuple{Any,Any,Any,Any},
                hidden, message, eps, nothing)
            @test bits(LifeAI._inkling2_gate_input(hidden, message, eps, nothing)) == bits(expected)
        end
    end

    function inkling2_test_stage_active(extension)
        width, rows, count = 96, 9, 5
        active = (5, 2, 4)
        workspace = CUDA.zeros(Float32, width, 2)
        rng = Xoshiro(149)
        e4m3_magnitude(code) = let exponent = Int(code >> 3), mantissa = Int(code & 0x07)
            exponent == 0 ? ldexp(Float32(mantissa), -9) :
                ldexp(Float32(8 + mantissa), exponent - 10)
        end
        function check_staged(experts, expected)
            staged = extension._inkling2_stage_active(experts, workspace, active)
            @test eltype(staged) === BFloat16
            @test size(staged) == (width, rows, length(active))
            # Round on the device. Some CPUs flush Float32 subnormals during
            # native BF16 conversion even though they are representable in BF16.
            reference = Array(BFloat16.(CUDA.cu(expected)))
            @test reinterpret(UInt16, Array(staged)) == reinterpret(UInt16, reference)
        end

        @testset "NVFP4 active expert staging" begin
            packed = rand(rng, UInt8, width ÷ 2, rows, count)
            scales = rand(rng, UInt8[0x01, 0x04, 0x08, 0x31, 0x38, 0x53, 0x7e],
                width ÷ 16, rows, count)
            factors = Float32[0.125, 0.225, 0.5, 1.3125, 0.33333334]
            packed[1, 1, first(active)] = 0x80
            levels = Float32[0, 0.5, 1, 1.5, 2, 3, 4, 6]
            expected = Array{Float32}(undef, width, rows, length(active))
            for (slot, expert) in pairs(active), row in 1:rows, input in 1:width
                byte = packed[cld(input, 2), row, expert]
                nibble = isodd(input) ? byte & 0x0f : byte >> 4
                magnitude = levels[Int(nibble & 0x07) + 1]
                value = iszero(nibble & 0x08) ? magnitude : -magnitude
                scale = e4m3_magnitude(scales[cld(input, 16), row, expert])
                expected[input, row, slot] = (value * scale) * factors[expert]
            end
            @test reinterpret(UInt32, expected[1:2, 1, 1]) == UInt32[0x00000000, 0x80000000]
            experts = LifeAI._Inkling2NVFP4Experts(CUDA.cu(packed), CUDA.cu(scales),
                factors, CUDA.cu(factors))
            check_staged(experts, expected)

            # Preserve the same payload at an address unsuitable for UInt64
            # loads so the scalar kernel must produce the same BF16 bits.
            storage = CUDA.cu(vcat(UInt8[0], vec(packed)))
            offset_packed = reshape(view(storage, 2:(length(packed) + 1)), size(packed))
            @test offset_packed isa CUDA.CuArray{UInt8,3}
            @test UInt(pointer(experts.packed)) % 8 == 0
            @test UInt(pointer(offset_packed)) % 8 != 0
            unaligned = LifeAI._Inkling2NVFP4Experts(offset_packed, experts.scales,
                factors, experts.device_factors)
            check_staged(unaligned, expected)
        end

        @testset "MXFP8 active expert staging" begin
            packed = rand(rng, UInt8[0x00, 0x80, 0x01, 0x81, 0x08, 0x88, 0x2e, 0x38,
                0xb8, 0x55, 0xd5, 0x7e, 0xfe], width, rows, count)
            scales = rand(rng, UInt8[0x00, 0x01, 0x7c, 0x7f, 0x82, 0xfe],
                width ÷ 32, rows, count)
            expert = first(active)
            scales[1:2, 1, expert] = UInt8[0x00, 0xfe]
            packed[1:5, 1, expert] = UInt8[0x38, 0xb8, 0x00, 0x80, 0x48]
            packed[33:34, 1, expert] = UInt8[0x38, 0xb8]
            expected = Array{Float32}(undef, width, rows, length(active))
            for (slot, expert) in pairs(active), row in 1:rows, input in 1:width
                code = packed[input, row, expert]
                scale = Int(scales[cld(input, 32), row, expert]) - 127
                magnitude = ldexp(e4m3_magnitude(code & 0x7f), scale)
                expected[input, row, slot] = iszero(code & 0x80) ? magnitude : -magnitude
            end
            @test reinterpret(UInt32, expected[1:5, 1, 1]) ==
                UInt32[0x00400000, 0x80400000, 0x00000000, 0x80000000, 0x01000000]
            @test reinterpret(UInt32, expected[33:34, 1, 1]) == UInt32[0x7f000000, 0xff000000]
            check_staged(LifeAI._Inkling2MXFP8Experts(CUDA.cu(packed), CUDA.cu(scales)), expected)
        end
    end

    function inkling2_test_staging_workspace(extension)
        @testset "Forward-local BF16 staging buffer" begin
            hidden, intermediate, count = 64, 96, 5
            rng = Xoshiro(317)
            gate_input = CUDA.zeros(Float32, hidden, 2)
            down_input = CUDA.zeros(Float32, intermediate, 2)
            factors = Float32[0.125, 0.225, 0.5, 1.3125, 0.33333334]
            gate = LifeAI._Inkling2NVFP4Experts(
                CUDA.cu(rand(rng, UInt8, hidden ÷ 2, 2intermediate, count)),
                CUDA.cu(rand(rng, 0x21:0x40, hidden ÷ 16, 2intermediate, count)),
                factors, CUDA.cu(factors),
            )
            down = LifeAI._Inkling2MXFP8Experts(
                CUDA.cu(rand(rng, UInt8[0x01, 0x48, 0xb8, 0x80, 0x37, 0xfe], intermediate, hidden, count)),
                CUDA.cu(rand(rng, 0x7a:0x81, intermediate ÷ 32, hidden, count)),
            )

            function check_buffered(experts, x, active, workspace)
                staged = extension._inkling2_stage_active(experts, x, active, workspace)
                reference = nothing
                try
                    reference = extension._inkling2_stage_active(experts, x, active)
                    input, output = size(x, 1), size(experts.packed, 2)
                    address = UInt(pointer(staged))
                    @test eltype(staged) === BFloat16
                    @test size(staged) == (input, output, length(active))
                    @test strides(staged) == (1, input, input * output)
                    @test iszero(address % sizeof(UInt32))
                    @test address == UInt(pointer(workspace.buffer))
                    @test address != UInt(pointer(reference))
                    @test reinterpret(UInt16, Array(staged)) == reinterpret(UInt16, Array(reference))
                    return address
                finally
                    CUDA.unsafe_free!(staged)
                    reference === nothing || CUDA.unsafe_free!(reference)
                end
            end

            workspace = extension._Inkling2PrefillWorkspace(similar(gate_input, BFloat16, 0))
            independent = extension._Inkling2PrefillWorkspace(similar(gate_input, BFloat16, 0))
            try
                check_buffered(down, down_input, (5,), workspace)
                @test length(workspace.buffer) == intermediate * hidden

                grown = check_buffered(gate, gate_input, (2, 5, 4), workspace)
                capacity = length(workspace.buffer)
                @test capacity == hidden * (2intermediate) * 3

                @test check_buffered(down, down_input, (3, 1, 5), workspace) == grown
                @test check_buffered(gate, gate_input, (4, 2), workspace) == grown
                @test length(workspace.buffer) == capacity

                # Grow from three to four active groups. The geometric reserve
                # adds half a group, but the returned alias still has four.
                group_elements = hidden * (2intermediate)
                grown = check_buffered(gate, gate_input, (1, 5, 2, 4), workspace)
                reserve = 9group_elements ÷ 2
                @test length(workspace.buffer) == reserve
                @test check_buffered(gate, gate_input, (4, 2, 5), workspace) == grown
                @test length(workspace.buffer) == reserve

                full = check_buffered(gate, gate_input, (5, 3, 4, 1, 2), workspace)
                @test length(workspace.buffer) == count * group_elements
                @test check_buffered(down, down_input, (3, 4), workspace) == full
                @test length(workspace.buffer) == count * group_elements

                @test check_buffered(down, down_input, (5,), independent) != full
                @test UInt(pointer(workspace.buffer)) == full
            finally
                LifeAI._inkling2_release_prefill_workspace!(independent)
                LifeAI._inkling2_release_prefill_workspace!(workspace)
            end

            @testset "Pair-aligned reserve after repeated growth" begin
                x = CUDA.zeros(Float32, 16, 1)
                packed = CUDA.cu(reshape(UInt8.(0:127), 8, 1, 16))
                scales = CUDA.cu(fill(UInt8(0x38), 1, 1, 16))
                factors = ones(Float32, 16)
                experts = LifeAI._Inkling2NVFP4Experts(packed, scales, factors, CUDA.cu(factors))
                workspace = extension._Inkling2PrefillWorkspace(similar(x, BFloat16, 0))
                try
                    for (groups, capacity) in ((1, 16), (2, 32), (3, 48), (4, 72),
                            (5, 108), (7, 162), (11, 244))
                        check_buffered(experts, x, 1:groups, workspace)
                        @test length(workspace.buffer) == capacity
                    end
                finally
                    LifeAI._inkling2_release_prefill_workspace!(workspace)
                end
            end
            inkling2_test_retained_staging(extension, gate, down, gate_input, down_input)
        end
    end

    function inkling2_test_retained_staging(extension, gate, down, gate_input, down_input)
        @testset "Retained prefill expert staging" begin
            bits(x) = reinterpret(UInt16, Array(x))
            shape(experts, x) = (size(x, 1), size(experts.packed, 2), size(experts.packed, 3))
            bytes(experts, x) = sizeof(BFloat16) * prod(shape(experts, x))
            gate_bytes, down_bytes = bytes(gate, gate_input), bytes(down, down_input)
            workspace = extension._Inkling2PrefillWorkspace(similar(gate_input, BFloat16, 0),
                gate_bytes + down_bytes)
            independent = extension._Inkling2PrefillWorkspace(similar(gate_input, BFloat16, 0), gate_bytes)
            limited = extension._Inkling2PrefillWorkspace(similar(gate_input, BFloat16, 0), gate_bytes - 1)

            function check_slots(owner, experts, x, active)
                compact = extension._inkling2_stage_active(experts, x, active)
                try
                    for (slot, expert) in pairs(active)
                        @test bits(selectdim(owner, 3, expert)) == bits(selectdim(compact, 3, slot))
                    end
                finally
                    CUDA.unsafe_free!(compact)
                end
            end

            try
                @test extension._inkling2_retained_stage!(workspace, gate, gate_input, (5, 2)) === nothing
                limited.retained[gate] = extension._Inkling2RetainedEntry(0, nothing)
                @test extension._inkling2_retained_stage!(limited, gate, gate_input, (5, 2)) === nothing
                @test limited.retained_bytes == 0

                allocated = 0
                for (experts, x) in ((gate, gate_input), (down, down_input))
                    workspace.retained[experts] = extension._Inkling2RetainedEntry(0, nothing)
                    owner = extension._inkling2_retained_stage!(workspace, experts, x, (5, 2))
                    @test size(owner) == shape(experts, x)
                    @test eltype(owner) === BFloat16
                    allocated += bytes(experts, x)
                    @test workspace.retained_bytes == allocated
                    @test findall(workspace.retained[experts].projection.populated) == [2, 5]
                    check_slots(owner, experts, x, (5, 2))

                    inactive = selectdim(owner, 3, 1)
                    fill!(inactive, BFloat16(-11))
                    @test extension._inkling2_retained_stage!(workspace, experts, x, (2, 4)) === owner
                    @test workspace.retained_bytes == allocated
                    @test findall(workspace.retained[experts].projection.populated) == [2, 4, 5]
                    @test all(==(BFloat16(-11)), Array(inactive))
                    check_slots(owner, experts, x, (4, 2, 5))

                    if extension._inkling2_grouped_supported()
                        input = CUDA.cu(BFloat16.(reshape(sin.(Float32.(1:(3size(x, 1)))),
                            size(x, 1), 3)))
                        active, counts = (4, 2), [1, 2]
                        eager = extension._inkling2_grouped_projection(experts, input, active, counts)
                        retained = extension._inkling2_grouped_projection(experts, input, active, counts, workspace)
                        @test bits(retained) == bits(eager)
                    end
                end

                independent.retained[gate] = extension._Inkling2RetainedEntry(0, nothing)
                other = extension._inkling2_retained_stage!(independent, gate, gate_input, (1, 3))
                original = extension._inkling2_retained_stage!(workspace, gate, gate_input, (5, 2))
                @test UInt(pointer(other)) != UInt(pointer(original))
                independent.retained[down] = extension._Inkling2RetainedEntry(0, nothing)
                @test extension._inkling2_retained_stage!(independent, down, down_input, (2,)) === nothing
                @test independent.retained_bytes == gate_bytes
                @test all(==(BFloat16(-11)), Array(selectdim(original, 3, 1)))
                check_slots(other, gate, gate_input, (1, 3))
            finally
                for owner in (workspace, independent, limited)
                    LifeAI._inkling2_release_prefill_workspace!(owner)
                    @test isempty(owner.retained)
                    @test owner.retained_bytes == 0
                end
            end
            inkling2_test_retention_lifetime(extension, gate, down, gate_input, down_input, gate_bytes, down_bytes)
        end
    end

    function inkling2_test_retention_lifetime(extension, gate, down, gate_input, down_input, gate_bytes, down_bytes)
        @testset "Scheduled expert retention lifetime" begin
            entry = extension._Inkling2RetainedEntry
            scheduled = extension._Inkling2PrefillWorkspace(similar(gate_input, BFloat16, 0), gate_bytes)
            single = LifeAI._Inkling2NVFP4Experts(gate.packed, gate.scales, copy(gate.factors), gate.device_factors)
            router_bias = vec(gate_input)
            layers = (
                (; gate_up=gate, down=single, router_bias),
                (; gate_up=gate, down=gate, router_bias),
                (; gate_up=down, down=gate, router_bias),
                (gate_up=gate, down=single, router_bias=Float32[0]),
                (; gate_up=down, down=single, router_bias),
            )
            model = (; config=(; text=(; core_start=1, core_end=4, passes=3)), text=(; layers))
            try
                extension._inkling2_plan_retained_uses!(scheduled, model)
                ordered = CUDA.CUDACore.stream_ordered(CUDA.device())
                @test length(scheduled.retained) == 2
                @test !haskey(scheduled.retained, single)
                @test scheduled.retained[gate].remaining == (ordered ? 10 : 0)
                @test scheduled.retained[down].remaining == (ordered ? 4 : 0)
                @test all(item -> item.projection === nothing, values(scheduled.retained))
                @test scheduled.retained_bytes == 0

                if ordered && extension._inkling2_grouped_supported()
                    scheduled.retained[gate] = entry(2, nothing)
                    scheduled.retained[down] = entry(3, nothing)
                    input(x) = CUDA.cu(BFloat16.(reshape(sin.(Float32.(1:(3size(x, 1)))), size(x, 1), 3)))
                    a, b = input(gate_input), input(down_input)
                    cases = ((gate, a, (5, 2), [1, 2]), (down, b, (4, 1), [2, 1]),
                        (gate, a, (2, 3), [2, 1]), (down, b, (1, 5), [1, 2]),
                        (down, b, (2, 5), [2, 1]))
                    bytes = (gate_bytes, gate_bytes, 0, down_bytes, 0)
                    remaining = ((1, 3), (1, 2), (0, 2), (0, 1), (0, 0))
                    left(experts) = haskey(scheduled.retained, experts) ? scheduled.retained[experts].remaining : 0
                    bitpattern(x) = reinterpret(UInt16, Array(x))
                    results = map(eachindex(cases)) do i
                        result = extension._inkling2_grouped_projection(cases[i]..., scheduled)
                        @test scheduled.retained_bytes == bytes[i]
                        @test (left(gate), left(down)) == remaining[i]
                        if i == 2
                            @test scheduled.retained[down].projection === nothing
                        elseif i == 3
                            @test !haskey(scheduled.retained, gate)
                        elseif i == 4
                            @test scheduled.retained[down].projection !== nothing
                        end
                        return result
                    end
                    @test isempty(scheduled.retained)
                    scheduled.retained[single] = entry(1, nothing)
                    @test extension._inkling2_retained_stage!(scheduled, single, a, (2,)) === nothing
                    @test scheduled.retained[single].projection === nothing
                    @test scheduled.retained_bytes == 0
                    last = extension._inkling2_grouped_projection(single, a, (2,), [3], scheduled)
                    @test isempty(scheduled.retained)
                    @test scheduled.retained_bytes == 0
                    @test bitpattern(last) == bitpattern(extension._inkling2_grouped_projection(single, a, (2,), [3]))
                    for (result, args) in zip(results, cases)
                        @test bitpattern(result) == bitpattern(extension._inkling2_grouped_projection(args...))
                    end
                end
            finally
                LifeAI._inkling2_release_prefill_workspace!(scheduled)
            end
        end
    end

    struct Inkling2RetryProbe{C,T}
        config::C
        text::T
        device::typeof(identity)
        calls::Vector{Tuple{Int,Int}}
    end

    function LifeAI._inkling2_layer(model::Inkling2RetryProbe, layer, x, blocks, messages,
            visit, past, limit, shifts, workspace, scratch=nothing)
        push!(model.calls, (layer, workspace.retention_budget))
        layer == 1 && workspace.retention_budget > 0 && throw(CUDA.OutOfGPUMemoryError(1))
        return x .+ Float32(layer + 1), blocks, (layer, visit)
    end

    function inkling2_test_retained_oom_retry(extension)
        @testset "Retained prefill retries after allocation failure" begin
            config = (; text=(; core_start=1, core_end=2, layers=3, passes=1, eps=1f-6))
            text = (; output_query=ones(Float32, 2, 1), norm=ones(Float32, 2))
            model = Inkling2RetryProbe(config, text, identity, Tuple{Int,Int}[])
            input = reshape(Float32[1, -2, 3, -4], 2, 2)
            visits = Any[:first, :core, :last]
            weights = CUDA.zeros(BFloat16, 2, 1, 1)
            budget = sizeof(BFloat16) * length(weights)
            workspace = extension._Inkling2PrefillWorkspace(similar(weights, BFloat16, 0), budget)
            projection = extension._Inkling2RetainedProjection(weights, trues(1))
            workspace.retained[:projection] = extension._Inkling2RetainedEntry(0, projection)
            workspace.retained_bytes = budget
            try
                hidden, recent = LifeAI._inkling2_decoder(model, visits, 3, 5, input, workspace)
                @test model.calls == [(0, budget), (1, budget), (0, 0), (1, 0), (2, 0)]
                expected = LifeAI._inkling2_rms(
                    LifeAI._inkling2_rms(input .+ 6f0, config.text.eps), config.text.eps, text.norm)
                @test hidden == expected
                @test visits == [:first, :core, :last]
                @test recent == [(0, :first), (1, :core), (2, :last)]
                @test workspace.retention_budget == workspace.retained_bytes == 0
                @test isempty(workspace.retained)
            finally
                LifeAI._inkling2_release_prefill_workspace!(workspace)
            end
        end
    end

    function inkling2_test_grouped_submission(extension, submission)
        @testset "Reusable grouped cuBLAS submission" begin
            rng = Xoshiro(836)
            device_bf16(dims...) = CUDA.cu(BFloat16.(randn(rng, Float32, dims...)))
            weight1, weight2 = device_bf16(16, 32, 5), device_bf16(32, 16, 5)
            cases = (
                (weight1, device_bf16(16, 6), (5, 2, 4), [1, 3, 2]),
                (weight2, device_bf16(32, 4), (2,), [4]),
                (weight1, device_bf16(16, 5), (4, 1), [2, 3]),
                (weight2, device_bf16(32, 6), (1, 5, 3), [2, 1, 3]),
            )
            addresses = submission.device_addresses
            arguments = submission.arguments
            blas = CUDA.CUBLAS
            handle = blas.handle()
            mode = Ref{blas.cublasPointerMode_t}()
            blas.cublasGetPointerMode_v2(handle, mode)
            initial_mode = mode[]
            outputs = try
                map(eachindex(cases)) do i
                    weight, input, experts, counts = cases[i]
                    requested_mode = isodd(i) ? blas.CUBLAS_POINTER_MODE_HOST : blas.CUBLAS_POINTER_MODE_DEVICE
                    blas.cublasSetPointerMode_v2(handle, requested_mode)
                    destination = isodd(i) ? similar(input, BFloat16, size(weight, 2), size(input, 2)) : nothing
                    output = extension._inkling2_grouped_bf16(weight, input, experts, counts;
                        destination, submission)
                    blas.cublasGetPointerMode_v2(handle, mode)
                    @test mode[] == requested_mode
                    @test submission.device_addresses === addresses
                    @test submission.arguments === arguments
                    @test destination === nothing || output === destination
                    @test size(output) == (size(weight, 2), size(input, 2))
                    groups = length(experts)
                    @test arguments.m[1:groups] == fill(Cint(size(weight, 2)), groups)
                    @test arguments.n[1:groups] == counts
                    @test arguments.k[1:groups] == fill(Cint(size(input, 1)), groups)

                    if i == lastindex(cases)
                        # The last successful submission populated valid device
                        # pointer lists. Invalidate only one host dimension.
                        count = arguments.n[1]
                        arguments.n[1] = -1
                        try
                            @test_throws blas.CUBLASError extension._inkling2_submit_grouped!(
                                weight, input, output, groups, arguments, addresses,
                                pointer(addresses), pointer(addresses, groups + 1),
                                pointer(addresses, 2groups + 1),
                            )
                        finally
                            arguments.n[1] = count
                        end
                        blas.cublasGetPointerMode_v2(handle, mode)
                        @test mode[] == requested_mode
                    end
                    return output
                end
            finally
                blas.cublasSetPointerMode_v2(handle, initial_mode)
            end

            bits(x) = reinterpret(UInt16, Array(x))
            for (output, case) in zip(outputs, cases)
                @test bits(output) == bits(extension._inkling2_grouped_bf16(case...))
            end
        end
    end

    function inkling2_test_routed_workspace(extension, model)
        @testset "Packed MoE forward scratch" begin
            c = model.config.text
            tokens = 16
            routes = tokens * c.top_k
            rng = Xoshiro(429)
            first_input = CUDA.cu(randn(rng, Float32, c.hidden, tokens))
            second_input = CUDA.cu(randn(rng, Float32, c.hidden, tokens))
            first_layer, second_layer = model.text.layers[1], model.text.layers[3]
            cases = ((first_layer, first_input), (first_layer, second_input),
                (second_layer, second_input), (first_layer, first_input))
            workspace = extension._Inkling2PrefillWorkspace(similar(first_input, BFloat16, 0), 0)
            @test workspace.routed === nothing

            address(x) = UInt(pointer(x))
            fields = (:input_buffer, :output_buffer, :packed, :activation, :hidden,
                :projected, :logits, :ids, :factors, :indices)
            addresses(scratch) = map(field -> address(getproperty(scratch, field)), fields)
            scratch_addresses = ()
            outputs = try
                first_output = LifeAI._inkling2_resident_moe(model, cases[1]..., workspace)
                scratch = workspace.routed
                scratch_addresses = addresses(scratch)
                submission = scratch.submission
                metadata_fields = (:device_addresses, :stage_ids, :host_ids, :active, :counts, :token_ids, :arguments)
                metadata = map(field -> getproperty(submission, field), metadata_fields)
                @test address(scratch.packed) == address(scratch.hidden) == address(scratch.input_buffer)
                @test address(scratch.activation) == address(scratch.projected) == address(scratch.output_buffer)
                @test size(scratch.packed) == size(scratch.projected) == (c.hidden, routes)
                @test size(scratch.activation) == (2c.intermediate, routes)
                @test size(scratch.hidden) == (c.intermediate, routes)
                @test size(scratch.logits) == (c.experts, tokens)
                @test size(scratch.ids) == size(scratch.factors) == (c.top_k, tokens)
                @test length(scratch.indices) == routes

                remaining = map(Base.tail(cases)) do case
                    output = LifeAI._inkling2_resident_moe(model, case..., workspace)
                    @test workspace.routed === scratch
                    @test addresses(scratch) == scratch_addresses
                    @test scratch.submission === submission
                    @test all(getproperty(submission, field) === value
                        for (field, value) in zip(metadata_fields, metadata))
                    return output
                end
                inkling2_test_grouped_submission(extension, submission)
                (first_output, remaining...)
            finally
                LifeAI._inkling2_release_prefill_workspace!(workspace)
            end
            @test workspace.routed === nothing
            @test allunique(map(address, outputs))
            @test all(output -> address(output) ∉ scratch_addresses, outputs)

            bits(x) = reinterpret(UInt32, Array(x))
            expected = map(case -> bits(LifeAI._inkling2_resident_moe(model, case..., nothing)), cases)
            @test expected[1] != expected[2]
            @test expected[2] != expected[3]
            @test expected[1] == expected[4]
            for (output, reference) in zip(outputs, expected)
                @test size(output) == (c.hidden, tokens)
                @test bits(output) == reference
            end
        end
    end

    # Independent dense oracle at the BF16 precision boundaries. Full-model
    # Float32 comparison can diverge when a BF16 change moves a top-k route.
    function inkling2_test_cuda_decode_values(extension)
        @testset "Packed decode values match the arithmetic reference" begin
            fp4_codes = reshape(CUDA.cu(collect(UInt8, 0:15)), :, 1)
            scale_codes = reshape(CUDA.cu(collect(UInt8, 0:255)), 1, :)
            fp4_reference = Array(LifeAI._nvfp4_decode_e2m1.(fp4_codes) .*
                LifeAI._nvfp4_decode_e4m3.(scale_codes))
            fp4_binary = Array(extension._inkling2_cuda_decode_e2m1.(fp4_codes) .*
                extension._inkling2_cuda_decode_e4m3.(scale_codes))
            @test reinterpret(UInt32, vec(fp4_binary)) == reinterpret(UInt32, vec(fp4_reference))

            fp8_codes = reshape(CUDA.cu(collect(UInt8, 0:255)), :, 1)
            fp8_reference = vec(Array(LifeAI._inkling2_mxfp8_value.(fp8_codes, scale_codes)))
            fp8_binary = vec(Array(extension._inkling2_cuda_decode_mxfp8.(fp8_codes, scale_codes)))
            nan_mask = isnan.(fp8_reference)
            @test isnan.(fp8_binary) == nan_mask
            @test reinterpret(UInt32, fp8_binary)[.!nan_mask] ==
                reinterpret(UInt32, fp8_reference)[.!nan_mask]
        end
    end

    function inkling2_test_projected_attention()
        @testset "Attention projection layout and epilogues" begin
            rng = Xoshiro(537)
            bits(x) = reinterpret(UInt32, vec(Array(x)))
            for (d, r, heads, kv_heads, tokens) in (
                    (4, 3, 3, 1, 1),
                    (4, 3, 3, 1, 2),
                    (17, 5, 4, 2, 37),
                    (128, 16, 24, 8, 128),
                    (128, 16, 24, 8, 512),
                )
                qrows = 1:d*heads
                relrows = d*heads .+ (1:r*heads)
                gate_rows = (last(relrows)+heads) .+ qrows
                projection = randn(rng, Float32, last(gate_rows)+2d*kv_heads, tokens)
                projection[1,1] = -0f0
                device_projection = CUDA.cu(projection)
                weights = (; l2q=randn(rng, Float32, d, heads), l2rel=randn(rng, Float32, r, heads))
                device_weights = (; l2q=CUDA.cu(weights.l2q), l2rel=CUDA.cu(weights.l2rel))
                c = (; relative_dim=r, qk_clip=0.75f0, relative_clip=1f4)
                for tau in (nothing, Float32[1f0 + 0.1f0 * log(max(1f0, p/8192f0))
                        for p in 8190:8189+tokens])
                    device_tau = tau === nothing ? nothing : CUDA.cu(tau)
                    projected = LifeAI._inkling2_projected_q_rel(device_projection, device_weights, c,
                        d, heads, device_tau)
                    legacy = invoke(LifeAI._inkling2_projected_q_rel, Tuple{Any,Any,Any,Any,Any,Any},
                        device_projection, device_weights, c, d, heads, device_tau)
                    @test bits(projected[1]) == bits(legacy[1])
                    @test bits(projected[2]) == bits(legacy[2])
                    @test size(projected[1]) == (d, tokens, heads)
                    @test size(projected[2]) == (r, tokens, heads)
                    for (part, width, rows, weight, threshold) in (
                            (projected[1], d, qrows, weights.l2q, c.qk_clip),
                            (projected[2], r, relrows, weights.l2rel, c.relative_clip),
                        )
                        expected = Array{Float32}(undef, width, tokens, heads)
                        for head in 1:heads, token in 1:tokens
                            offset = first(rows) + (head-1)*width - 1
                            values = projection[offset+1:offset+width, token] .* weight[:,head]
                            factor = min(1f0, threshold/(sqrt(sum(abs2, values))+1f-6))
                            expected[:,token,head] .= (values .* factor) .*
                                (tau === nothing ? 1f0 : tau[token])
                        end
                        @test Array(part) ≈ expected rtol=2f-6 atol=2f-7
                    end
                end
                context = randn(rng, Float32, d, tokens*(heads÷kv_heads), kv_heads)
                context[1] = -0f0
                gpu_context = CUDA.cu(context)
                output = LifeAI._inkling2_projected_attention_output(gpu_context, device_projection,
                    gate_rows, d, heads)
                legacy_out = invoke(LifeAI._inkling2_projected_attention_output, Tuple{Any,Any,Any,Any,Any},
                    gpu_context, device_projection, gate_rows, d, heads)
                @test bits(output) == bits(legacy_out)
                @test size(output) == (d*heads, tokens)
                @test bits(device_projection) == reinterpret(UInt32, vec(projection))
            end
        end
    end

    function inkling2_test_bf16_moe(model, layer, x)
        c = model.config.text
        shifts = reshape(UInt8[0, 4], 2, 1, 1, 1)
        rounded(x) = Float32.(BFloat16.(x))
        columns, weights = LifeAI._inkling2_routes(model, layer, x)
        y = zeros(Float32, size(x))
        for expert in eachindex(columns)
            tokens = columns[expert]
            isempty(tokens) && continue
            w13 = rounded(LifeAI._inkling2_dequantize(layer.gate_up, expert, shifts))
            w2 = rounded(LifeAI._inkling2_dequantize(layer.down, expert, shifts))
            activation = rounded(w13 * rounded(x[:,tokens]))
            gate, up = activation[1:2:end,:], activation[2:2:end,:]
            hidden = rounded(c.gate_cap .* tanh.(gate ./ c.gate_cap) ./
                (1f0 .+ exp.(-gate)) .* c.up_cap .* tanh.(up ./ c.up_cap))
            y[:,tokens] .+= rounded(w2 * hidden) .* reshape(weights[expert], 1, :)
        end
        return y
    end

    mutable struct Inkling2OutputOOMProbe{A}
        output::A
        fail_next::Bool
        calls::Int
    end

    function Base.:*(probe::Inkling2OutputOOMProbe, hidden)
        probe.calls += 1
        if probe.fail_next
            probe.fail_next = false
            throw(CUDA.OutOfGPUMemoryError(1))
        end
        return probe.output * hidden
    end

    function inkling2_test_request_retention_limit(extension)
        @testset "CUDA request expert budget" begin
            gib = 1 << 30
            limit = extension._inkling2_retention_limit
            @test limit(8gib, 0, 12gib) == 0
            @test limit(20gib, 0, 12gib) == 6gib
            # The four resident GiB already reduced available memory by four.
            @test limit(16gib, 4gib, 12gib) == 6gib
            @test limit(4gib, 4gib, 12gib) == 4gib
            @test limit(100gib, 4gib, 12gib) == 12gib
            @test limit(100gib, 4gib, 24gib) == 20gib
        end
    end

    function inkling2_test_cross_chunk_prefill_experts(model)
        @testset "Request-local CUDA prefill expert cache" begin
            ids = repeat([3, 9, 1, 7, 8, 3], 9)
            budget = 1 << 20
            baseline = Inkling2MiniCache(model; capacity=40)
            cached = Inkling2MiniCache(model; capacity=40, prefill_expert_cache_bytes=budget)
            bits(x) = reinterpret(UInt32, Array(x))
            @test cached.prefill_experts === nothing
            try
                expected = bits(inkling2_forward!(baseline, ids[1:16]))
                limited = Inkling2MiniCache(model; capacity=40, prefill_expert_cache_bytes=1)
                try
                    @test bits(inkling2_forward!(limited, ids[1:16])) == expected
                    @test limited.prefill_experts === nothing || limited.prefill_experts.retained_bytes == 0
                finally
                    LifeAI._inkling2_clear_prefill_experts!(limited)
                end
                @test bits(inkling2_forward!(cached, ids[1:16])) == expected
                owner = cached.prefill_experts
                @test owner !== nothing
                @test 0 < owner.retained_bytes <= owner.retention_budget <= budget
                weights = [(experts, entry.projection.weight) for (experts, entry) in owner.retained
                    if entry.projection !== nothing]
                @test !isempty(weights)
                @test baseline.prefill_experts === nothing

                @test bits(inkling2_forward!(cached, ids[17:33]; last_only=true)) ==
                    bits(inkling2_forward!(baseline, ids[17:33]; last_only=true))
                @test cached.prefill_experts === owner
                @test 0 < owner.retained_bytes <= owner.retention_budget <= budget
                @test all(owner.retained[experts].projection.weight === weight for (experts, weight) in weights)
                @test cached.position == 33
                @test bits(inkling2_forward!(cached, ids[34:34]; last_only=true)) ==
                    bits(inkling2_forward!(baseline, ids[34:34]; last_only=true))
                @test cached.position == 34
                @test cached.prefill_experts === nothing
                @test isempty(owner.retained) && owner.retained_bytes == 0

                @test reset_inkling2_cache!(cached) === cached
                inkling2_forward!(cached, ids[1:16])
                refreshed = cached.prefill_experts
                @test refreshed !== nothing && refreshed !== owner
                @test 0 < refreshed.retained_bytes <= refreshed.retention_budget <= budget
                @test reset_inkling2_cache!(cached) === cached
                @test cached.prefill_experts === nothing
                @test isempty(refreshed.retained) && refreshed.retained_bytes == 0
                @test cached.position == 0 && all(isnothing, cached.visits)
            finally
                LifeAI._inkling2_clear_prefill_experts!(cached)
            end

            probe = Inkling2OutputOOMProbe(model.text.output, false, 0)
            retry_model = LifeAI.Inkling2MiniModel(model.config, merge(model.text, (; output=probe)),
                model.vision, model.device)
            retry_cache = Inkling2MiniCache(retry_model; capacity=49, prefill_expert_cache_bytes=budget)
            control = Inkling2MiniCache(model; capacity=49)
            try
                @test bits(inkling2_forward!(retry_cache, ids[1:16])) ==
                    bits(inkling2_forward!(control, ids[1:16]))
                owner = retry_cache.prefill_experts
                @test owner !== nothing && owner.retained_bytes > 0
                probe.fail_next = true
                @test bits(inkling2_forward!(retry_cache, ids[17:33]; last_only=true)) ==
                    bits(inkling2_forward!(control, ids[17:33]; last_only=true))
                @test !probe.fail_next && probe.calls == 3
                @test retry_cache.position == 33
                @test owner.oom_disabled && owner.retention_budget == 0
                @test isempty(owner.retained) && owner.retained_bytes == 0

                @test bits(inkling2_forward!(retry_cache, ids[34:49]; last_only=true)) ==
                    bits(inkling2_forward!(control, ids[34:49]; last_only=true))
                @test probe.calls == 4 && retry_cache.position == 49
                @test retry_cache.prefill_experts === owner && owner.oom_disabled
                @test isempty(owner.retained) && owner.retained_bytes == owner.retention_budget == 0

                reset_inkling2_cache!(retry_cache)
                reset_inkling2_cache!(control)
                @test bits(inkling2_forward!(retry_cache, ids[1:16])) ==
                    bits(inkling2_forward!(control, ids[1:16]))
                fresh = retry_cache.prefill_experts
                @test fresh !== nothing && fresh !== owner && !fresh.oom_disabled
                @test 0 < fresh.retained_bytes <= fresh.retention_budget <= budget
            finally
                LifeAI._inkling2_clear_prefill_experts!(retry_cache)
            end
        end
    end

    @testset "Inkling 2 Mini CUDA expert backends" begin
        CUDA.functional() || error("LIFEAI_TEST_CUDA requires a functional CUDA device")
        CUDA.allowscalar(false)
        inkling2_test_residual_mix(CUDA.cu)
        inkling2_test_prepare_mix_cuda()
        inkling2_test_gate_input_cuda()
        extension = Base.get_extension(LifeAI, :LifeAICUDAExt)
        @testset "Native expert IDs preserve route ordering" begin
            host_logits = zeros(Float32, 128, 2)
            host_logits[125:128, 2] .= 1f0
            logits = CUDA.cu(host_logits)
            bias = CUDA.zeros(Float32, 128)
            ids = CUDA.zeros(Int32, 8, 2)
            weights = CUDA.zeros(Float32, 8, 2)
            native_ids = similar(ids)
            native_weights = similar(weights)
            CUDA.@cuda threads=32 blocks=2 extension._inkling2_topk_kernel!(
                ids, weights, logits, bias, 3f0)
            CUDA.@cuda threads=32 blocks=2 extension._inkling2_topk_kernel!(
                native_ids, native_weights, logits, bias, 3f0, Val(0))
            expected_ids = hcat(Int32.(1:8), Int32[1, 2, 3, 4, 125, 126, 127, 128])
            @test Array(ids) == expected_ids
            @test Array(native_ids) == expected_ids .- Int32(1)
            @test reinterpret(UInt32, Array(native_weights)) == reinterpret(UInt32, Array(weights))
        end
        mktempdir() do empty_bundle
            @test_throws ArgumentError extension._inkling2_native_libraries(empty_bundle)
        end
        bridge = extension.InklingNativeFP4
        owner = CUDA.zeros(Float32, 2, 3)
        native_tensor = bridge.NativeTensor(owner, bridge.DLF32)
        @test native_tensor.owner === owner
        @test native_tensor.shape == [3, 2] && native_tensor.strides == [2, 1]
        inkling2_test_mix_workspace(extension)
        inkling2_test_strided_prefill_consumers()
        inkling2_test_strided_attention_mixer()
        inkling2_test_attention_workspace(extension)
        inkling2_test_projected_attention()
        inkling2_test_stage_active(extension)
        inkling2_test_cuda_decode_values(extension)
        inkling2_test_staging_workspace(extension)
        inkling2_test_retained_oom_retry(extension)
        inkling2_test_request_retention_limit(extension)
        mktempdir() do path
            inkling2_test_weights(path; max_context=49)
            ids = [3, 9, 1, 7, 8, 3]
            reference = load_hf_inkling2_mini(path; device=CUDA.cu, expert_backend=:reference)
            packed = load_hf_inkling2_mini(path; device=CUDA.cu)
            ref_cache = Inkling2MiniCache(reference; capacity=length(ids))
            cache = Inkling2MiniCache(packed; capacity=length(ids))
            @test Array(inkling2_forward!(cache, ids[1:5])) ≈
                Array(inkling2_forward!(ref_cache, ids[1:5])) atol=5f-5 rtol=5f-5
            @test Array(inkling2_forward!(cache, ids[6:6])) ≈
                Array(inkling2_forward!(ref_cache, ids[6:6])) atol=5f-5 rtol=5f-5
            @test cache.position == length(ids)
            inkling2_test_global_kv(reference)

            if extension._inkling2_grouped_supported()
                inkling2_test_cross_chunk_prefill_experts(packed)
                inkling2_test_routed_workspace(extension, packed)
                cpu = load_hf_inkling2_mini(path)
                bf16 = load_hf_inkling2_mini(path; device=CUDA.cu, expert_backend=:bf16)
                x = reshape(sin.(Float32.(1:16*16)), 16, 16)
                oracle = inkling2_test_bf16_moe(cpu, cpu.text.layers[1], x)
                gpu = CUDA.cu(x)
                @test LifeAI._inkling2_prefill_workspace(packed, gpu[:, 1:1]) === nothing
                @test LifeAI._inkling2_prefill_workspace(packed, gpu[:, 1:15]) === nothing
                @test LifeAI._inkling2_prefill_workspace(reference, gpu) === nothing
                @test LifeAI._inkling2_prefill_workspace(bf16, gpu) === nothing
                @test LifeAI._inkling2_prefill_workspace(cpu, x) === nothing
                workspace = LifeAI._inkling2_prefill_workspace(packed, gpu)
                try
                    @test workspace isa extension._Inkling2PrefillWorkspace
                    @test isempty(workspace.buffer)
                finally
                    LifeAI._inkling2_release_prefill_workspace!(workspace)
                end
                for model in (packed, bf16)
                    got = LifeAI._inkling2_resident_moe(model, model.text.layers[1], gpu)
                    @test Array(got) ≈ oracle atol=2f-4 rtol=3f-3
                end
                long_ids = repeat(ids, 3)[1:16]
                packed_logits = inkling2_forward!(Inkling2MiniCache(packed; capacity=16), long_ids)
                bf16_logits = inkling2_forward!(Inkling2MiniCache(bf16; capacity=16), long_ids)
                @test Array(packed_logits) ≈ Array(bf16_logits) atol=5f-5 rtol=5f-5
            end
        end
    end

    mktempdir() do path
        inkling2_test_weights(path; window=4, local_heads=4, local_kv_heads=2, max_context=20)
        inkling2_test_sliding_kv(load_hf_inkling2_mini(path; device=CUDA.cu, expert_backend=:reference))
    end
end
