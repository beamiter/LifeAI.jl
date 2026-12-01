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
        end
    end

    # Independent dense oracle at the BF16 precision boundaries. Full-model
    # Float32 comparison can diverge when a BF16 change moves a top-k route.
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

    @testset "Inkling 2 Mini CUDA expert backends" begin
        CUDA.functional() || error("LIFEAI_TEST_CUDA requires a functional CUDA device")
        CUDA.allowscalar(false)
        inkling2_test_residual_mix(CUDA.cu)
        extension = Base.get_extension(LifeAI, :LifeAICUDAExt)
        inkling2_test_stage_active(extension)
        inkling2_test_staging_workspace(extension)
        mktempdir() do path
            inkling2_test_weights(path)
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
