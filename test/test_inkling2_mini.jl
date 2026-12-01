using Test, Random, JSON3, LifeAI

function inkling2_test_weights(path)
    cfg = (
        model_type="inkling2_loop", eos_token_id=31, image_token_id=30,
        quantization_config=(quant_method="modelopt", quant_algo="NVFP4"),
        text_config=(
            hidden_size=16, num_hidden_layers=5, vocab_size=32, unpadded_vocab_size=32,
            model_max_length=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=4,
            local_layer_ids=[0,2,4], sliding_window_size=2, d_rel=3, rel_extent=3,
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
        heads, kv = local_layer ? (2,1) : (4,2)
        for (name, shape) in (
                ("wq_du.weight", (4heads,16)), ("wk_dv.weight", (4kv,16)), ("wv_dv.weight", (4kv,16)),
                ("wo_ud.weight", (16,4heads)), ("gate_attn.weight", (4heads,16)),
                ("attn_sink_proj.weight", (heads,16)), ("q_l2_clip.scale", (heads,4)),
                ("wr_du.weight", (3heads,16)), ("rel_l2_clip.scale", (heads,3)),
                ("rel_logits_proj.proj", (3,local_layer ? 2 : 3)))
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
                @test size(visit.kv_storage.keys, 2) ==
                    size(visit.kv_storage.values, 2) == backing_capacity
            end
            for slot in sliding_slots
                visit = cache.visits[slot]
                @test visit.kv_storage === nothing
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
        previous_visits = cache.visits
        saved = [(Array(cache.visits[slot].keys), Array(cache.visits[slot].values))
            for slot in global_slots]
        bad_output = similar(model.text.output, size(model.text.output, 1), size(model.text.output, 2) + 1)
        cache.model = LifeAI.Inkling2MiniModel(model.config, merge(model.text, (; output=bad_output)),
            model.vision, model.device)
        try
            @test_throws DimensionMismatch inkling2_forward!(cache, ids[7:7])
        finally
            cache.model = model
        end
        @test cache.position == 5
        @test cache.visits === previous_visits
        for (slot, (keys, values)) in zip(global_slots, saved)
            @test Array(cache.visits[slot].keys) == keys
            @test Array(cache.visits[slot].values) == values
        end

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

            extension = Base.get_extension(LifeAI, :LifeAICUDAExt)
            if extension._inkling2_grouped_supported()
                cpu = load_hf_inkling2_mini(path)
                bf16 = load_hf_inkling2_mini(path; device=CUDA.cu, expert_backend=:bf16)
                x = reshape(sin.(Float32.(1:16*16)), 16, 16)
                oracle = inkling2_test_bf16_moe(cpu, cpu.text.layers[1], x)
                gpu = CUDA.cu(x)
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
end
