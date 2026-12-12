#!/usr/bin/env julia
# Compare single-token expert projections on a single resident SM120 model.
include("benchmark_flint_1_1.jl")
include("profile_flint_decode.jl")

# Only this dedicated benchmark toggles the prepared weights in place. Keep
# the full model resident and change mode outside the timed region.
function select_grouped_decode!(bundle, enabled)
    CUDA.synchronize()
    for w in values(bundle.parameters)
        w isa AbstractNativeNVFP4Weight || continue
        w.grouped_decode = enabled
    end
end

# In profile-only mode, verify the saved reports before sending anything
# through the GPU. Recompute the full first-case logits in both modes too.
function saved_flint_pair(root, fixture, fingerprint, revision, feature)
    reports = Dict{String,Any}()
    for mode in ("before","after")
        folder = joinpath(root,mode)
        report = JSON3.read(read(joinpath(folder,"lifeai-w4a4.json")))
        report.complete && report.fixture_sha256 == fingerprint &&
            report.nvfp4_revision == revision && report.device == CUDA.name(CUDA.device()) &&
            report.julia == string(VERSION) && report.cuda_jl == string(pkgversion(CUDA)) &&
            get(report,Symbol(feature),nothing) === (mode=="after") ||
            error("Existing $mode report is incompatible with this profiling run")
        length(report.cases) == length(fixture.cases) &&
            length(report.quality) == length(fixture.quality_cases) ||
            error("Incomplete $mode benchmark")
        for (item,record) in zip(fixture.cases,report.cases)
            name = String(item.name)
            basename(name) == name && name == record.name &&
                record.logits_file == "w4a4-$(name)-logits.f32" &&
                length(record.trials) == fixture.repeats &&
                record.prompt_tokens == length(item.prompt_ids) &&
                record.decode_steps == length(item.continuation_ids) == fixture.decode_steps ||
                error("Incomplete $mode trials")
        end
        reports[mode] = report
    end
    reports["before"].quality == reports["after"].quality || error("Saved greedy outputs differ")
    return reports
end

function benchmark_grouped_decode(model_dir, fixture_file, root, variant="grouped", phase="all")
    phase in ("all","measure","profile") || error("Expected all, measure or profile")
    variant in ("grouped","routing","graph","attention") ||
        error("Expected grouped, routing, graph or attention")
    attention = variant == "attention"
    function with_mode(f,mode)
        # Only the attention experiment switches kernel implementations.
        # The scope restores itself on errors and is isolated across tasks.
        attention || return f()
        ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
        return Base.ScopedValues.with(f,ext._FLINT_PARALLEL_ATTENTION => (mode=="after"))
    end
    graph = variant == "graph"
    routing = variant == "routing"
    BLAS.set_num_threads(2)
    CUDA.functional() && CUDA.capability(CUDA.device()) == v"12.0" &&
        native_nvfp4_supported() && CUDA.compiler_version() >= v"12.8" ||
        error("Grouped Flint decode requires SM120 with the native NVFP4 toolchain")
    CUDA.allowscalar(false)
    fixture_bytes = read(fixture_file)
    fixture = JSON3.read(fixture_bytes)
    bytes2hex(open(sha256, joinpath(model_dir, "tokenizer.json"))) == fixture.tokenizer_sha256 ||
        error("The fixture and checkpoint use different tokenizers")
    revision = String(JSON3.read(read(joinpath(model_dir, ".verified-download.json"))).revision)
    modes = ("before", "after")
    feature = attention ? "parallel_attention" : graph ? "cuda_graph" :
        routing ? "device_routing" : "grouped_decode"
    fingerprint = bytes2hex(sha256(fixture_bytes))
    saved = if phase == "profile"
        for mode in modes, suffix in ("",".cpu.txt")
            path = joinpath(root,mode,"decode.trace.json"*suffix)
            !ispath(path) || error("Refusing to replace $path. Archive previous traces first.")
        end
        saved_flint_pair(root,fixture,fingerprint,revision,feature)
    else
        mkpath(root)
        for mode in modes
            mkdir(joinpath(root,mode))
        end
        nothing
    end
    on_progress = (name,index,total) -> if index % 8192 == 0 || index == total
        println("Flint tensors ",index,"/",total); flush(stdout)
    end
    native = if graph || attention
        load_hf_flint_native_nvfp4(model_dir; dtype=BFloat16, activation_scaling=:token,
            device_routing=true, on_progress)
    else
        raw = load_hf_flint_nvfp4(model_dir; dtype=BFloat16, device=CUDA.cu, on_progress)
        prepare_flint_nvfp4(raw; activation_scaling=:token, portable_device=:cuda, on_progress)
    end
    m = native.model
    (m.hidden_size, m.moe_intermediate_size, m.shared_expert_intermediate_size, m.num_experts_per_tok) ==
        (2048,512,1024,6) || error("Expected Flint 1.1 expert geometry")
    tokenizer = load_hf_flint_tokenizer(model_dir)
    # The routing comparison keeps both sides grouped. A second map shares
    # every model weight and adds only the device address table.
    routed = routing ? prepare_flint_device_routing(native) : nothing
    use_graph(mode) = graph && mode == "after"
    function select_mode(mode)
        (graph || attention) && return native
        enabled = mode == "after"
        if routing
            CUDA.synchronize()
            return enabled ? routed : native
        end
        select_grouped_decode!(native, enabled)
        return native
    end
    GC.gc(true)
    CUDA.reclaim()
    chunk = Int(fixture.chunk_size)
    sparse = count(i -> LifeAI.flint_is_sparse(m, i), 1:m.num_hidden_layers)
    if phase != "profile"
        reports = Dict(mode => Dict{String,Any}(
            "schema_version"=>1, "backend"=>"LifeAI w4a4", "device"=>CUDA.name(CUDA.device()),
            "julia"=>string(VERSION), "cuda_jl"=>string(pkgversion(CUDA)), "nvfp4_revision"=>revision,
            "weight_dtype"=>"NVFP4", "activation_dtype"=>"FP4", "kv_dtype"=>"Float32",
            "fixture_sha256"=>fingerprint, "vocab_size"=>m.vocab_size,
            "prompt_chunk_size"=>chunk, "cases"=>Any[], "quality"=>Any[], "complete"=>false,
            feature=>mode == "after", "resident_vram_mib"=>process_vram_mib(),
            "timing"=>"One resident model. One warmup per mode and shape. Fresh cache, alternating first mode, full GC before each request. Synchronized phases."
        ) for mode in modes)
        persist(mode) = save_report(joinpath(root, mode, "lifeai-w4a4.json"), reports[mode])
        for (index, item) in enumerate(fixture.cases)
            name = String(item.name)
            basename(name) == name || error("invalid fixture case name")
            prompt = Int.(item.prompt_ids) .+ 1
            forced = Int.(item.continuation_ids) .+ 1
            length(forced) == fixture.decode_steps || error("Unexpected continuation for $name")
            trials = Dict(mode => NamedTuple[] for mode in modes)
            single_steps = length(forced) + Int(mod(length(prompt),chunk) == 1)
            for repeat in 0:fixture.repeats
                order = iseven(index + repeat) ? modes : reverse(modes)
                for (position, mode) in enumerate(order)
                    enabled = mode == "after"
                    chosen = select_mode(mode)
                    prior = flint_native_fp4_stats(native)
                    GC.gc(true)
                    trial = with_mode(mode) do
                        timed_request(chosen, prompt, forced, chunk; cuda_graph=use_graph(mode))
                    end
                    stats = flint_native_fp4_stats(native)
                    grouped = stats.grouped_calls - prior.grouped_calls
                    logical = stats.native_calls - prior.native_calls
                    grouped == (routing || graph || attention || enabled ? 21*sparse*single_steps : 0) || error("Grouped path coverage mismatch")
                    println(name, " ", repeat, " ", mode, " ", JSON3.write(trial)); flush(stdout)
                    repeat == 0 && continue
                    push!(trials[mode], merge(trial, (; position, grouped, logical, process_vram_mib=process_vram_mib())))
                end
            end
            hashes = String[]
            for mode in modes
                chosen = select_mode(mode)
                GC.gc(true)
                logits_file = "w4a4-$(name)-logits.f32"
                path = joinpath(root, mode, logits_file)
                top1_ids = with_mode(mode) do
                    logits_request(chosen, prompt, forced, chunk, path; cuda_graph=use_graph(mode))
                end
                push!(hashes, bytes2hex(open(sha256, path)))
                push!(reports[mode]["cases"], (; name, prompt_tokens=length(prompt),
                    decode_steps=length(forced), trials=trials[mode], top1_ids, logits_file,
                    logits_steps=collect(0:length(forced))))
                persist(mode)
            end
            hashes[1] == hashes[2] || error("Logits differ at $name")
            println(name, " bitwise identical ", first(hashes)); flush(stdout)
        end
        for mode in modes
            chosen = select_mode(mode)
            for item in fixture.quality_cases
                prompt = Int.(item.prompt_ids) .+ 1
                ids = with_mode(mode) do
                    generate_flint_tokens(chosen, prompt; max_new_tokens=Int(fixture.quality_tokens), temperature=0f0, cuda_graph=use_graph(mode))
                end
                text = decode(tokenizer, ids; skip_special_tokens=true, errors=:replace)
                push!(reports[mode]["quality"], (; name=String(item.name), token_ids=ids .- 1, text))
            end
            reports[mode]["complete"] = true
            persist(mode)
        end
        reports["before"]["quality"] == reports["after"]["quality"] || error("Greedy outputs differ")
    end
    phase == "measure" && return
    # Keep both traces private until both profiles have succeeded. A kill
    # while profiling leaves the complete timing and quality files intact.
    mktempdir(root;prefix=".trace-stage-") do staging
        item = first(fixture.cases)
        sources = Dict{String,String}()
        for mode in modes
            chosen = select_mode(mode)
            if saved !== nothing
                original = first(saved[mode].cases)
                expected_path = joinpath(root,mode,original.logits_file)
                check_file = joinpath(staging,mode*".f32")
                ids = with_mode(mode) do
                    logits_request(chosen,Int.(item.prompt_ids) .+ 1,Int.(item.continuation_ids) .+ 1,
                        chunk,check_file;cuda_graph=use_graph(mode))
                end
                ids == original.top1_ids && open(sha256,check_file) == open(sha256,expected_path) ||
                    error("Replayed $mode logits differ from the timed run")
            end
            sources[mode] = bytes2hex(open(sha256,joinpath(root,mode,"lifeai-w4a4.json")))
            GC.gc(true)
            CUDA.reclaim()
            with_mode(mode) do
                profile_flint_decode(chosen,item,chunk,joinpath(staging,mode*".json");cuda_graph=use_graph(mode))
            end
            println("Profile complete ",mode); flush(stdout)
        end
        for mode in modes, suffix in ("",".cpu.txt")
            mv(joinpath(staging,mode*".json"*suffix),joinpath(root,mode,"decode.trace.json"*suffix))
        end
        save_report(joinpath(root,"trace-source.json"),(; phase,variant,report_sha256=sources,
            rechecked_vectors_per_mode=saved === nothing ? 0 : 1+Int(fixture.decode_steps)))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in 3:5 || error("Usage: benchmark_flint_grouped_decode.jl MODEL_DIR FIXTURE_JSON OUTPUT_DIR [grouped|routing|graph|attention] [all|measure|profile]")
    benchmark_grouped_decode(ARGS...)
end
