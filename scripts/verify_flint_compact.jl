#!/usr/bin/env julia
# Validate one resident ModelOpt import against both the on-disk tensors and
# an earlier, complete W4A4 benchmark. No second model is needed in memory.
using HTTP, Sockets
include("benchmark_flint_1_1.jl")
include("run_flint_server.jl")
include("verify_flint_streaming.jl")

function check_flint_compact_weights(bundle, model_dir)
    reader = open_safetensors_reader(model_dir)
    shapes = flint_expected_tensor_shapes(bundle.model)
    LifeAI._verify_flint_nvfp4_checkpoint(reader, shapes)
    keys(bundle.parameters) == keys(shapes) || error("Flint parameter set differs")
    names = sort!(collect(keys(shapes)); by=n -> (reader.locations[n].path, reader.locations[n].data_start))
    projections = floating = payload_bytes = 0
    for shard in unique(reader.locations[n].path for n in names)
        open(shard,"r") do io
            for name in names
                reader.locations[name].path == shard || continue
                w = bundle.parameters[name]
                shape = shapes[name]
                if LifeAI._flint_quantizable(name)
                    native_nvfp4_stats(w).portable_device == :reconstruct || error("retained payload for $name")
                    if sizeof(w.packed) > 8*1024^2 && shape[1] % 128 == shape[2] % 64 == 0
                        size(w) == shape || error("native shape mismatch at $name")
                        data, scales = flint_head_digests(w)
                        factor = bytes2hex(sha256(reinterpret(UInt8,[w.weight.global_scale])))
                        data == flint_shard_digest(reader.locations[name]) &&
                            scales == flint_shard_digest(reader.locations[name*"_scale"]) &&
                            factor == flint_shard_digest(reader.locations[name*"_scale_2"]) ||
                            error("large weight mismatch at $name")
                        payload_bytes += quantized_parameter_bytes(w)
                    else
                        original = LifeAI._read_flint_nvfp4_weight(io,shard,reader,name,shape[2],identity)
                        restored = nvfp4_weight(w)
                        size(restored) == shape && original.packed == restored.packed &&
                            original.block_scales == restored.block_scales &&
                            original.global_scale === restored.global_scale || error("weight mismatch at $name")
                        payload_bytes += quantized_parameter_bytes(original)
                    end
                    projections += 1
                else
                    dtype = endswith(name,".mlp.gate.weight") || endswith(name,".softmax_offset") ? Float32 : BFloat16
                    location = reader.locations[name]
                    if length(shape)==2 && dtype === BFloat16 && location.dtype == "BF16" && sizeof(w) > 8*1024^2
                        size(w) == shape && eltype(w) === dtype &&
                            flint_embedding_digest(w) == flint_shard_digest(location) ||
                            error("large floating tensor mismatch at $name")
                        payload_bytes += sizeof(w)
                    else
                        x = LifeAI._read_flint_nvfp4_tensor(io,shard,reader,name,dtype)
                        size(w) == shape && eltype(w) == dtype && reinterpret(UInt8,vec(x)) ==
                            reinterpret(UInt8,vec(Array(w))) || error("floating tensor mismatch at $name")
                        payload_bytes += sizeof(x)
                    end
                    floating += 1
                end
                if (projections+floating) % 8192 == 0
                    println("Verified ",projections+floating,"/",length(names)," tensors")
                    flush(stdout)
                end
            end
        end
    end
    payload_bytes == quantized_parameter_bytes(bundle.parameters) || error("logical byte count differs")
    return (; projections, floating, payload_bytes)
end

function check_flint_compact_http(worker)
    listener = listen(ip"127.0.0.1",0)
    port = getsockname(listener)[2]
    server = HTTP.listen!(s -> FlintHTTPWorker.handler(worker,s); server=listener,verbose=-1)
    base = "http://127.0.0.1:$port"
    try
        health = JSON3.read(HTTP.get(base*"/healthz").body)
        health.ready && health.cuda_graph == worker.cuda_graph && health.routing == "device" && health.portable_device == "reconstruct" ||
            error("incorrect worker status")
        messages = [(role="user",content="请用中文说明为什么四季会交替，并给出两个常见的误解。")]
        function request(stream)
            data = JSON3.write((; messages, stream, options=(num_predict=256,temperature=0)))
            reply = HTTP.post(base*"/api/chat",["Content-Type"=>"application/json"],data)
            rows = JSON3.read.(split(chomp(String(reply.body)),'\n'))
            result = last(rows)
            result.done && result.cuda_graph == worker.cuda_graph && result.routing == "device" && result.portable_device == "reconstruct" ||
                error("incorrect completion status")
            result.eval_count > 1 && result.grouped_fp4_calls_delta > 0 || error("no decode work")
            if stream
                any(x -> get(x,:phase,nothing) == "prefill",rows) || error("no prefill progress")
                count(x -> x.done,rows) == 1 || error("unexpected terminal events")
            end
            text = join(String(x.response) for x in rows)
            return (; stream, cuda_graph=result.cuda_graph, eval_count=result.eval_count, prompt_tokens=result.prompt_eval_count,
                done_reason=result.done_reason, text_sha256=bytes2hex(sha256(text)), utf8_bytes=sizeof(text),
                native_calls=result.native_fp4_calls_delta, grouped_calls=result.grouped_fp4_calls_delta,
                tokens_per_second=result.lifeai.decode_tokens_per_second, events=length(rows))
        end
        whole, streaming = request(false), request(true)
        for field in (:eval_count,:prompt_tokens,:done_reason,:text_sha256,:native_calls,:grouped_calls)
            getproperty(whole,field) == getproperty(streaming,field) || error("HTTP response mismatch for $field")
        end
        return [whole,streaming]
    finally
        close(server)
    end
end

function verify_flint_compact(model_dir,fixture_path,reference_dir,root)
    BLAS.set_num_threads(2)
    fixture = JSON3.read(read(fixture_path))
    reference_file = joinpath(reference_dir,"lifeai-w4a4.json")
    reference = JSON3.read(read(reference_file))
    revision = String(JSON3.read(read(joinpath(model_dir,".verified-download.json"))).revision)
    fixture_hash = bytes2hex(open(sha256,fixture_path))
    reference.complete && reference.device_routing && reference.fixture_sha256 == fixture_hash &&
        reference.nvfp4_revision == revision && reference.device == CUDA.name(CUDA.device()) &&
        reference.julia == string(VERSION) && reference.cuda_jl == string(pkgversion(CUDA)) &&
        reference.prompt_chunk_size == fixture.chunk_size || error("incompatible reference")
    length(reference.cases) == length(fixture.cases) > 0 || error("incomplete reference")
    length(reference.quality) == length(fixture.quality_cases) > 0 || error("incomplete quality set")
    bytes2hex(open(sha256,joinpath(model_dir,"tokenizer.json"))) == fixture.tokenizer_sha256 ||
        error("tokenizer mismatch")
    mkdir(root)
    worker = FlintHTTPWorker.Worker(; prefill_chunk_size=Int(fixture.chunk_size))
    FlintHTTPWorker.load_worker!(worker; model_dir, dtype=BFloat16, activation_scaling=:token,
        portable_device=:reconstruct, device_routing=true, warmup=false)
    worker.ready || error("direct import failed: $(worker.load_error)")
    bundle, tokenizer = worker.bundle, worker.tokenizer
    CUDA.synchronize()
    GC.gc(true)
    CUDA.reclaim()
    resident = process_vram_mib()
    memory = flint_native_fp4_stats(bundle)
    memory.prepared_weight_bytes == memory.gpu_weight_bytes && memory.host_portable_weight_bytes == 0 ||
        error("unexpected extra weight storage")
    report = Dict{String,Any}("schema"=>"flint-compact-verification-v1","complete"=>false,
        "reference_sha256"=>bytes2hex(open(sha256,reference_file)), "fixture_sha256"=>fixture_hash,
        "revision"=>revision,"device"=>CUDA.name(CUDA.device()),"julia"=>string(VERSION),
        "cuda_jl"=>string(pkgversion(CUDA)),"floating_dtype"=>"BFloat16","kv_dtype"=>"Float32",
        "activation_scaling"=>"token","routing"=>"device","storage"=>"reconstruct",
        "reference_resident_vram_mib"=>reference.resident_vram_mib,"resident_vram_mib"=>resident,
        "load_s"=>worker.load_ns / 1e9,"native"=>memory,"cases"=>Any[])
    save() = save_report(joinpath(root,"compact.json"),report)
    save()
    println("Resident MiB ",reference.resident_vram_mib," -> ",resident); flush(stdout)
    for (item,expected) in zip(fixture.cases,reference.cases)
        name = String(item.name)
        name == expected.name || error("case name mismatch")
        prompt = Int.(item.prompt_ids) .+ 1
        forced = Int.(item.continuation_ids) .+ 1
        length(prompt) == expected.prompt_tokens && length(forced) == expected.decode_steps == fixture.decode_steps ||
            error("fixture shape mismatch")
        file = "w4a4-$(name)-logits.f32"
        file == expected.logits_file && basename(file) == file || error("unexpected reference filename")
        out = joinpath(root,file)
        ids = logits_request(bundle,prompt,forced,Int(fixture.chunk_size),out)
        digest = bytes2hex(open(sha256,out))
        ids == expected.top1_ids && digest == bytes2hex(open(sha256,joinpath(reference_dir,file))) ||
            error("inference mismatch at $name")
        push!(report["cases"],(; name, prompt_tokens=length(prompt), vectors=length(ids), logits_sha256=digest))
        println("Matched ",name," ",digest); flush(stdout)
        save()
    end
    for (item,expected) in zip(fixture.quality_cases,reference.quality)
        ids = generate_flint_tokens(bundle,Int.(item.prompt_ids) .+ 1;
            max_new_tokens=Int(fixture.quality_tokens),temperature=0f0)
        text = decode(tokenizer,ids;skip_special_tokens=true,errors=:replace)
        item.name == expected.name && ids .- 1 == expected.token_ids && text == expected.text ||
            error("greedy generation differs for $(item.name)")
    end
    report["greedy_sequences"] = length(reference.quality)
    save()
    report["http"] = check_flint_compact_http(worker)
    save()
    println("Streaming and non-streaming responses agree"); flush(stdout)
    GC.gc(true)
    CUDA.reclaim()
    report["export"] = check_flint_compact_weights(bundle,model_dir)
    report["complete"] = true
    save()
    println("Verified ",report["export"]); flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("Usage: verify_flint_compact.jl MODEL_DIR FIXTURE_JSON REFERENCE_DIR OUTPUT_DIR")
    verify_flint_compact(ARGS...)
end
