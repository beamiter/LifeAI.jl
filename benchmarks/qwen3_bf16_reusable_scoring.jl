#!/usr/bin/env julia
# Real Qwen3-0.6B CPU parity check with a local checkpoint.
# Reproduce on x86 with Julia 1.12.6 from the repository root:
# OPENBLAS_NUM_THREADS=1 julia --project=. --compiled-modules=existing -O0 -Cnative,-avx512bf16 benchmarks/qwen3_bf16_reusable_scoring.jl MODEL_DIR
using LifeAI
using LinearAlgebra: BLAS
using Test: @test, @testset

function verify_qwen3_bf16_reusable_scoring(directory)
    spec = qwen3_dense_spec(:qwen3_0_6b)
    println((; model=spec.variant, version=VERSION, blas=BLAS.get_num_threads(), cpu=Sys.CPU_NAME))
    flush(stdout)
    session = load_hf_qwen3_bf16_session(directory; variant=spec.variant,
        revision=spec.revision, context_tokens=64, prefill_chunk_tokens=32)
    # Compare even unused columns as raw bits, including any NaN payloads.
    function source_snapshot()
        layers = [(keys=copy(reinterpret(UInt16, layer.keys)),
                   values=copy(reinterpret(UInt16, layer.values))) for layer in session.caches]
        return (; position=session.position, layers)
    end
    tok = session.tokenizer
    prompt = apply_qwen3_chat_template(tok,
        [(role="user", content="法国的首都是北京、东京还是巴黎？只输出城市名。")];
        enable_thinking=false)
    labels = ["北京", "东京", "巴黎", "巴黎。", "巴黎！"]
    ids(s) = LifeAI.encode(tok, s; add_special_tokens=false)
    paths = ids.(labels)
    prompt_ids = ids(prompt)
    println((; prompt_length=length(prompt_ids), paths, labels))
    flush(stdout)
    @testset "Qwen3-0.6B real CPU reusable BF16" begin
        @test length.(paths) == [1, 1, 1, 2, 2]
        @test first(paths[4]) == first(paths[5]) == first(paths[3])
        # Overwrite the source's Paris slot with Tokyo. A scorer that borrows
        # this cache would overwrite Tokyo when scoring the longer labels.
        baseline = score_hf_qwen3_bf16!(session, prompt, labels)
        @test baseline.decode_steps == 1
        @test baseline.prompt_ids == prompt_ids
        decode_hf_qwen3_bf16!(session, only(paths[2]))
        saved = source_snapshot()
        @test saved.position == length(prompt_ids) + 1
        println((; stage=:baseline, source_position=saved.position))
        flush(stdout)

        prepared = prepare_hf_qwen3_bf16_scoring(session, prompt_ids;
            max_candidate_tokens=2, prefill_chunk_tokens=32)
        @test source_snapshot() == saved
        @test prepared.root == length(prompt_ids)
        @test prepared.max_candidate_tokens == 2
        single_a = score_hf_continuations(prepared, labels[1:3])
        single_b = score_hf_continuations(prepared, paths[[2, 3, 2, 1]]; ranking=:mean)
        longer = score_hf_continuations(prepared, labels[4:5])
        single_c = score_hf_continuations(prepared, labels[1:3])
        @test single_a.results == baseline.results[1:3]
        @test single_b.results == baseline.results[[2, 3, 2, 1]]
        @test longer.results == baseline.results[4:5]
        @test single_a == single_c
        @test single_b.ranking == :mean
        @test single_a.decode_steps == single_b.decode_steps == single_c.decode_steps == 0
        @test longer.decode_steps == 1
        batches = (single_a, single_b, longer, single_c)
        @test all(result.prompt_ids == prompt_ids for result in batches)
        all_source_kv_bits_preserved = source_snapshot() == saved
        @test all_source_kv_bits_preserved

        observed = [single_a.results; longer.results]
        max_error = maximum(maximum(abs.(a.token_logprobs .- b.token_logprobs))
                            for (a, b) in zip(observed, baseline.results))
        println((; max_error, single_best=labels[single_a.best_index],
            pair_best=labels[3 + longer.best_index], repeated_calls=length(batches),
            decode_steps=[result.decode_steps for result in batches],
            baseline_logprobs=[r.logprob for r in baseline.results],
            source_position=session.position, all_source_kv_bits_preserved))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error(
        "usage: julia --project=. benchmarks/qwen3_bf16_reusable_scoring.jl MODEL_DIR")
    verify_qwen3_bf16_reusable_scoring(only(ARGS))
end
