module Qwen3XLAClientLimitsRegression
using Test
include(joinpath(@__DIR__, "..", "scripts", "qwen3_xla_client.jl"))

@testset "Qwen3 CLIs collect literal stop strings" begin
    args = ["model", "--prompt", "hi", "--stop", "你好", "--stop", "\n\n"]
    _, options = parse_args(args)
    options[:context] = 4096
    @test generation_options(options).stop == ["你好", "\n\n"]
    @test_throws ErrorException parse_args(args[1:end-1])
    @test_throws ErrorException parse_args(vcat(args, "--stop", ""))
    for script in ("run_qwen3_cuda_chat.jl", "run_qwen3_xla_chat.jl")
        # Parse arguments without starting CUDA or loading a checkpoint.
        path = joinpath(@__DIR__, "..", "scripts", script)
        source = read(path, String)
        start = first(findfirst("const DEFAULT_PROFILE =", source))
        finish = first(findnext("\nend\n", source, first(findfirst("function parse_args", source)))) + 3
        cli = Module(gensym(:Qwen3ChatCLI))
        include_string(cli, source[start:finish], path)
        parse_chat = argv -> Base.invokelatest(() -> cli.parse_args(argv))
        @test last(parse_chat(args))[:stop_strings] == ["你好", "\n\n"]
        @test isempty(last(parse_chat(args[1:3]))[:stop_strings])
        @test_throws ErrorException parse_chat(args[1:end-1])
        @test_throws ErrorException parse_chat(vcat(args, "--stop", ""))
        if script == "run_qwen3_cuda_chat.jl"
            defaults = last(parse_chat(args))
            @test defaults[:repetition_penalty] == 1 && defaults[:penalize_prompt]
            @test defaults[:repetition_window] === nothing
            configured = last(parse_chat(vcat(args, "--repetition-penalty", "1.2",
                "--repetition-window", "64", "--generated-only")))
            @test configured[:repetition_penalty] === 1.2f0
            @test configured[:repetition_window] == 64
            @test !configured[:penalize_prompt]
            @test_throws ErrorException parse_chat(vcat(args, "--repetition-penalty", "NaN"))
            @test_throws ErrorException parse_chat(vcat(args, "--repetition-window", "0"))
        end
    end
end

@testset "CLI discovers compiled service limits" begin
    received = String[]
    health = function(url; kwargs...)
        push!(received, url)
        HTTP.Response(200, JSON3.write((;
            ready=true, model="Qwen/Qwen3-8B", context_tokens=40960,
            max_new_tokens=40896)))
    end
    _, options = parse_args(["/tmp/model", "--prompt", "hello", "--max-new-tokens", "1000",
        "--endpoint", "http://127.0.0.1:11435/api/generate?x=1"])
    resolve_server_limits!(options; get_health=health)
    @test options[:context] == 40960
    @test !hasproperty(generation_options(options), :stop)
    @test received == ["http://127.0.0.1:11435/healthz"]
    options[:max_new_tokens] = 40897
    @test_throws r"exceeds server maximum 40896" resolve_server_limits!(options; get_health=health)
    options[:max_new_tokens] = 1000
    options[:context] = 4096
    @test_throws r"does not match" resolve_server_limits!(options; get_health=health)
    bad_health(url; kwargs...) = HTTP.Response(200, "{\"ready\":true,\"model\":\"Qwen/Qwen3-8B\"}")
    @test_throws r"context_tokens" resolve_server_limits!(options; get_health=bad_health)
    small_health(url; kwargs...) = HTTP.Response(200, JSON3.write((;
        ready=true, model="Qwen/Qwen3-8B", context_tokens=1000, max_new_tokens=1000)))
    options[:context] = nothing
    @test_throws r"no room for prompt" resolve_server_limits!(options; get_health=small_health)
end

end # module
