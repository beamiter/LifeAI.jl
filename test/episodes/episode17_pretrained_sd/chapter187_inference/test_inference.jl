module Chapter187Inference
using Test
using LifeAI: LifeAI, SD15Pipeline, load_sd15, sd15_generate

@testset "Device and shape contracts before model loading" begin
    for kwargs in ((; device=:other), (; device="cuda:-1"), (; device="cuda:1\n"),
                   (; device=:cpu, dtype=:float16), (; dtype=:int8), (; threads=false),
                   (; threads=-2))
        @test_throws ArgumentError load_sd15("bad-dir"; kwargs...)
    end
    @test LifeAI._sd15_shape(256, 384, 1) == (256, 384)
    @test_throws ArgumentError LifeAI._sd15_shape(8, 0, 1)
    @test_throws ArgumentError LifeAI._sd15_shape(12, 16, 1)
    @test_throws ArgumentError LifeAI._sd15_shape(typemax(Int)-7, 8, 1)
    @test_throws ArgumentError LifeAI._sd15_seed(true)
    @test_throws ArgumentError LifeAI._sd15_seed(-1)
    @test LifeAI._sd15_seed(0) == 0
    mktemp() do path, io
        bytes = UInt8.(0:35)
        write(io, bytes)
        flush(io)
        pixels = LifeAI._sd15_read_rgb(path, 2, 3, 2)
        @test size(pixels) == (2, 3, 3, 2)
        @test pixels[1, 2, :, 1] == Float32[3, 4, 5] ./ 255
        @test pixels[2, 3, :, 2] == Float32[33, 34, 35] ./ 255
        @test_throws ErrorException LifeAI._sd15_read_rgb(path, 2, 3, 3)
    end
end

@testset "Input checks and worker lifetime" begin
    # A local echo subprocess keeps the transport test independent of Python and weights.
    script = "for s in eachline(); println(s); flush(stdout); end"
    worker = open(`$(Base.julia_cmd()) --startup-file=no -e $script`, "r+")
    pipe = SD15Pipeline(worker, (;), ReentrantLock())
    try
        @test isopen(pipe)
        for kwargs in ((; steps=0), (; steps=1001), (; seed=false), (; height=7),
                       (; negative_prompts="blue", guidance_scale=1), (; guidance_scale=-1),
                       (; adapter_scale=NaN), (; adapter="missing.bin"))
            @test_throws ArgumentError sd15_generate(pipe, "cat"; kwargs...)
        end
        @test_throws ArgumentError sd15_generate(pipe, String[])
        @test_throws DimensionMismatch sd15_generate(pipe, ["a", "b"]; negative_prompts=["c"])
        @test LifeAI._sd15_request(pipe, (; ok=true, text="\n灯塔")).text == "\n灯塔"
        @test_throws ErrorException LifeAI._sd15_request(pipe, (; ok=false, error="failure"))
        @test !isopen(pipe)
        @test_throws ArgumentError sd15_generate(pipe, "cat")
    finally
        close(pipe)
    end
    @test !process_running(worker)
end
end
