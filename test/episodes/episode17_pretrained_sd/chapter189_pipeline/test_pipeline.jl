module Chapter189Pipeline
using Test, FileIO, ImageIO, JSON3, Random
using LifeAI
include(joinpath(@__DIR__, "..", "..", "..", "..", "examples", "sd15.jl"))

@testset "CLI and output paths" begin
    for args in (String[], ["train", "base"], ["unknown", "base"],
                 ["generate", "base", "out.png"])
        @test_throws ArgumentError SD15Example.run_cli(args)
    end
    mktempdir() do dir
        path = joinpath(dir, "images.png")
        images = rand(Xoshiro(189), Float32, 8, 16, 3, 2)
        @test SD15Example.save_images(path, images) == path
        @test size(load(path)) == (8, 32)
        @test_throws ArgumentError SD15Example.save_images(path, images)
        @test_throws ArgumentError SD15Example.save_images(path * ".jpg", images)
    end
end

# Opt in to a local, verified 2.74 GB snapshot and the optional Python environment.
if get(ENV, "LIFEAI_SD15_TEST_BACKEND", "false") == "true"
    @testset "Resident SD 1.5 pipeline and independent adapter reload" begin
        root = ENV["LIFEAI_SD15_MODEL_DIR"]
        device = get(ENV, "LIFEAI_SD15_DEVICE", "auto")
        dtype = get(ENV, "LIFEAI_SD15_DTYPE", "auto")
        config = (; device, dtype, threads=4)
        opts = (; width=256, height=256, seed=189, steps=6)
        prompt = "a photograph of a red coffee cup on a table"
        mktempdir() do dir
            path = joinpath(dir, "adapter.safetensors")
            # Train on the documented SD 1.5 base image, independently of any
            # safety filtering or numerical variation in this test run.
            source = joinpath(@__DIR__, "..", "..", "..", "..", "notes", "episodes",
                              "episode17_pretrained_sd", "comparison.png")
            photo = load(source)[:, 1:512]
            @test size(photo) == (512, 512) && !all(==(first(photo)), photo)
            save(joinpath(dir, "coffee.png"), photo)
            manifest = joinpath(dir, "data.jsonl")
            write(manifest, JSON3.write((; image="coffee.png", caption=prompt)))
            data = ImageCaptionDataset(manifest; image_size=256)
            adapted = load_sd15(root; config...) do pipe
                base = sd15_generate(pipe, prompt; opts...)
                @test size(base.images) == (256,256,3,1)
                @test all(x -> 0 <= x <= 1, base.images)
                @test (base.peak_gpu_bytes > 0) == startswith(pipe.info.device, "cuda")
                @test_throws ArgumentError train_sd15_lora(pipe, data, path; rank=0)
                fit = train_sd15_lora(pipe, data, path; steps=1, seed=188, rank=4)
                @test fit.trainable_parameters == 797184
                @test isfinite(only(fit.losses))
                @test_throws ArgumentError train_sd15_lora(pipe, data, path; steps=1)
                name = "mid_block.attentions.0.transformer_blocks.0.attn2.to_k"
                W = load_sd15_tensor(root, :unet, name * ".weight"; verify=false)
                adapter = load_sd15_lora(path, name)
                x = randn(Xoshiro(189), Float32, 768, 4)
                @test size(adapter.down) == (4,768) && size(adapter.up) == (1280,4)
                y = sd15_lora_projection(W, x, adapter)
                @test y ≈ (Float32.(W) + adapter.up * adapter.down) * x
                @test y != Float32.(W) * x
                sample = sd15_generate(pipe, prompt; opts..., adapter=path)
                @test !only(base.nsfw) && !only(sample.nsfw)
                @test sample.images != base.images
                @test sd15_generate(pipe, prompt; opts...).images ≈ base.images atol=1/255
                sample.images
            end
            load_sd15(root; config...) do pipe
                @test sd15_generate(pipe, prompt; opts..., adapter=path).images ≈ adapted atol=1/255
            end
        end
    end
end
end
