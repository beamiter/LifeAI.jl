module Chapter188LoRA
using Test, JSON3, Zygote, FileIO, ImageIO
using ColorTypes: RGB
using LifeAI: LifeAI, load_sd15_lora, sd15_lora_projection, ImageCaptionDataset, image_caption_batch

const TEST_CUDA = lowercase(get(ENV, "LIFEAI_TEST_CUDA", "false")) in ("1", "true", "yes")
if TEST_CUDA
    import CUDA
end

function write_adapter(path, A, B)
    start = 0
    header = Dict{String,Any}()
    for (tag, layer) in zip(("down", "up"), (A, B))
        stop = start + sizeof(layer)
        header["unet.test.lora.$tag.weight"] =
            (; dtype="F32", shape=size(layer), data_offsets=(start, stop))
        start = stop
    end
    open(path, "w") do io
        json = JSON3.write(header)
        write(io, htol(UInt64(sizeof(json))), json)
        for layer in (A, B)
            write(io, htol.(reinterpret(UInt32, vec(permutedims(layer)))))
        end
    end
end

@testset "Native Diffusers attention factors" begin
    mktempdir() do dir
        path = joinpath(dir, "adapter.safetensors")
        A = Float32[1 0 2; 1 2 3]
        B = Float32[3 2; 4 1; 1 2; 0 3]
        W = Float16.(reshape(1:12, 4, 3))
        X = Float32.(reshape(1:6, 3, 2))
        write_adapter(path, A, B)
        adapter = load_sd15_lora(path, "test")
        @test adapter.down == A
        @test adapter.up == B
        for scale in (0, 0.5, 1, -1)
            @test sd15_lora_projection(W, X, adapter; scale) ≈
                  (Float32.(W) + Float32(scale) * B * A) * X
        end
        g = only(Zygote.gradient(a -> sum(sd15_lora_projection(W, X, a)), adapter))
        @test g.up ≈ ones(Float32, 4, 2) * (A * X)'
        @test g.down ≈ B' * ones(Float32, 4, 2) * X'
        @test_throws ArgumentError sd15_lora_projection(W, X, adapter; scale=Inf)
        @test_throws DimensionMismatch sd15_lora_projection(W, X, (; down=A, up=B[1:1,:]))
        @test_throws ArgumentError load_sd15_lora(path, "missing")
        write_adapter(path, A, B[:, 1:1])
        @test_throws DimensionMismatch load_sd15_lora(path, "test")
        write_adapter(path, fill(NaN32, 2, 3), B)
        @test_throws ArgumentError load_sd15_lora(path, "test")
        if TEST_CUDA
            gpu = CUDA.cu
            y = sd15_lora_projection(gpu(Float32.(W)), gpu(X), (; down=gpu(A), up=gpu(B)))
            @test Array(y) ≈ (Float32.(W) + B * A) * X
        end
    end
end

@testset "Keep outputs separate from the verified snapshot" begin
    mktempdir() do dir
        root = mkpath(joinpath(dir, "base"))
        file = joinpath(dir, "training", "photo.safetensors")
        @test LifeAI._sd15_artifact_path(root, file) == abspath(file)
        @test_throws ArgumentError LifeAI._sd15_artifact_path(root, joinpath(root, "out.png"))
        @test_throws ArgumentError LifeAI._sd15_artifact_path(root, joinpath(root, "run", "out.png"))
        if !Sys.iswindows()
            symlink(root, joinpath(dir, "alias"))
            @test_throws ArgumentError LifeAI._sd15_artifact_path(root, joinpath(dir, "alias", "out.png"))
        end
    end
end

@testset "Stage paired HWCB photos as row-major RGB" begin
    mktempdir() do dir
        manifest = joinpath(dir, "data.jsonl")
        open(manifest, "w") do io
            for i in 1:3
                file = "$i.png"
                rgb = [RGB{Float32}(i/4, h/8, w/16) for h in 1:8, w in 1:16]
                save(joinpath(dir, file), rgb)
                println(io, JSON3.write((; image=file, caption="caption $i")))
            end
        end
        data = ImageCaptionDataset(manifest; image_size=(8,16))
        path = joinpath(dir, "pixels.f32")
        LifeAI._sd15_stage_images(path, data, [3,1,2], 2)
        expected = image_caption_batch(data, [3,1,2]).images
        @test filesize(path) == sizeof(expected)
        values = reinterpret(Float32, ltoh.(reinterpret(UInt32, read(path))))
        @test values == vec(permutedims(expected, (3,2,1,4)))
    end
end
end
