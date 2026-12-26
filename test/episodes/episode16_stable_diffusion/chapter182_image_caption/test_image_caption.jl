module Chapter182ImageCaption

using Test, Random, JSON3
using FileIO, ImageIO
using ColorTypes: RGB, RGBA, Gray, GrayA
using LifeAI: ImageCaptionDataset, image_caption_batch, image_caption_indices

function write_rows(path, rows)
    open(path, "w") do io
        for row in rows
            println(io, " ", JSON3.write(row), "  ")
        end
    end
    return path
end

@testset "JSONL pairs, decode on demand, RGB and alpha" begin
    mktempdir() do dir
        root = mkdir(joinpath(dir, "图片"))
        save(joinpath(root, "red.png"), fill(RGB(1f0, 0f0, 0f0), 5, 8))
        save(joinpath(root, "trans.png"), fill(RGBA(0f0, 0f0, 1f0, 0.5f0), 4, 4))
        save(joinpath(root, "gray.png"), fill(Gray(0.4f0), 9, 7))
        save(joinpath(root, "zero.png"), fill(GrayA(0.5f0, 0f0), 1, 1))
        save(joinpath(root, "photo.jpg"), fill(RGB(0.2f0, 0.6f0, 0.9f0), 32, 40))
        manifest = write_rows(joinpath(dir, "pairs.jsonl"), [
            (; image="red.png", caption="红色的花", group=1),
            (; file_name="trans.png", text="半透明的蓝色"),
            (; image="gray.png", text=" gray "),
            (; image="zero.png", caption="透明"),
            (; image="photo.jpg", caption="JPEG"),
            (; image="red.png", caption="red flower"),
        ])
        data = ImageCaptionDataset(manifest; root, image_size=(3, 5))
        @test data.image_size == (3, 5)
        @test length(data) == 6
        @test data.captions == ["红色的花", "半透明的蓝色", " gray ", "透明", "JPEG", "red flower"]
        batch = image_caption_batch(data, [6, 2, 3, 4, 5, 1, 1])
        @test batch.indices == [6, 2, 3, 4, 5, 1, 1]
        @test batch.captions == data.captions[batch.indices]
        @test size(batch.images) == (3, 5, 3, 7)
        @test batch.images isa Array{Float32,4}
        @test all(v -> 0 <= v <= 1, batch.images)
        @test batch.images[:, :, :, 1] == batch.images[:, :, :, 6] == batch.images[:, :, :, 7]
        @test batch.images[1, 1, :, 1] == Float32[1, 0, 0]
        @test batch.images[2, 3, :, 2] ≈ Float32[0.5, 0.5, 1] atol=0.004
        @test batch.images[1, 2, :, 3] ≈ fill(0.4f0, 3) atol=0.004
        @test all(isone, batch.images[:, :, :, 4])
        @test batch.images[1, 1, :, 5] ≈ Float32[0.2, 0.6, 0.9] atol=0.02
        @test size(image_caption_batch(data, 2).images) == (3, 5, 3, 1)
        @test image_caption_batch(data).indices == 1:6
        # One unreadable row must not prevent access to an independent batch.
        rm(joinpath(root, "photo.jpg"))
        @test image_caption_batch(data, 1:2).captions == data.captions[1:2]
        @test_throws ArgumentError image_caption_batch(data, 5)
    end
end

@testset "Half-pixel centered cropping and bilinear interpolation" begin
    mktempdir() do dir
        image = Gray.(Float32[0 0 1 0; 1 1 0 1])
        save(joinpath(dir, "wide.png"), image)
        save(joinpath(dir, "tall.png"), permutedims(image))
        manifest = write_rows(joinpath(dir, "pairs.jsonl"), [
            (; image="wide.png", caption="wide"),
            (; image="tall.png", caption="tall"),
        ])
        square = ImageCaptionDataset(manifest; image_size=2)
        @test square.image_size == (2, 2)
        cropped = image_caption_batch(square).images
        @test cropped[:, :, 1, 1] == Float32[0 1; 1 0]
        @test cropped[:, :, 1, 2] == permutedims(cropped[:, :, 1, 1])
        enlarged = image_caption_batch(ImageCaptionDataset(manifest; image_size=(4, 8)), 1)
        @test enlarged.images[2, 4, 1, 1] == 0.375f0
        @test enlarged.images[1, 1, 1, 1] == 0f0
        @test enlarged.images[end, end, 1, 1] == 1f0
        reduced = image_caption_batch(ImageCaptionDataset(manifest; image_size=1))
        @test all(==(0.5f0), reduced.images)
    end
end

@testset "Epoch replay, coverage, ordering and shape checks" begin
    mktempdir() do dir
        save(joinpath(dir, "x.png"), fill(Gray(0f0), 2, 2))
        manifest = write_rows(joinpath(dir, "pairs.jsonl"),
                              [(; image="x.png", caption="photo $i") for i in 1:7])
        data = ImageCaptionDataset(manifest; image_size=2)
        rng = Xoshiro(182)
        groups = collect(image_caption_indices(rng, data; batch_size=3))
        @test length.(groups) == [3, 3, 1]
        @test sort(vcat(groups...)) == 1:7
        @test groups == collect(image_caption_indices(Xoshiro(182), data; batch_size=3))
        @test groups != collect(image_caption_indices(rng, data; batch_size=3))
        @test [image_caption_batch(data, g).indices for g in groups] == groups
        before = copy(rng)
        ordered = collect(image_caption_indices(rng, data; batch_size=3, shuffle=false, drop_last=true))
        @test ordered == [1:3, 4:6]
        @test rand(rng) == rand(before)
        @test isempty(collect(image_caption_indices(rng, data; batch_size=8, drop_last=true)))
        for bad in (0, -1, true, 1.0, big(typemax(Int)) + 1)
            @test_throws ArgumentError image_caption_indices(rng, data; batch_size=bad)
            @test_throws ArgumentError ImageCaptionDataset(manifest; image_size=bad)
        end
        for bad in ((0, 2), (1,), (1, 1, 1), (1, true), (typemax(Int), 2))
            @test_throws ArgumentError ImageCaptionDataset(manifest; image_size=bad)
        end
        for bad in (Int[], [true], true, [1.0, 2.0], "1")
            @test_throws ArgumentError image_caption_batch(data, bad)
        end
        @test_throws BoundsError image_caption_batch(data, [1, 8])
        @test_throws BoundsError image_caption_batch(data, 0)
    end
end

@testset "Manifest diagnostics and dataset root" begin
    mktempdir() do dir
        root = mkdir(joinpath(dir, "root"))
        outside = joinpath(dir, "outside.png")
        local_path = joinpath(root, "flower.png")
        save(outside, fill(RGB(1f0, 0f0, 0f0), 3, 3))
        cp(outside, local_path)
        manifest = joinpath(root, "pairs.jsonl")
        @test_throws ArgumentError ImageCaptionDataset(manifest)
        write(manifest, "   \n\n")
        @test_throws ArgumentError ImageCaptionDataset(manifest)
        @test_throws ArgumentError ImageCaptionDataset(manifest; root=joinpath(dir, "missing"))
        valid = (; image="flower.png", caption="花")
        for bad in ("null", "[]", "{", JSON3.write(valid) * " junk",
                    JSON3.write((; image="flower.png", caption=42)),
                    JSON3.write((; image="flower.png", caption=" ")),
                    JSON3.write((; image="flower.png")),
                    JSON3.write((; text="flower")),
                    JSON3.write((; valid..., file_name="other.png")),
                    JSON3.write((; valid..., text="other")))
            write(manifest, "\n", JSON3.write(valid), "\n", bad)
            err = try
                ImageCaptionDataset(manifest)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("pairs.jsonl:3", sprint(showerror, err))
        end
        for path in ("../outside.png", "..\\outside.png", local_path, "C:\\flower.png",
                     "https://example.org/img.png", "bad.txt", "absent.png", "a\0b.jpg")
            write_rows(manifest, [(; image=path, caption="花")])
            @test_throws ArgumentError ImageCaptionDataset(manifest)
        end
        if !Sys.iswindows()
            write_rows(manifest, [valid])
            data = ImageCaptionDataset(manifest; image_size=2)
            rm(local_path)
            symlink(outside, local_path)
            @test_throws ArgumentError image_caption_batch(data)
            @test_throws ArgumentError ImageCaptionDataset(manifest)
        end
    end
end

end
