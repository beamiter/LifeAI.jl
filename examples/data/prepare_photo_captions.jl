# Run with julia --project=. examples/data/prepare_photo_captions.jl [directory]
# Credits and public-domain / CC0 sources are listed in Chapter 185.
module PhotoCaptions

using Downloads: download
using SHA: sha256
using JSON3

const SOURCE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data"
const PHOTOS = (
    ("chelsea.png", "绿眼睛的虎斑猫特写", "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb"),
    ("coffee.png", "木桌上的红色咖啡杯", "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7"),
    ("rocket.jpg", "蓝色夜空下的白色火箭", "c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c"),
    ("astronaut.png", "穿橙色宇航服的宇航员", "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"),
)

function verify(path, digest)
    bytes2hex(open(sha256, path)) == digest || error("unexpected image contents at $path")
end

function prepare(dir=joinpath("artifacts", "photos"))
    mkpath(dir)
    manifest = joinpath(dir, "captions.jsonl")
    rows = IOBuffer()
    for (image, caption, _) in PHOTOS
        println(rows, JSON3.write((; image, caption)))
    end
    payload = take!(rows)
    if isfile(manifest)
        read(manifest) == payload || error("existing manifest differs, choose a new directory")
    end
    for (image, _, digest) in PHOTOS
        dest = joinpath(dir, image)
        if isfile(dest)
            verify(dest, digest)
        else
            mktempdir(dir) do tmp
                path = download("$SOURCE/$image", joinpath(tmp, image))
                verify(path, digest)
                mv(path, dest)
            end
        end
    end
    isfile(manifest) || write(manifest, payload)
    return manifest
end

end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    println(PhotoCaptions.prepare(ARGS...))
end
