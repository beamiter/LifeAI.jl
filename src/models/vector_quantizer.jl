using Lux
using ChainRulesCore: ignore_derivatives
using NNlib: gather
using Random: AbstractRNG

"""
    VectorQuantizer(width, codebook_size; chunk_size=1024)

Learn a codebook with one embedding per column. Quantize either a feature
matrix (width, batch) or an image latent (height, width, channels, batch).
The embedding width must match the feature or channel count. Look up the
nearest embedding by squared Euclidean distance, breaking ties by first ID.

Returns `(; indices, quantized, latent)` and the Lux state. The forward values
of `latent` equal `quantized`. Gradients through `latent` go straight to the
input, while gradients through `quantized` update the selected codebook entries.
"""
struct VectorQuantizer <: AbstractLuxLayer
    width::Int
    codebook_size::Int
    chunk_size::Int

    function VectorQuantizer(width, codebook_size; chunk_size=1024)
        d = _transformer_positive_host_int(width, "width")
        k = _transformer_positive_host_int(codebook_size, "codebook_size")
        n = _transformer_positive_host_int(chunk_size, "chunk_size")
        d <= typemax(Int) ÷ k || throw(ArgumentError("codebook size exceeds host range"))
        return new(d, k, n)
    end
end

function LuxCore.initialparameters(rng::AbstractRNG, layer::VectorQuantizer)
    table = randn(rng, Float32, layer.width, layer.codebook_size)
    return (; codebook=table ./ sqrt(Float32(layer.width)))
end

LuxCore.parameterlength(layer::VectorQuantizer) = layer.width * layer.codebook_size

function _vq_indices(layer, x, table)
    _latent_array(x, "quantizer input")
    ndims(x) in (2, 4) && size(x, ndims(x) - 1) == layer.width ||
        throw(DimensionMismatch("expected a feature matrix or HWCB latent of width $(layer.width)"))
    size(table) == (layer.width, layer.codebook_size) ||
        throw(DimensionMismatch("invalid codebook shape"))
    all(isfinite, x) && all(isfinite, table) ||
        throw(ArgumentError("quantizer inputs and codebook entries must be finite"))
    spatial = ndims(x) == 4
    flat = spatial ? reshape(permutedims(x, (3, 1, 2, 4)), layer.width, :) : x
    n = size(flat, 2)
    ids = similar(flat, Int, n)
    # Subtract before squaring so nearby embeddings with a large common
    # offset remain distinguishable. Reuse one (codes, chunk) work buffer.
    T = promote_type(Float32, eltype(flat), eltype(table))
    chunk = min(n, layer.chunk_size)
    buffer = similar(flat, T, layer.codebook_size, chunk)
    for cols in Iterators.partition(1:n, chunk)
        distances = view(buffer, :, 1:length(cols))
        fill!(distances, zero(T))
        for d in 1:layer.width
            candidates = view(table, d, :)
            inputs = view(flat, d:d, cols)
            distances .+= abs2.(T.(candidates) .- T.(inputs))
        end
        view(ids, cols) .= vec(getindex.(argmin(distances; dims=1), 1))
    end
    return spatial ? reshape(ids, size(x, 1), size(x, 2), size(x, 4)) : ids
end

function _vq_lookup(table, ids)
    values = gather(table, ids)
    return ndims(ids) == 1 ? values : permutedims(values, (2, 3, 1, 4))
end

function (layer::VectorQuantizer)(x, ps, st::NamedTuple)
    ids = ignore_derivatives(() -> _vq_indices(layer, x, ps.codebook))
    quantized = _vq_lookup(ps.codebook, ids)
    # Compute the exact code vector in the forward pass without cancellation.
    latent = ignore_derivatives(quantized) .+ (x .- ignore_derivatives(x))
    return (; indices=ids, quantized, latent), st
end

"""
    VQAutoencoder(input_size, latent_dim, codebook_size; hidden_dims, activation, chunk_size)
    VQVAE(input_size, latent_dim, codebook_size; kwargs...)

Vector-quantized autoencoder with the same dense and convolutional backbones
as [`Autoencoder`](@ref). `encode` returns one-based integer IDs (one per
example or spatial site), and `decode` reconstructs from IDs. Use the full
model call for training with [`vqvae_loss`](@ref).
"""
@concrete struct VQAutoencoder <: AbstractLuxContainerLayer{(:backbone, :quantizer)}
    backbone
    quantizer
end

const VQVAE = VQAutoencoder

function VQAutoencoder(input_size, latent_dim, codebook_size;
                       hidden_dims=nothing, activation=gelu, chunk_size=1024)
    backbone = Autoencoder(input_size, latent_dim; hidden_dims, activation)
    quantizer = VectorQuantizer(latent_dim, codebook_size; chunk_size)
    return VQAutoencoder(backbone, quantizer)
end

function encode(model::VQAutoencoder, x, ps, st::NamedTuple)
    z, backbone = encode(model.backbone, x, ps.backbone, st.backbone)
    ids = _vq_indices(model.quantizer, z, ps.quantizer.codebook)
    return ids, merge(st, (; backbone))
end

function decode(model::VQAutoencoder, ids, ps, st::NamedTuple)
    ids isa AbstractArray{<:Integer} && !isempty(ids) ||
        throw(ArgumentError("expected a nonempty array of integer code IDs"))
    Base.front(size(ids)) == Base.front(model.backbone.latent_shape) ||
        throw(DimensionMismatch("unexpected shape for code IDs"))
    all(i -> !(i isa Bool) && 1 <= i <= model.quantizer.codebook_size, ids) ||
        throw(ArgumentError("code IDs must be one-based and within the codebook"))
    z = _vq_lookup(ps.quantizer.codebook, ids)
    reconstruction, backbone = decode(model.backbone, z, ps.backbone, st.backbone)
    return reconstruction, merge(st, (; backbone))
end

function (model::VQAutoencoder)(x, ps, st::NamedTuple)
    encoded, encoder_state = encode(model.backbone, x, ps.backbone, st.backbone)
    q, quantizer = model.quantizer(encoded, ps.quantizer, st.quantizer)
    reconstruction, backbone = decode(model.backbone, q.latent, ps.backbone, encoder_state)
    return (; reconstruction, encoded, q.quantized, q.indices), (; backbone, quantizer)
end

"""
    vqvae_loss(output, target; beta=0.25f0, likelihood=:gaussian, reduction=:mean)

Reconstruction plus codebook error plus beta times encoder commitment
error. The two squared errors have equal values and distinct gradients.
All terms are summed within each example before the batch reduction.
"""
function vqvae_loss(output, target; beta=0.25f0, likelihood=:gaussian, reduction=:mean)
    (; encoded, quantized) = output
    _latent_pair(encoded, quantized)
    reconstruction = reconstruction_loss(output.reconstruction, target; likelihood, reduction)
    size(encoded, ndims(encoded)) == size(target, ndims(target)) ||
        throw(DimensionMismatch("latent and reconstruction batch sizes differ"))
    weight = _latent_beta(beta, eltype(encoded))
    codebook = _latent_reduce(abs2.(quantized .- ignore_derivatives(encoded)), reduction)
    commitment = _latent_reduce(abs2.(encoded .- ignore_derivatives(quantized)), reduction)
    loss = reconstruction .+ codebook .+ weight .* commitment
    return (; loss, reconstruction, codebook, commitment)
end
