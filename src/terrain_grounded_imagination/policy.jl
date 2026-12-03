function _tgi_linear_weight(rng, output, input, scale=1f0)
    bound = scale / sqrt(Float32(input))
    return (2f0 .* rand(rng, Float32, output, input) .- 1f0) .* bound
end

function _tgi_policy_mlp(input, hidden, output; actor=false)
    all(width -> width isa Integer && width > 0, hidden) || throw(ArgumentError("invalid MLP hidden width"))
    layers = ()
    for width in hidden
        layers = (layers..., Lux.Dense(input => width, NNlib.elu; init_weight=_tgi_linear_weight))
        input = width
    end
    final = if actor
        Lux.Dense(input => output; init_weight=(rng, out, fan_in) -> _tgi_linear_weight(rng, out, fan_in, 0.01f0),
            init_bias=(_, width) -> zeros(Float32, width))
    else
        Lux.Dense(input => output; init_weight=_tgi_linear_weight)
    end
    return Lux.Chain(layers..., final)
end

_tgi_policy_stats(width) = (; mean=zeros(Float32, width), var=ones(Float32, width), count=0f0)

function _tgi_update_policy_stats(stats, x)
    (stats.count >= 2f8 || isempty(x)) && return stats
    frames = reshape(Float32.(x), size(x, 1), :)
    n = Float32(size(frames, 2))
    center = vec(mean(frames; dims=2))
    variance = vec(mean(abs2, frames .- center; dims=2))
    count = stats.count + n
    delta = center .- stats.mean
    combined = (stats.var .* stats.count .+ variance .* n .+ delta .^ 2 .* (stats.count * n / count)) ./ count
    return (; mean=stats.mean .+ delta .* (n / count), var=combined, count)
end

_tgi_normalize_policy(x, stats) = (x .- stats.mean) ./ sqrt.(stats.var .+ 0.01f0^2)

"""
    Policy(; obs_dim=99, hist=5, extra_dim=102, hidden=(512, 256, 128))

Deployable G1 policy with frame-wise proprioception normalization and a separate
normalizer for the current exteroception. With `ps, st = Lux.setup(rng, policy)`,
call `policy((history, extra), ps, st)` with `observation × batch × time` history
in oldest-to-newest order and `extra × batch` features. The output is `29 × batch`.
Pass `nothing` for `extra` when `extra_dim=0`. A matrix is accepted as the history
when `hist=1`, the setting used by the upstream 2.5D G1 training recipe.
"""
struct Policy{M} <: Lux.AbstractLuxLayer
    net::M
    obs_dim::Int
    hist::Int
    extra_dim::Int
end

function Policy(; obs_dim::Int=99, hist::Int=5, extra_dim::Int=102, hidden=(512, 256, 128))
    obs_dim > 0 && hist > 0 && extra_dim >= 0 || throw(ArgumentError("invalid policy dimensions"))
    net = _tgi_policy_mlp(obs_dim * hist + extra_dim, hidden, 29; actor=true)
    return Policy(net, obs_dim, hist, extra_dim)
end

Lux.initialparameters(rng::AbstractRNG, model::Policy) = Lux.initialparameters(rng, model.net)
Lux.initialstates(rng::AbstractRNG, model::Policy) = (; net=Lux.initialstates(rng, model.net),
    obs_norm=_tgi_policy_stats(model.obs_dim), extra_norm=_tgi_policy_stats(max(1, model.extra_dim)))

function _tgi_extra_features(model::Policy, extra, batch)
    extra isa AbstractMatrix && size(extra, 1) >= model.extra_dim && size(extra, 2) == batch ||
        throw(DimensionMismatch("expected at least $(model.extra_dim) exteroception features for each policy sample"))
    return view(extra, 1:model.extra_dim, :)
end

function (model::Policy)((history, extra)::Tuple, ps, st::NamedTuple)
    ndims(history) <= 3 && size(history, 1) == model.obs_dim && size(history, 3) == model.hist ||
        throw(DimensionMismatch("expected policy history of shape $(model.obs_dim) × batch × $(model.hist)"))
    batch = size(history, 2)
    normalized = _tgi_normalize_policy(reshape(history, model.obs_dim, batch, model.hist), st.obs_norm)
    x = reshape(permutedims(normalized, (1, 3, 2)), model.obs_dim * model.hist, batch)
    if model.extra_dim > 0
        x = vcat(x, _tgi_normalize_policy(_tgi_extra_features(model, extra, batch), st.extra_norm))
    end
    y, net = model.net(x, ps, st.net)
    return y, merge(st, (; net))
end

"""
    Critic(in_dim=198; hidden=(512, 256))

Value MLP with feature normalization. Call `critic(features, ps, st)` with
`in_dim × batch` input. The result is a vector holding one value per sample.
"""
struct Critic{M} <: Lux.AbstractLuxLayer
    net::M
    in_dim::Int
end

function Critic(in_dim::Int=198; hidden=(512, 256))
    in_dim > 0 || throw(ArgumentError("invalid critic input width"))
    return Critic(_tgi_policy_mlp(in_dim, hidden, 1), in_dim)
end

Lux.initialparameters(rng::AbstractRNG, model::Critic) = Lux.initialparameters(rng, model.net)
Lux.initialstates(rng::AbstractRNG, model::Critic) = (; net=Lux.initialstates(rng, model.net),
    norm=_tgi_policy_stats(model.in_dim))

function (model::Critic)(features::AbstractMatrix, ps, st::NamedTuple)
    size(features, 1) == model.in_dim || throw(DimensionMismatch("invalid critic input width"))
    y, net = model.net(_tgi_normalize_policy(features, st.norm), ps, st.net)
    return vec(y), merge(st, (; net))
end

"""
    update_norms(policy, (observations, extra), state)
    update_norms(critic, features, state)

Return a new Lux state with population mean and variance merged from the input.
The policy accepts either current observations or multiple frames, with features
in the first dimension. Each normalizer freezes after its count reaches `2e8`.
"""
function update_norms(model::Policy, (observations, extra)::Tuple, st::NamedTuple)
    size(observations, 1) == model.obs_dim || throw(DimensionMismatch("invalid policy observation width"))
    return Zygote.ignore() do
        obs_norm = _tgi_update_policy_stats(st.obs_norm, observations)
        extra_norm = model.extra_dim == 0 ? st.extra_norm :
            _tgi_update_policy_stats(st.extra_norm, _tgi_extra_features(model, extra, size(observations, 2)))
        merge(st, (; obs_norm, extra_norm))
    end
end

function update_norms(model::Critic, features::AbstractMatrix, st::NamedTuple)
    size(features, 1) == model.in_dim || throw(DimensionMismatch("invalid critic input width"))
    return Zygote.ignore() do
        merge(st, (; norm=_tgi_update_policy_stats(st.norm, features)))
    end
end

"""Discard the oldest frame and append `observation` to the policy history."""
function advance_history(history::AbstractArray{<:Real,3}, observation::AbstractMatrix)
    size(history, 3) > 0 || throw(ArgumentError("policy history must contain at least one frame"))
    size(observation) == (size(history, 1), size(history, 2)) ||
        throw(DimensionMismatch("policy observation and history shapes differ"))
    return cat(view(history, :, :, 2:size(history, 3)), observation; dims=3)
end
