# Foothold supervision and training adapted from ETH Zurich's MIT-licensed
# foothold-prediction-model, 284555bddc9ef4817d82be0a3f6491fbe7a32af4.

"""
    detect_foothold_resets(root_poses; xy_jump_threshold=0.5)

Mark a rollout observation when its root XY position jumps by more than the
threshold before the next observation. Root poses are `(7, time, environment)`
with rows `[x, y, z, qw, qx, qy, qz]`. Returns a `(time, environment)` mask.
"""
function detect_foothold_resets(root_poses::AbstractArray{<:Real,3}; xy_jump_threshold::Real=0.5)
    Base.require_one_based_indexing(root_poses)
    size(root_poses, 1) == 7 || throw(DimensionMismatch("root poses must have seven rows"))
    isfinite(xy_jump_threshold) && xy_jump_threshold >= 0 ||
        throw(ArgumentError("reset jump threshold must be finite and nonnegative"))
    all(isfinite, root_poses) || throw(ArgumentError("root poses must be finite"))
    _, steps, environments = size(root_poses)
    resets = falses(steps, environments)
    for env in 1:environments, t in 1:(steps - 1)
        dx = root_poses[1, t + 1, env] - root_poses[1, t, env]
        dy = root_poses[2, t + 1, env] - root_poses[2, t, env]
        resets[t, env] = hypot(dx, dy) > xy_jump_threshold
    end
    return resets
end

# Apply the inverse of the unit root quaternion to a world-space displacement.
function _foot_xy_in_root(point, root_poses, t, env)
    x = point[1] - root_poses[1, t, env]
    y = point[2] - root_poses[2, t, env]
    z = point[3] - root_poses[3, t, env]
    qw = root_poses[4, t, env]
    qx = -root_poses[5, t, env]
    qy = -root_poses[6, t, env]
    qz = -root_poses[7, t, env]
    body_x, body_y, _ = _wys_rotate((qw, qx, qy, qz), (x, y, z))
    return body_x, body_y
end

"""
    foothold_labels(contacts, root_poses, foot_positions; resets=nothing, xy_jump_threshold=0.5)

Scan a rollout backward to label the strictly future contact of each foot,
skipping its current stance. Contacts are `(foot, time, environment)`, root
poses with unit quaternions are `(7, time, environment)`, and world foot positions are
`(3, foot, time, environment)`. A true `resets[t, env]` ends the episode at `t`.
At a reset or truncated end, follow the upstream positional fallback. Returns
root-frame XY in `[foot1_x, foot1_y, …]` order at each observation.
"""
function foothold_labels(
    contacts::AbstractArray{<:Real,3}, root_poses::AbstractArray{<:Real,3},
    foot_positions::AbstractArray{<:Real,4}; resets=nothing, xy_jump_threshold::Real=0.5,
)
    Base.require_one_based_indexing(contacts, root_poses, foot_positions)
    feet, steps, environments = size(contacts)
    all(>(0), (feet, steps, environments)) || throw(ArgumentError("rollout axes must be nonempty"))
    size(root_poses) == (7, steps, environments) || throw(DimensionMismatch("invalid root pose shape"))
    size(foot_positions) == (3, feet, steps, environments) ||
        throw(DimensionMismatch("invalid foot position shape"))
    all(isfinite, contacts) && all(isfinite, foot_positions) ||
        throw(ArgumentError("contact and foot position data must be finite"))
    reset_mask = if resets === nothing
        detect_foothold_resets(root_poses; xy_jump_threshold)
    else
        resets isa AbstractMatrix{Bool} && size(resets) == (steps, environments) ||
            throw(DimensionMismatch("reset mask must be boolean with shape (time, environment)"))
        all(isfinite, root_poses) || throw(ArgumentError("root poses must be finite"))
        Base.require_one_based_indexing(resets)
        resets
    end

    output_type = promote_type(Float32, eltype(root_poses), eltype(foot_positions))
    targets = Array{output_type}(undef, 2 * feet, steps, environments)
    for env in 1:environments, foot in 1:feet
        next_contact = ntuple(i -> foot_positions[i, foot, steps, env], 3)
        future_contact = next_contact
        was_in_air = false
        for t in steps:-1:1
            point = ntuple(i -> foot_positions[i, foot, t, env], 3)
            if reset_mask[t, env]
                next_contact = point
                future_contact = point
                was_in_air = false
            end
            in_contact = contacts[foot, t, env] > 0.5f0
            if in_contact && was_in_air
                future_contact = next_contact
            end
            in_contact && (next_contact = point)
            contact = in_contact ? future_contact : next_contact
            x, y = _foot_xy_in_root(contact, root_poses, t, env)
            targets[2 * foot - 1, t, env] = x
            targets[2 * foot, t, env] = y
            was_in_air = !in_contact
        end
    end
    return targets
end

"""
    foothold_training_samples(states, contacts, root_poses, foot_positions; kwargs...)

Pair system states at `1:T-1` with the upstream contact-label scan on `2:T`,
using root poses from the latter sequence. Rollout states are `(feature, time,
environment)`. Returns feature-by-sample `inputs` and `targets` matrices.
An explicit reset mask applies to the original, unsliced rollout.
"""
function foothold_training_samples(
    states::AbstractArray{<:Real,3}, contacts::AbstractArray{<:Real,3},
    root_poses::AbstractArray{<:Real,3}, foot_positions::AbstractArray{<:Real,4};
    resets=nothing, xy_jump_threshold::Real=0.5,
)
    Base.require_one_based_indexing(states, contacts, root_poses, foot_positions)
    features, steps, environments = size(states)
    features > 0 && steps >= 2 && environments > 0 ||
        throw(ArgumentError("foothold training requires at least two rollout observations"))
    size(contacts)[2:3] == (steps, environments) && size(root_poses) == (7, steps, environments) &&
        size(foot_positions) == (3, size(contacts, 1), steps, environments) ||
        throw(DimensionMismatch("rollout time and environment axes must agree"))
    if resets !== nothing
        resets isa AbstractMatrix{Bool} && size(resets) == (steps, environments) ||
            throw(DimensionMismatch("reset mask must be boolean with shape (time, environment)"))
    end
    mask = resets === nothing ? nothing : view(resets, 2:steps, :)
    targets = foothold_labels(view(contacts, :, 2:steps, :), view(root_poses, :, 2:steps, :),
        view(foot_positions, :, :, 2:steps, :); resets=mask, xy_jump_threshold)
    inputs = reshape(view(states, :, 1:(steps - 1), :), features, :)
    return (; inputs, targets=reshape(targets, size(targets, 1), :))
end

function _foothold_training_network(inputs, outputs, widths, epsilon, negative_slope)
    layers = ()
    for width in widths
        activation(x) = NNlib.leakyrelu(x, negative_slope)
        dense = Lux.Dense(inputs => width; init_weight=Lux.WeightInitializers.orthogonal)
        norm = Lux.LayerNorm((width,), activation; epsilon, dims=1)
        layers = (layers..., dense, norm)
        inputs = width
    end
    return Lux.Chain(layers..., Lux.Dense(inputs => outputs; init_weight=Lux.WeightInitializers.orthogonal))
end

_foothold_huber(error, delta) = ifelse(abs(error) <= delta,
    0.5f0 * abs2(error), delta * (abs(error) - 0.5f0 * delta))

"""
    fit_foothold_predictor(inputs, targets; rng=Random.default_rng(), kwargs...)

Train a fresh normalized FPM with Adam and Huber loss on CPU. The default
architecture and optimization settings follow ETH's reference trainer.
Returns the `predictor`, initial and final held-out Huber losses, and the
training/validation sample counts. The split and initialization use `rng`.
"""
function fit_foothold_predictor(
    inputs::AbstractMatrix{<:Real}, targets::AbstractMatrix{<:Real};
    rng=Random.default_rng(), hidden_dims=(128, 128), learning_rate::Real=5f-3,
    batch_size::Int=1024, epochs::Int=25, huber_delta::Real=0.01f0, train_fraction::Real=0.8,
    epsilon::Real=1f-5, negative_slope::Real=0.1f0,
)
    samples = size(inputs, 2)
    size(targets, 2) == samples || throw(DimensionMismatch("input and target sample counts differ"))
    size(inputs, 1) > 0 && size(targets, 1) > 0 && iseven(size(targets, 1)) ||
        throw(ArgumentError("training requires input features and planar XY targets"))
    all(width -> width isa Integer && width > 0, hidden_dims) ||
        throw(ArgumentError("hidden layer widths must be positive integers"))
    batch_size > 0 && epochs > 0 || throw(ArgumentError("batch size and epochs must be positive"))
    rate, delta, eps, slope = Float32.((learning_rate, huber_delta, epsilon, negative_slope))
    all(v -> isfinite(v) && v > 0, (rate, delta, eps)) && isfinite(slope) && 0 <= slope <= 1 ||
        throw(ArgumentError("invalid foothold optimizer or activation parameter"))
    0 < train_fraction < 1 || throw(ArgumentError("train_fraction must be between zero and one"))
    train_count = floor(Int, samples * train_fraction)
    2 <= train_count < samples || throw(ArgumentError("need at least two training samples and one validation sample"))

    # Materialize CPU data and fit normalization using only the training split.
    x, y = Matrix{Float32}(inputs), Matrix{Float32}(targets)
    all(isfinite, x) && all(isfinite, y) || throw(ArgumentError("training samples must be finite Float32 values"))
    indices = Random.randperm(rng, samples)
    train = indices[1:train_count]
    held_out = indices[(train_count + 1):end]
    train_input = view(x, :, train)
    input_mean = vec(Statistics.mean(train_input; dims=2))
    input_std = max.(vec(Statistics.std(train_input; dims=2)), 1f-6)
    x .= (x .- input_mean) ./ input_std

    model = _foothold_training_network(size(x, 1), size(y, 1), hidden_dims, eps, slope)
    parameters, state = Lux.setup(rng, model)
    optimizer = Optimisers.setup(Optimisers.Adam(rate), parameters)
    loss(p, ids) = Statistics.mean(_foothold_huber.(
        first(Lux.apply(model, x[:, ids], p, state)) .- y[:, ids], delta))
    function validation_loss(p)
        total = 0.0
        for ids in Iterators.partition(held_out, batch_size)
            total += loss(p, ids) * length(ids)
        end
        return total / length(held_out)
    end

    initial_loss = validation_loss(parameters)
    for _ in 1:epochs
        Random.shuffle!(rng, train)
        for ids in Iterators.partition(train, batch_size)
            fit = Zygote.withgradient(p -> loss(p, ids), parameters)
            isfinite(fit.val) || throw(ArgumentError("nonfinite foothold training loss"))
            Optimisers.update!(optimizer, parameters, only(fit.grad))
        end
    end
    final_loss = validation_loss(parameters)
    isfinite(final_loss) || throw(ArgumentError("nonfinite foothold validation loss"))

    layers = values(parameters)
    dense = layers[1:2:end]
    norms = layers[2:2:end]
    predictor = FootholdPredictor(map(p -> p.weight, dense), map(p -> vec(p.bias), dense),
        map(p -> vec(p.scale), norms), map(p -> vec(p.bias), norms), input_mean, input_std;
        epsilon=eps, negative_slope=slope)
    return (; predictor, initial_validation_loss=initial_loss, validation_loss=final_loss,
        train_samples=train_count, validation_samples=length(held_out))
end

function fit_foothold_predictor(
    states::AbstractArray{<:Real,3}, contacts::AbstractArray{<:Real,3},
    root_poses::AbstractArray{<:Real,3}, foot_positions::AbstractArray{<:Real,4};
    resets=nothing, xy_jump_threshold::Real=0.5, kwargs...,
)
    samples = foothold_training_samples(states, contacts, root_poses, foot_positions;
        resets, xy_jump_threshold)
    return fit_foothold_predictor(samples.inputs, samples.targets; kwargs...)
end

"""Whether to start collecting a fresh FPM refit rollout at this policy iteration."""
function should_refit_footholds(iteration::Integer; bootstrap_iterations::Integer=500, refit_every::Integer=500)
    iteration >= 0 && bootstrap_iterations >= 0 && refit_every > 0 ||
        throw(ArgumentError("invalid foothold refit cadence"))
    return iteration >= bootstrap_iterations && (iteration - bootstrap_iterations) % refit_every == 0
end
