# Dynamics rules from ETH Zürich's terrain-grounded-imagination (MIT),
# revision ac75a3233f4fcdffb9d677be9d7284fb801a7619, tgi/src/tgi/world_model/networks.py.
# The raw state layout follows SuperMimic's generalized coordinates.

_tgi_rotate(q, v) = SuperMimic._sm_rotate(q, v)
_tgi_conj(q) = SuperMimic._sm_conj(q)
_tgi_cross(a, b) = SuperMimic._sm_cross(a, b)

struct ImpulseWorldModel{N,S}
    network::N
    state::S
    joint_mask::Matrix{Float32}
    input_mean::Vector{Float32}
    input_std::Vector{Float32}
    delta_mean::Vector{Float32}
    delta_std::Vector{Float32}
    sole_half::NTuple{2,Float32}
end

_impulse_joints(model::ImpulseWorldModel) = size(model.joint_mask, 2)
_tgi_delta_dim(joints) = 12 + 2joints
_tgi_raw_dim(joints, feet) = _tgi_delta_dim(joints) * (7 + joints) + 7feet

function _tgi_normalization(values, width, label; scale=false)
    result = collect(Float32, values)
    length(result) == width || throw(DimensionMismatch("$label requires $width values"))
    all(isfinite, result) && (!scale || all(>(0f0), result)) ||
        throw(ArgumentError("$label requires finite values and positive scales"))
    return result
end

"""
    setup_impulse_world_model(rng, joint_mask; hidden=(1024,1024,1024), ...)

Make the 2.5D contact-impulse model and return `(; model, parameters)`.
`joint_mask[foot,joint]` identifies the hinges on that sole's kinematic chain.
The G1 defaults use 205 inputs and 2,534 raw outputs. Input and increment
normalization can be supplied from simulator rollouts before training.
"""
function setup_impulse_world_model(rng, joint_mask::AbstractMatrix;
        hidden=(1024, 1024, 1024), terrain_dim=68, conditioning_dim=9,
        sole_half=(0.093f0, 0.04f0), normalization=nothing)
    feet, joints = size(joint_mask)
    min(feet, joints, terrain_dim, conditioning_dim) > 0 || throw(ArgumentError("invalid impulse model dimensions"))
    all(value -> value == 0 || value == 1, joint_mask) || throw(ArgumentError("the joint mask must be binary"))
    all(width -> width isa Integer && width > 0, hidden) || throw(ArgumentError("hidden widths must be positive integers"))
    length(sole_half) == 2 && all(value -> isfinite(value) && value > 0, sole_half) ||
        throw(ArgumentError("sole half length and width must be finite and positive"))
    delta_dim = _tgi_delta_dim(joints)
    inputs = delta_dim + terrain_dim + 2joints + conditioning_dim
    output = _tgi_raw_dim(joints, feet)
    width = inputs
    layers = ()
    for next in hidden
        layers = (layers..., Lux.Dense(width => next), Lux.LayerNorm((next,), NNlib.swish; dims=1))
        width = next
    end
    zero_weight = (rng, dims...) -> zeros(Float32, dims...)
    network = Lux.Chain(layers..., Lux.Dense(width => output; init_weight=zero_weight, init_bias=zero_weight))
    parameters, state = Lux.setup(rng, network)
    stats = normalization === nothing ? (;
        input_mean=zeros(Float32, inputs), input_std=ones(Float32, inputs),
        delta_mean=zeros(Float32, delta_dim), delta_std=ones(Float32, delta_dim),
    ) : normalization
    model = ImpulseWorldModel(network, state, Matrix{Float32}(joint_mask),
        _tgi_normalization(stats.input_mean, inputs, "input mean"),
        _tgi_normalization(stats.input_std, inputs, "input standard deviation"; scale=true),
        _tgi_normalization(stats.delta_mean, delta_dim, "increment mean"),
        _tgi_normalization(stats.delta_std, delta_dim, "increment standard deviation"; scale=true),
        (Float32(sole_half[1]), Float32(sole_half[2])))
    return (; model, parameters)
end

@views function _tgi_state_parts(state, joints)
    size(state, 1) == 13 + 2joints || throw(DimensionMismatch("invalid grounded robot-state width"))
    return (; p=state[1:3, :], q=SuperMimic._sm_unitquat(state[4:7, :]), joint=state[8:7+joints, :],
        v=state[8+joints:10+joints, :], w=state[11+joints:13+joints, :], jointv=state[14+joints:end, :])
end

"""Heading-invariant tilt, body-frame twist and joint state used by the world model."""
function invariant_robot_features(state::AbstractMatrix, joints::Int=(size(state, 1)-13)÷2)
    s = _tgi_state_parts(state, joints)
    yaw = SuperMimic._sm_yaw(s.q)
    tilt = SuperMimic._sm_qmul(_tgi_conj(yaw), s.q)
    return vcat(SuperMimic._sm_rot6(tilt), _tgi_rotate(_tgi_conj(s.q), s.v),
        _tgi_rotate(_tgi_conj(s.q), s.w), s.joint, s.jointv)
end

"""Convert official friction, torso, latency and actuator conditioning to nine features."""
@views function normalize_dynamics_conditioning(domain::AbstractMatrix, joints::Int=29)
    size(domain, 1) == joints + 9 || throw(DimensionMismatch("invalid dynamics domain width"))
    e = domain[5+joints:end, :]
    return vcat((domain[1:1, :] .- 0.75f0) ./ 0.45f0, domain[2:4, :] ./ 0.03f0,
        e[1:1, :] ./ 0.15f0 .- 1f0, e[2:2, :] ./ 0.075f0 .- 1f0,
        (e[3:3, :] .- 1.1f0) ./ 0.4f0, e[4:4, :] ./ 2f0 .- 1f0, (e[5:5, :] .- 1f0) ./ 2f0)
end

function _tgi_validate_geometry(geometry, feet, joints, batch)
    size(geometry.gap) == (feet, batch) && size(geometry.normal) == (3, feet, batch) &&
        size(geometry.position) == (3, feet, batch) && size(geometry.quaternion) == (4, feet, batch) ||
        throw(DimensionMismatch("invalid sole contact geometry"))
    size(geometry.axes) == size(geometry.origins) == (3, joints, batch) ||
        throw(DimensionMismatch("invalid world joint frames"))
    return nothing
end

@views function _tgi_wrench(yaw, yc, geometry, sole_half)
    feet, batch = size(geometry.gap)
    load_logit = reshape(yc[1, :, :], feet, batch)
    contact = NNlib.sigmoid.((0.04f0 .- geometry.gap) ./ 0.01f0) .* NNlib.sigmoid.(load_logit)
    magnitude = reshape(100f0 .* contact .* NNlib.softplus.(reshape(yc[2, :, :], feet, batch)), 1, feet, batch)
    planar = cat(yc[3:4, :, :], zero.(yc[3:3, :, :]); dims=1)
    tangential = _tgi_rotate(reshape(yaw, 4, 1, batch), planar)
    normal = geometry.normal
    tangent = tangential .- sum(tangential .* normal; dims=1) .* normal
    radius = sqrt.(sum(abs2, tangent; dims=1) .+ 1f-8)
    force = magnitude .* (normal .+ (tanh.(radius) ./ radius) .* tangent)
    arms = reshape(Float32[sole_half[2], sole_half[1], 0.02f0], 3, 1, 1)
    torque = _tgi_rotate(geometry.quaternion, magnitude .* arms .* tanh.(yc[5:7, :, :]))
    return (; force, torque, contact)
end

function _tgi_generalized_force(s, wrench, geometry, mask)
    force, torque = wrench.force, wrench.torque
    feet, joints = size(mask)
    batch = size(force, 3)
    root_offset = geometry.position .- reshape(s.p, 3, 1, batch)
    force_world = reshape(sum(force; dims=2), 3, batch)
    moment_world = reshape(sum(_tgi_cross(root_offset, force) .+ torque; dims=2), 3, batch)
    lever = reshape(geometry.position, 3, feet, 1, batch) .- reshape(geometry.origins, 3, 1, joints, batch)
    moments = _tgi_cross(lever, reshape(force, 3, feet, 1, batch)) .+ reshape(torque, 3, feet, 1, batch)
    axial = sum(reshape(geometry.axes, 3, 1, joints, batch) .* moments; dims=1)
    torques = reshape(sum(axial .* reshape(mask, 1, feet, joints, 1); dims=2), joints, batch)
    inverse = _tgi_conj(s.q)
    return vcat(_tgi_rotate(inverse, force_world) ./ 350f0,
        _tgi_rotate(inverse, moment_world) ./ 100f0, torques ./ 50f0)
end

@views function _tgi_apply_delta(s, yaw, delta, joints)
    next_rotation = SuperMimic._sm_qmul(s.q, SuperMimic._sm_expquat(delta[4:6, :] .* 0.5f0))
    return vcat(s.p .+ _tgi_rotate(yaw, delta[1:3, :]), SuperMimic._sm_unitquat(next_rotation),
        s.joint .+ delta[13:12+joints, :], s.v .+ _tgi_rotate(s.q, delta[7:9, :]),
        s.w .+ _tgi_rotate(s.q, delta[10:12, :]), s.jointv .+ delta[13+joints:end, :])
end

"""Apply the learned free-flight and terrain-gated sole wrench increments to one batch."""
@views function apply_contact_impulse(model::ImpulseWorldModel, state::AbstractMatrix, raw::AbstractMatrix, geometry)
    feet, joints = size(model.joint_mask)
    batch = size(state, 2)
    size(raw) == (_tgi_raw_dim(joints, feet), batch) || throw(DimensionMismatch("invalid impulse network output size"))
    _tgi_validate_geometry(geometry, feet, joints, batch)
    s = _tgi_state_parts(state, joints)
    yaw = SuperMimic._sm_yaw(s.q)
    n = _tgi_delta_dim(joints)
    free = raw[1:n, :]
    contact_params = reshape(raw[n+1:n+7feet, :], 7, feet, batch)
    matrix = permutedims(reshape(raw[n+7feet+1:end, :], 6+joints, n, batch), (2, 1, 3))
    wrench = _tgi_wrench(yaw, contact_params, geometry, model.sole_half)
    generalized_force = _tgi_generalized_force(s, wrench, geometry, model.joint_mask)
    correction = reshape(NNlib.batched_mul(matrix, reshape(generalized_force, 6+joints, 1, batch)), n, batch)
    delta = (free .+ correction) .* model.delta_std .+ model.delta_mean
    probability = clamp.(wrench.contact, 1f-5, 1f0-1f-5)
    return (; state=_tgi_apply_delta(s, yaw, delta, joints),
        contact_logits=log.(probability) .- log1p.(-probability),
        forces=wrench.force, contact_probability=wrench.contact, generalized_force)
end

function impulse_step(model::ImpulseWorldModel, parameters, state::AbstractMatrix, terrain_features::AbstractMatrix,
        action::AbstractMatrix, previous_action::AbstractMatrix, conditioning::AbstractMatrix, geometry)
    joints = _impulse_joints(model)
    size(action) == size(previous_action) == (joints, size(state, 2)) ||
        throw(DimensionMismatch("invalid impulse action and previous-action shapes"))
    input = vcat(invariant_robot_features(state, joints), terrain_features, action, previous_action, conditioning)
    size(input, 1) == length(model.input_mean) || throw(DimensionMismatch("invalid impulse network input size"))
    raw, _ = Lux.apply(model.network, (input .- model.input_mean) ./ model.input_std, parameters, model.state)
    return apply_contact_impulse(model, state, raw, geometry)
end

@views function _tgi_rotation_delta(reference_q, target_q)
    rel = SuperMimic._sm_qmul(_tgi_conj(reference_q), target_q)
    sign = ifelse.(rel[1:1, :] .< 0f0, -1f0, 1f0)
    scalar = rel[1:1, :] .* sign
    direction = rel[2:4, :] .* sign
    radius = sqrt.(sum(abs2, direction; dims=1) .+ 1f-12)
    return direction .* (2f0 .* atan.(radius, scalar) ./ radius)
end

"""Signed local-frame pose and velocity error with the official increment order."""
function grounded_state_error(predicted::AbstractMatrix, truth::AbstractMatrix, joints::Int=(size(truth, 1)-13)÷2)
    size(predicted) == size(truth) || throw(DimensionMismatch("predicted and reference states differ in shape"))
    real = _tgi_state_parts(truth, joints)
    pred = _tgi_state_parts(predicted, joints)
    inverse = _tgi_conj(real.q)
    return vcat(_tgi_rotate(_tgi_conj(SuperMimic._sm_yaw(real.q)), pred.p .- real.p),
        _tgi_rotation_delta(real.q, pred.q), _tgi_rotate(inverse, pred.v .- real.v),
        _tgi_rotate(inverse, pred.w .- real.w), pred.joint .- real.joint, pred.jointv .- real.jointv)
end
