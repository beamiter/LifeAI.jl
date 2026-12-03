using Test
using Random: MersenneTwister
using LinearAlgebra: cross, dot, norm
import Zygote

@testset "TGI contact gate and zero initialization" begin
    mask = Bool[1 0; 0 1]
    setup = setup_impulse_world_model(MersenneTwister(129), mask;
        hidden=(8,), terrain_dim=3, conditioning_dim=2)
    (; model, parameters) = setup
    joints, feet, batch = 2, 2, 2
    state = zeros(Float32, 13 + 2joints, batch)
    state[4, :] .= 1
    state[1:3, :] .= Float32[0 1; 2 0; 0.8 0.7]
    quaternion = zeros(Float32, 4, feet, batch)
    quaternion[1, :, :] .= 1
    normals = zeros(Float32, 3, feet, batch)
    normals[3, :, :] .= 1
    geometry = (; gap=Float32[0.04 0.12; -0.04 0.04], normal=normals,
        position=zeros(Float32, 3, feet, batch), quaternion,
        axes=zeros(Float32, 3, joints, batch), origins=zeros(Float32, 3, joints, batch))
    terrain = Float32[0 1; -1 2; 1 -3]
    action = Float32[0.2 -0.1; 0.1 -0.5]
    previous = zero.(action)
    conditioning = ones(Float32, 2, batch)
    output = impulse_step(model, parameters, state, terrain, action, previous, conditioning, geometry)
    expected_contact = inv.(2f0 .* (1f0 .+ exp.((geometry.gap .- 0.04f0) ./ 0.01f0)))
    @test output.state ≈ state
    @test output.contact_probability ≈ expected_contact
    @test output.contact_probability[1, 1] ≈ 0.25f0
    @test output.contact_probability[1, 2] < 0.001f0
    @test output.contact_probability[2, 1] > 0.49f0
    @test iszero(output.forces[1:2, :, :])
    @test output.forces[3, :, :] ≈ 100f0 * log(2f0) .* expected_contact
    @test inv.(1f0 .+ exp.(-output.contact_logits)) ≈ expected_contact

    objective(ps) = sum(abs2, impulse_step(model, ps, state, terrain,
        action, previous, conditioning, geometry).state)
    gradient = only(Zygote.gradient(objective, parameters))
    output_layer = last(values(gradient))
    @test all(isfinite, output_layer.weight)
    @test all(isfinite, output_layer.bias)
    @test any(!iszero, output_layer.bias)
    @test_throws DimensionMismatch impulse_step(model, parameters, state, terrain,
        action[1:1, :], previous, conditioning, geometry)
end

@testset "TGI row-major impulse and frame conventions" begin
    joints, feet, batch = 2, 1, 1
    n = 12 + 2joints
    inputs = n + 3 + 2joints + 2
    stats = (; input_mean=zeros(Float32, inputs), input_std=ones(Float32, inputs),
        delta_mean=collect(range(-0.01f0, 0.02f0; length=n)),
        delta_std=collect(range(0.7f0, 1.3f0; length=n)))
    (; model) = setup_impulse_world_model(MersenneTwister(9), Bool[1 0];
        hidden=(), terrain_dim=3, conditioning_dim=2, normalization=stats)
    # Root rotation Rz(90°) Rx(90°): body (x,y,z) -> world (z,x,y).
    # The sole has only the 90° yaw. Its moment therefore changes axes.
    root = Float32[1, 2, 3]
    joint_pos, joint_vel = Float32[0.2, -0.4], Float32[0.6, -0.7]
    vel, ang = Float32[0.3, 0.4, 0.5], Float32[-0.2, 0.1, 0.3]
    state = reshape(vcat(root, fill(0.5f0, 4), joint_pos, vel, ang, joint_vel), :, batch)
    s = sqrt(0.5f0)
    geometry = (; gap=fill(0.04f0, feet, batch),
        normal=reshape(Float32[0, 0, 1], 3, feet, batch),
        position=reshape(root .+ Float32[1, 0, 0], 3, feet, batch),
        quaternion=reshape(Float32[s, 0, 0, s], 4, feet, batch),
        axes=reshape(Float32[0 1; 1 0; 0 0], 3, joints, batch),
        origins=reshape(hcat(root, root .+ Float32[0, 0, -1]), 3, joints, batch))
    free = collect(range(-0.025f0, 0.045f0; length=n))
    contact = Float32[0, log(expm1(1f0)), atanh(0.5f0), 0, atanh(0.6f0), atanh(-0.3f0), atanh(0.2f0)]
    coefficients = Float32[(row + column^2) * (-1)^column / 500 for row in 1:n, column in 1:6+joints]
    raw = reshape(vcat(free, contact, vec(permutedims(coefficients))), :, batch)
    out = apply_contact_impulse(model, state, raw, geometry)

    expected_world_force = Float32[0, 12.5, 25]
    expected_world_moment = Float32[0.6975, -24.4, 12.6]
    generalized = vcat(expected_world_force[[2, 3, 1]] ./ 350f0,
        expected_world_moment[[2, 3, 1]] ./ 100f0, Float32[-24.4f0 / 50f0, 0])
    @test vec(out.forces) ≈ expected_world_force atol=5f-6
    @test vec(out.generalized_force) ≈ generalized atol=5f-7
    @test vec(out.contact_probability) ≈ [0.25f0]

    delta = (free .+ coefficients * generalized) .* stats.delta_std .+ stats.delta_mean
    theta = delta[4:6]
    half = norm(theta) / 2
    u = (sin(half) / norm(theta)) .* theta
    qvec = fill(0.5f0, 3)
    expected_quaternion = vcat(0.5f0 * cos(half) - dot(qvec, u),
        0.5f0 .* u .+ cos(half) .* qvec .+ cross(qvec, u))
    expected = vcat(root .+ Float32[-delta[2], delta[1], delta[3]], expected_quaternion,
        joint_pos .+ delta[13:14], vel .+ delta[[9, 7, 8]], ang .+ delta[[12, 10, 11]],
        joint_vel .+ delta[15:16])
    @test vec(out.state) ≈ expected atol=3f-7
    @test vec(grounded_state_error(out.state, state)) ≈ delta atol=3f-7
    @test vec(invariant_robot_features(state)) ≈ vcat(Float32[1, 0, 0, 0, 0, 1],
        vel[[2, 3, 1]], ang[[2, 3, 1]], joint_pos, joint_vel) atol=3f-7

    function objective(values, gap)
        prediction = apply_contact_impulse(model, state, values, merge(geometry, (; gap)))
        return prediction.state[2, 1] + 0.01f0 * prediction.forces[3, 1, 1]
    end
    draw, dgap = Zygote.gradient(objective, raw, geometry.gap)
    @test all(isfinite, draw)
    @test isfinite(only(dgap))
    index = n + length(contact) + 7  # First increment, first hinge load.
    directions = zero.(raw)
    directions[index] = 1f0
    epsilon = 1f-3
    @test draw[index] ≈ (objective(raw .+ epsilon .* directions, geometry.gap) -
        objective(raw .- epsilon .* directions, geometry.gap)) / (2epsilon) atol=2f-4
    @test only(dgap) ≈ (objective(raw, geometry.gap .+ epsilon) -
        objective(raw, geometry.gap .- epsilon)) / (2epsilon) rtol=2f-3

    domain = reshape(Float32[0.75, 0, 0, 0, 0.2, -0.4, 0.15, 0.075, 1.1, 2, 1], :, 1)
    @test iszero(normalize_dynamics_conditioning(domain, joints))
    @test_throws ArgumentError setup_impulse_world_model(MersenneTwister(9), [1 2]; hidden=())
end
