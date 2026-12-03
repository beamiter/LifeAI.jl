#!/usr/bin/env julia
# Offline system identification and open-loop evaluation on measured G1 transitions.
using JSON3, LinearAlgebra, Lux, Random, Serialization, SHA, Statistics
using LifeAI: SuperMimic
using LifeAI.TerrainGroundedImagination

function read_episodes(path)
    episodes = Dict{String, Vector{JSON3.Object}}()
    for line in eachline(path)
        r = JSON3.read(line)
        rows = get!(episodes, String(r.episode), JSON3.Object[])
        (r.split in ("train", "test") && r.t == length(rows)) || error("invalid split or step in $(r.episode)")
        if !isempty(rows)
            p = last(rows)
            (r.split == p.split && r.terrain == p.terrain && r.state == p.next_state &&
                r.previous_action == p.action) || error("broken transition chain in $(r.episode)")
        end
        for (x, n) in ((r.state,71), (r.next_state,71), (r.action,29), (r.previous_action,29), (r.contact,2))
            (length(x) == n && all(isfinite, x)) || error("invalid vector in $(r.episode)")
        end
        length(r.force) == 2 && all(v -> length(v) == 3 && all(isfinite, v), r.force) ||
            error("invalid contact force in $(r.episode)")
        push!(rows, r)
    end
    return [episodes[k] for k in sort!(collect(keys(episodes)))]
end

function walk_terrain(edges)
    # Extrude the measured X profile across Y. Both Y grid columns are identical.
    heights = zeros(Float32, 651, 2)
    for (i, xcm) in enumerate(-150:500), (edge, level) in edges
        xcm / 100 >= edge && (heights[i, :] .= level)
    end
    return TerrainFeatures(HeightMap(heights, (-1.5f0, 0f0), 0.01f0))
end

function stack(rows, field)
    return hcat((Float32.(getproperty(row, field)) for row in rows)...)
end

function step_inputs(kin, states, actions, previous, context)
    return vcat(invariant_robot_features(states), context.features, SuperMimic.processed_action(kin.task, actions),
        SuperMimic.processed_action(kin.task, previous), zeros(Float32, 9, size(states, 2)))
end

# Solve a standardized ridge regression with an unpenalized intercept.
function ridge(x, y; penalty=0.01)
    center = mean(Float64.(x); dims=2)
    scale = max.(std(Float64.(x); dims=2, corrected=false), 0.01)
    z = (x .- center) ./ scale
    coefficients = (Float64.(y) * z') / Symmetric(z * z' + size(x, 2) * penalty * I)
    w = coefficients ./ scale'
    return Float32.(w), vec(Float32.(mean(y; dims=2) - w * center))
end

function fit_world_model(kin, terrains, episodes; seed=546, width=96)
    batches = [(rows=batch, terrain=terrains[first(ep).terrain]) for ep in episodes if first(ep).split == "train"
        for batch in Iterators.partition(ep, 128)]
    isempty(batches) && error("missing training trajectories")
    data = map(batches) do batch
        rows = batch.rows
        state = stack(rows, :state)
        ctx = grounded_context(batch.terrain, kin, state)
        inputs = step_inputs(kin, state, stack(rows, :action), stack(rows, :previous_action), ctx)
        target = grounded_state_error(stack(rows, :next_state), state)
        contacts = stack(rows, :contact)
        fz = [Float32(row.force[foot][3]) for foot in 1:2, row in rows]
        return (; state, geometry=ctx.geometry, inputs, target, contacts, fz)
    end
    x = hcat((d.inputs for d in data)...)
    y = hcat((d.target for d in data)...)
    normalization = (; input_mean=vec(mean(x; dims=2)), input_std=max.(vec(std(x; dims=2, corrected=false)), 0.02f0),
        delta_mean=zeros(Float32, 70), delta_std=ones(Float32, 70))
    model, ps = setup_impulse_world_model(Xoshiro(seed), kin.joint_mask; hidden=(width,), normalization)
    hidden, _ = model.network.layers.layer_1((x .- model.input_mean) ./ model.input_std, ps.layer_1, model.state.layer_1)
    h, _ = model.network.layers.layer_2(hidden, ps.layer_2, model.state.layer_2)
    output = ps.layer_3
    contacts = hcat((d.contacts for d in data)...)
    fz = hcat((d.fz for d in data)...)
    gaps = hcat((d.geometry.gap for d in data)...)
    for foot in 1:2
        row = 71 + 7 * (foot - 1)
        logits = ifelse.(contacts[foot:foot, :] .> 0, 2f0, -2f0)
        w, b = ridge(h, logits)
        output.weight[row:row, :] .= w
        output.bias[row] = only(b)
        gate = 1f0 ./ (1f0 .+ exp.((gaps[foot:foot, :] .- 0.04f0) ./ 0.01f0))
        probability = gate ./ (1f0 .+ exp.(-clamp.(w*h .+ b, -20f0, 20f0)))
        scaled = clamp.(fz[foot:foot, :] ./ (100f0 .* max.(0.02f0, probability)), 0.02f0, 12f0)
        w, b = ridge(h, log.(expm1.(scaled)))
        output.weight[row+1:row+1, :] .= w
        output.bias[row+1] = only(b)
    end
    # Identify free motion and a constant generalized-force response jointly.
    forces = map(data) do d
        raw, _ = model.network((d.inputs .- model.input_mean) ./ model.input_std, ps, model.state)
        apply_contact_impulse(model, d.state, raw, d.geometry).generalized_force
    end
    design = vcat(h, hcat(forces...))
    w, b = ridge(design, y)
    output.weight[1:70, :] .= w[:, 1:width]
    output.bias[1:70] .= b
    output.bias[85:end] .= vec(permutedims(w[:, width+1:end]))
    return (; model, ps, normalization, width, seed)
end

function squared_error(predicted, truth)
    e = Float64.(grounded_state_error(predicted, truth))
    return (; root_position_m=sum(abs2, e[1:3,:]), root_rotation_rad=sum(abs2, e[4:6,:]),
        joint_rad=sum(abs2, e[13:41,:])/29)
end

function evaluate_windows(fit, kin, terrain, episodes; horizon=8)
    windows = [view(ep, t:t+horizon-1) for ep in episodes for t in 1:horizon:(length(ep)-horizon+1)]
    isempty(windows) && error("no complete held-out windows")
    function batch_errors(chunk)
        initial = stack(first.(chunk), :state)
        predicted = initial
        constant_velocity = initial
        zero_increment = zeros(Float32, SuperMimic.delta_dim(kin.task), length(chunk))
        one_step = nothing
        for i in 1:horizon
            rows = getindex.(chunk, i)
            a, prev = stack(rows, :action), stack(rows, :previous_action)
            result = grounded_step(fit.model, fit.ps, terrain, kin, predicted, a, prev, zeros(Float32, 9, length(rows)))
            predicted = result.state
            constant_velocity = SuperMimic.integrate_state(kin.task, constant_velocity, zero_increment)
            all(isfinite, predicted) || error("nonfinite prediction at horizon $i")
            i == 1 && (one_step = squared_error(predicted, stack(rows, :next_state)))
        end
        truth = stack(last.(chunk), :next_state)
        return (; one_step, eight_step=squared_error(predicted, truth), persistence=squared_error(initial, truth),
            constant_velocity=squared_error(constant_velocity, truth))
    end
    stats = map(batch_errors, collect(Iterators.partition(windows, 64)))
    metrics = Dict(String(k) => Dict(String(m) => sqrt(sum(getproperty(getproperty(s,k),m) for s in stats)/length(windows))
        for m in keys(getproperty(first(stats),k))) for k in keys(first(stats)))
    return (; episodes=length(episodes), windows=length(windows), rms=metrics)
end

function main(args)
    length(args) == 4 || error("Usage: evaluate_g1_tgi_rollout.jl G1.xml TRACE.jsonl REPORT.json MODEL.jls")
    xml, trace, report, checkpoint = args
    episodes = read_episodes(trace)
    metadata = JSON3.read(read(joinpath(dirname(trace), "summary.json"), String))
    digest(path) = open(io -> bytes2hex(sha256(io)), path)
    digest(xml) == metadata.xml_sha256 && digest(trace) == metadata.trace_sha256 ||
        error("robot or trajectory differs from the rollout summary")
    g1 = load_g1_kinematics(xml; dt=metadata.control_dt)
    g1.joint_names == metadata.joint_names || error("trace joint order differs from model")
    kin = g1.kinematics
    names = sort!(unique(String(first(ep).terrain) for ep in episodes))
    terrains = Dict(name => walk_terrain(metadata.terrain_profiles[name]) for name in names)
    fit = fit_world_model(kin, terrains, episodes)
    results = Dict(name => evaluate_windows(fit, kin, terrains[name],
        [ep for ep in episodes if first(ep).split == "test" && first(ep).terrain == name]) for name in names)
    info = (; fit="Fixed SiLU features, ridge-fitted contact and free-motion heads and constant generalized-force response",
        fit.width, fit.seed, ridge_penalty=0.01, horizon=8, dt_s=metadata.control_dt, xml_sha256=metadata.xml_sha256, trace_sha256=metadata.trace_sha256, evaluation="disjoint held-out episode windows, recorded actions, autoregressive states",
        train_episodes=[first(ep).episode for ep in episodes if first(ep).split == "train"],
        test_episodes=[first(ep).episode for ep in episodes if first(ep).split == "test"],
        train_transitions=sum(length(ep) for ep in episodes if first(ep).split == "train"), results)
    serialize(checkpoint, (; fit.ps, fit.normalization, fit.width, fit.seed, joint_mask=kin.joint_mask))
    open(io -> JSON3.pretty(io, info), report, "w")
    JSON3.pretty(stdout, info)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
