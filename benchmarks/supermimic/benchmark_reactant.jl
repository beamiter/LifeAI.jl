include(joinpath(@__DIR__, "reactant_core.jl"))
using JSON3
import SHA

function read_fixture(directory, manifest, key)
    spec = manifest[key]
    dimensions = Tuple(Int.(spec.julia_shape))
    path = joinpath(directory, spec.path)
    filesize(path) == prod(dimensions) * sizeof(Float32) ||
        error("Unexpected number of bytes in fixture $key")
    values = Vector{Float32}(undef, prod(dimensions))
    open(io -> read!(io, values), path)
    return reshape(values, dimensions)
end

function dynamics_forward(task, model, ps, st, state, action, scale, offset,
                          features=SM.state_features(task, state))
    sensor = features ./ 1.01f0
    command = (action .* scale .+ offset) ./ 1.01f0
    delta = first(Lux.apply(model, vcat(sensor, command), ps, st))
    return SM.integrate_state(task, state, delta)
end

function actor_forward(task, encoder, decoder, ep, es, dp, ds, state, references)
    # Match the benchmark's goal construction and default normalizers.
    sensor = SM.state_features(task, state) ./ 1.01f0
    goal = SM.actor_goal(task, state, references) ./ 1.01f0
    latent = tanh.(first(Lux.apply(encoder, goal, ep, es)))
    action = first(Lux.apply(decoder, vcat(latent, sensor), dp, ds))
    return clamp.(action, -10f0, 10f0)
end

function phase(name, f, inputs; warmups=5, samples=25)
    println("compiling ", name); flush(stdout)
    executable = nothing
    output = nothing
    elapsed = @elapsed executable = Reactant.with_config(;
        dot_general_precision=Reactant.PrecisionConfig.HIGHEST) do
        Reactant.compile(f, inputs; sync=true)
    end
    first_execution = @elapsed output = executable(inputs...)
    println("compiled ", name, " in ", elapsed, " s"); flush(stdout)
    for _ in 1:warmups
        executable(inputs...)
    end
    latency = Float64[]
    for _ in 1:samples
        started = time_ns()
        executable(inputs...)
        push!(latency, (time_ns() - started) / 1e6)
    end
    stats = (; compile_seconds=elapsed, first_execution_seconds=first_execution,
        median_ms=median(latency), p10_ms=quantile(latency, 0.1),
        p90_ms=quantile(latency, 0.9), samples_ms=latency, warmups)
    println(name, " ", JSON3.write(stats)); flush(stdout)
    return output, stats
end

flatten_grad(tree::NamedTuple) = reduce(vcat, map(flatten_grad, values(tree)))
flatten_grad(leaf::AbstractArray) = vec(Array(leaf))
flatten_grad(::Tuple{}) = Float32[]
function array_parity(actual, expected)
    truth = Array(expected)
    result = Array(actual)
    error = result .- truth
    relative_l2 = norm(error) / max(norm(truth), eps(Float32))
    return (; relative_l2, max_abs=maximum(abs, error))
end

function run(task_id, task_base, fixture, manifest, backend; phases=:all)
    rng = MersenneTwister(42)
    task = SM.representation_task(Symbol(task_id), task_base)
    states = read_fixture(fixture, manifest, task_id == "maxcoord" ? "maximal" : "generalized")
    actions = read_fixture(fixture, manifest, "actions")
    scale = read_fixture(fixture, manifest, "scale")
    offset = read_fixture(fixture, manifest, "offset")
    references = read_fixture(fixture, manifest, "references")
    @assert size(actions) == (29, 64, 7)
    x = states[:, :, 1]
    sensors = size(SM.state_features(task, x), 1)
    network = SM.mimic_mlp(sensors + 29, (256, 256, 256), SM.delta_dim(task))
    parameters, st = Lux.setup(rng, network)
    ps_xla, s_xla, a_xla, scale_xla, offset_xla, x_xla =
        map(Reactant.to_rarray, (parameters, states, actions, scale, offset, x))
    to_action = Reactant.to_rarray(actions[:, :, 1])
    output = Dict{String,Any}("representation"=>task_id, "bodies"=>task_id=="maxcoord" ? 30 : nothing)
    if phases == :all
        value, stats = phase("dynamics_forward", dynamics_forward,
            (task, network, ps_xla, st, x_xla, to_action, scale_xla, offset_xla))
        check = array_parity(value, dynamics_forward(task, network, parameters, st, x,
            actions[:, :, 1], scale, offset))
        @assert check.relative_l2 < 5f-5
        output["dynamics_forward"] = merge(stats, check)
    end
    (loss, grads), stats = phase("wm_loss_backward", reactant_wm_gradient,
        (task, network, ps_xla, st, s_xla, a_xla, scale_xla, offset_xla))
    reference = Zygote.withgradient(parameters) do p
        SM.dynamics_rollout_loss(task, states) do state, step, sensor
            @views dynamics_forward(task, network, p, st, state, actions[:, :, step],
                scale, offset, sensor)
        end
    end
    stable_loss = Float32(loss)
    flat_expected = flatten_grad(only(reference.grad))
    flat_actual = flatten_grad(grads)
    errors = array_parity(flat_actual, flat_expected)
    loss_absolute_error = abs(stable_loss - reference.val)
    @assert all(isfinite, flat_actual)
    @assert loss_absolute_error < 2f-4 && errors.relative_l2 < 5f-4
    output["wm_loss_backward"] = merge(stats, errors,
        (; loss=stable_loss, reference_loss=reference.val, loss_absolute_error,
        gradient_norm=norm(flat_actual), reference_gradient_norm=norm(flat_expected)))
    if phases == :all
        encoder = SM.mimic_mlp(size(SM.actor_goal(task, x, references), 1), (256, 128, 64), 32)
        decoder = SM.mimic_mlp(sensors + 32, (256, 128, 64), 29)
        ep, es = Lux.setup(rng, encoder)
        dp, ds = Lux.setup(rng, decoder)
        value, actor_stats = phase("actor_forward", actor_forward,
            (task, encoder, decoder, Reactant.to_rarray(ep), es, Reactant.to_rarray(dp), ds,
            x_xla, Reactant.to_rarray(references)))
        check = array_parity(value, actor_forward(task, encoder, decoder, ep, es, dp, ds, x, references))
        @assert check.relative_l2 < 5f-5
        output["actor_forward"] = merge(actor_stats, check)
    end
    return output
end

function main(args)
    length(args) in (6, 7) || error(
        "usage: benchmark_reactant.jl cpu|gpu gencoord|maxcoord|both FIXTURE G1_XML MUJOCO_LIBRARY OUTPUT [wm]")
    backend, chosen, fixture, xml, library, output = args[1:6]
    backend in ("cpu", "gpu") || error("Use cpu or gpu")
    chosen in ("gencoord", "maxcoord", "both") || error("Unknown representation $chosen")
    length(args) == 6 || args[7] == "wm" || error("Optional phase must be wm")
    BLAS.set_num_threads(1)
    Reactant.set_default_backend(backend)
    manifest = JSON3.read(read(joinpath(fixture, "fixture.json"), String))
    skeleton = SM.load_skeleton(xml; tracked_body_names=SM.G1_TRACKED_BODIES)
    env = SM.MuJoCoEnv(xml; library, dt=1f0/60, skeleton)
    tasks = chosen == "both" ? ("gencoord", "maxcoord") : (chosen,)
    source_dir = joinpath(dirname(pathof(LifeAI)), "supermimic")
    source_digest = bytes2hex(SHA.sha256(join(read.(joinpath.(source_dir,
        ("gencoord.jl", "maxcoord.jl", "training.jl", "models.jl")), String))))
    summary = Dict("reactant_version"=>string(pkgversion(Reactant)), "enzyme_version"=>string(pkgversion(Enzyme)),
        "backend"=>backend, "matmul_precision"=>"HIGHEST", "tf32_override"=>get(ENV,"NVIDIA_TF32_OVERRIDE",""),
        "source_sha256"=>source_digest, "batch"=>64, "world_model_steps"=>7, "dtype"=>"float32",
        "gelu"=>"tanh approximation from LifeAI", "tasks"=>Any[])
    try
        for task in tasks
            println("starting ", task, " on ", backend); flush(stdout)
            data = run(task, env.task, fixture, manifest, backend; phases=length(args)==7 ? :wm : :all)
            push!(summary["tasks"], data)
            open(io -> JSON3.write(io, summary), output, "w")
        end
    finally
        close(env)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
