#!/usr/bin/env julia
# Endpoint forecasts from measured G1 walking trajectories. The fitted world
# model is unchanged. Only recorded actions are supplied after the origin.
include("evaluate_g1_tgi_rollout.jl")

# Start after one measured transition. This supplies a real prior force for
# every origin, including the first window, without filling missing data.
function g1_contact_windows(episodes,horizon;stride=horizon)
    horizon isa Int && horizon > 0 || throw(ArgumentError("horizon must be a positive integer"))
    stride isa Int && 0 < stride <= horizon || throw(ArgumentError("invalid contact window stride"))
    windows = [(; previous=ep[i-1], steps=view(ep,i:i+horizon-1)) for ep in episodes
        for i in 2:stride:(length(ep)-horizon+1)]
    isempty(windows) && error("no complete contact forecast windows")
    return windows
end

function g1_contact_prior(train)
    all(ep -> first(ep).split=="train",train) && !isempty(train) || error("expected training data only")
    probability = [mean(Float64(r.contact[f]) for ep in train for r in ep) for f in 1:2]
    fz = [median(Float64[r.force[f][3] for ep in train for r in ep]) for f in 1:2]
    return (; probability,fz)
end

function g1_contact_forecasts(fit,kin,terrain,episodes,horizon,steps;stride=horizon)
    all(ep -> first(ep).split=="test",episodes) || error("expected held-out data only")
    issorted(steps) && allunique(steps) && last(steps) == horizon && first(steps) > 0 ||
        throw(ArgumentError("invalid endpoint schedule"))
    out = NamedTuple[]
    for chunk in Iterators.partition(g1_contact_windows(episodes,horizon;stride),64)
        initial = stack([first(w.steps) for w in chunk],:state)
        predicted = constant_velocity = initial
        zero_increment = zeros(Float32,SuperMimic.delta_dim(kin.task),length(chunk))
        conditioning = zeros(Float32,9,length(chunk))
        context = grounded_context(terrain,kin,initial)
        for i in 1:horizon
            rows = [w.steps[i] for w in chunk]
            result = grounded_step(fit.model,fit.ps,terrain,kin,predicted,stack(rows,:action),
                stack(rows,:previous_action),conditioning;context)
            gap = context.geometry.gap
            context = result.next_context
            predicted = result.state
            constant_velocity = SuperMimic.integrate_state(kin.task,constant_velocity,zero_increment)
            all(isfinite,predicted) && all(isfinite,result.forces) &&
                all(p -> 0 <= p <= 1,result.contact_probability) || error("nonfinite forecast at step $i")
            i in steps || continue
            truth = stack(rows,:next_state)
            for (b,w) in enumerate(chunk)
                row = rows[b]
                state_error(x) = (; root=sum(abs2,Float64.(x[1:3,b]).-truth[1:3,b]),
                    joints=sum(abs2,Float64.(x[8:36,b]).-truth[8:36,b])/29)
                push!(out,(; episode=String(row.episode),terrain=String(row.terrain),seed=Int(row.seed),
                    window=horizon, stride, origin=Int(first(w.steps).t), step=i, target=Int(row.t),
                    gap_m=Float64.(gap[:,b]),
                    labels=Bool.(collect(row.contact)), observed_fz=[Float64(row.force[f][3]) for f in 1:2],
                    probability=Float64.(result.contact_probability[:,b]), fz=Float64.(result.forces[3,:,b]),
                    last_contact=Bool.(collect(w.previous.contact)),
                    last_fz=[Float64(w.previous.force[f][3]) for f in 1:2],
                    state_endpoint=Float64.(predicted[[1:3;8:36],b]),
                    velocity_endpoint=Float64.(constant_velocity[[1:3;8:36],b]),
                    predicted_error=state_error(predicted), velocity_error=state_error(constant_velocity)))
            end
        end
    end
    return out
end

function g1_contact_scores(labels,truth,probability,fz)
    n = length(labels)
    n == length(truth) == length(probability) == length(fz) && n > 0 ||
        throw(DimensionMismatch("mismatched contact observations"))
    all(y -> y isa Bool,labels) && all(p -> 0 <= p <= 1,probability) &&
        all(isfinite,truth) && all(isfinite,fz) || throw(ArgumentError("invalid contact observation"))
    decisions = probability .>= 0.5
    tp = count(decisions .& labels)
    fp = count(decisions .& .!labels)
    fn = count(.!decisions .& labels)
    tn = n-tp-fp-fn
    errors = Float64.(fz) .- truth
    return (; brier=mean(abs2,Float64.(probability) .- labels), accuracy=(tp+tn)/n,
        tp,fp,fn,tn, force_mae_n=mean(abs,errors), force_bias_n=mean(errors),
        loaded_force_mae_n=any(labels) ? mean(abs,errors[labels]) : nothing)
end

function g1_contact_summary(rows,prior)
    isempty(rows) && throw(ArgumentError("no forecasts"))
    group(field) = reduce(vcat,[getproperty(r,field) for r in rows])
    labels = group(:labels)
    fz = group(:observed_fz)
    score(p,f) = g1_contact_scores(labels,fz,p,f)
    rms(field) = (; root_position_m=sqrt(mean(getproperty(r,field).root for r in rows)),
        joint_rad=sqrt(mean(getproperty(r,field).joints for r in rows)))
    return (; windows=length(rows), foot_observations=length(labels), contacts=count(labels),
        model=score(group(:probability),group(:fz)),
        hold=score(group(:last_contact),group(:last_fz)),
        train_only=score(repeat(prior.probability,length(rows)),repeat(prior.fz,length(rows))),
        model_state=rms(:predicted_error), velocity_state=rms(:velocity_error))
end

function evaluate_g1_contacts(xml,trace,report,forecasts;trainer=fit_world_model)
    any(ispath,(report,forecasts)) && error("choose new output paths")
    digest(path) = bytes2hex(open(sha256,path))
    metadata = JSON3.read(read(joinpath(dirname(trace),"summary.json")))
    digest(xml) == metadata.xml_sha256 && digest(trace) == metadata.trace_sha256 ||
        error("robot or trace hash mismatch")
    episodes = read_episodes(trace,G1ContactTransition)
    seeds = g1_check_contacts(episodes,metadata)
    train = filter(ep -> first(ep).split == "train",episodes)
    test = filter(ep -> first(ep).split == "test",episodes)
    g1 = load_g1_kinematics(xml;dt=metadata.control_dt)
    g1.joint_names == metadata.joint_names || error("joint order differs")
    kin = g1.kinematics
    names = sort!(unique(String(first(ep).terrain) for ep in test))
    terrain = Dict(name=>walk_terrain(metadata.terrain_profiles[name]) for name in names)
    prior = g1_contact_prior(train)
    fit = trainer(kin,terrain,train)
    println("Fitted ",length(train)," training episodes, testing ",length(test)," held-out episodes")
    flush(stdout)
    results = NamedTuple[]
    open(forecasts,"w") do io
        endpoints = (1,4,8,16,32)
        for (window,stride,steps) in ((1,1,(1,)),(8,8,(8,)),(32,32,endpoints),(32,1,endpoints))
            series = NamedTuple[]
            for name in names
                partition = filter(ep -> first(ep).terrain == name,test)
                append!(series,g1_contact_forecasts(fit,kin,terrain[name],partition,window,steps;stride))
            end
            for record in series
                JSON3.write(io,record)
                println(io)
            end
            for step in steps
                samples = filter(r -> r.step==step,series)
                combined = g1_contact_summary(samples,prior)
                by_terrain = Dict(name=>g1_contact_summary(filter(r -> r.terrain==name,samples),prior)
                    for name in names)
                push!(results,(;window,stride, step, duration_s=step*metadata.control_dt, combined, by_terrain))
                println("window=",window," stride=",stride," step=",step," ",JSON3.write(combined))
                flush(stdout)
            end
        end
    end
    info = (; schema="g1-tgi-heldout-contacts-v2", dt_s=metadata.control_dt,
        xml_sha256=metadata.xml_sha256, trace_sha256=metadata.trace_sha256,
        forecast_sha256=digest(forecasts), seeds,
        method=get(fit,:method,(;kind="measured transitions only")),
        fit=(; fit.seed, fit.width, ridge_penalty=0.01, train_episodes=length(train),
            train_transitions=sum(length,train), prior),
        test_episodes=length(test), test_transitions=sum(length,test),
        protocol="Start after one observed transition. Advance predicted states with recorded actions. Score both feet against post-step labels and world vertical forces. The 32-step panels share origins across horizons. Stride one overlaps, stride 32 is disjoint.",
        results)
    open(io -> JSON3.pretty(io,info),report,"w")
    return info
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==4 || error("Usage: evaluate_g1_tgi_contacts.jl G1.xml TRACE.jsonl REPORT.json FORECASTS.jsonl")
    evaluate_g1_contacts(ARGS...)
end
