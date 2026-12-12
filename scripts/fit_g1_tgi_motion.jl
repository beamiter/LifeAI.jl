#!/usr/bin/env julia
# Fit motion heads on a mix of measured states and detached open-loop states.
# The six held-out episodes never enter fitting or hyperparameter selection.
include("evaluate_g1_tgi_contacts.jl")

function g1_motion_features(fit,kin,terrain,state,rows)
    model,ps = fit.model,fit.ps
    context = grounded_context(terrain,kin,state)
    x = step_inputs(kin,state,stack(rows,:action),stack(rows,:previous_action),context)
    hidden, _ = model.network.layers.layer_1((x .- model.input_mean) ./ model.input_std,
        ps.layer_1,model.state.layer_1)
    h, _ = model.network.layers.layer_2(hidden,ps.layer_2,model.state.layer_2)
    raw, _ = model.network.layers.layer_3(h,ps.layer_3,model.state.layer_3)
    next = apply_contact_impulse(model,state,raw,context.geometry)
    return (; x=vcat(h,next.generalized_force),next=next.state)
end

function g1_motion_data(fit,kin,terrain,episodes)
    all(ep -> first(ep).split == "train",episodes) || error("motion fitting requires training episodes")
    clean = NamedTuple[]
    rolled = NamedTuple[]
    for name in sort!(collect(keys(terrain)))
        subset = filter(ep -> first(ep).terrain == name,episodes)
        for ep in subset, rows in Iterators.partition(ep,128)
            state = stack(rows,:state)
            data = g1_motion_features(fit,kin,terrain[name],state,rows)
            push!(clean,(; data.x, increment=grounded_state_error(stack(rows,:next_state),state)))
        end
        # Avoid training on the model's first step twice. The augmentation
        # bank contains only drifted inputs, evaluated with their own geometry.
        windows = g1_contact_windows(subset,32;stride=8)
        for chunk in Iterators.partition(windows,64)
            predicted = stack([first(w.steps) for w in chunk],:state)
            for i in 1:32
                rows = [w.steps[i] for w in chunk]
                data = g1_motion_features(fit,kin,terrain[name],predicted,rows)
                if i > 1
                    next = stack(rows,:next_state)
                    push!(rolled,(; data.x, increment=grounded_state_error(next,stack(rows,:state)),
                        recovery=grounded_state_error(next,predicted)))
                end
                predicted = data.next
            end
        end
    end
    join_features(data,field) = hcat((getproperty(item,field) for item in data)...)
    return (; clean_x=join_features(clean,:x), clean_y=join_features(clean,:increment), rolled_x=join_features(rolled,:x),
        increment=join_features(rolled,:increment), recovery=join_features(rolled,:recovery))
end

# Sample weights give the entire bank of drifted states a fixed mass,
# independent of the number of overlapping windows generated per episode.
function g1_refit_motion(fit,data,mass,recovery)
    0 <= mass < 1 && 0 <= recovery <= 1 || throw(ArgumentError("invalid motion weights"))
    mass == 0 && return fit
    n,m = size(data.clean_x,2),size(data.rolled_x,2)
    x = Float64.(hcat(data.clean_x,data.rolled_x))
    y = hcat(Float64.(data.clean_y),
        (1-recovery).*Float64.(data.increment) .+ recovery.*Float64.(data.recovery))
    weights = vcat(fill((1-mass)/n,n),fill(mass/m,m))
    center = x*weights
    centered = x .- center
    scale = max.(sqrt.((centered.^2)*weights),0.01)
    z = centered ./ scale
    moment = z .* weights'
    coefficient = ((y * moment') / Symmetric(z * moment' + 0.01I)) ./ scale'
    intercept = y*weights - coefficient*center
    all(isfinite,coefficient) && all(isfinite,intercept) || error("unstable fit")
    # The contact, normal force, tangent and torque outputs stay frozen.
    ps = deepcopy(fit.ps)
    out = ps.layer_3
    out.weight[1:70,:] .= coefficient[:,1:fit.width]
    out.bias[1:70] .= intercept
    out.bias[85:end] .= vec(permutedims(coefficient[:,fit.width+1:end]))
    out.weight[71:end,:] == fit.ps.layer_3.weight[71:end,:] &&
        out.bias[71:84] == fit.ps.layer_3.bias[71:84] || error("wrench heads changed")
    return merge(fit,(;ps))
end

const G1_VALIDATION_STEPS = (1,8,32)
function g1_validation_errors(fit,kin,terrains,validation)
    all(ep -> first(ep).split == "train",validation) || error("validation cannot use test episodes")
    sums = zeros(Float64,4,length(G1_VALIDATION_STEPS))
    count = 0
    for name in sort!(collect(keys(terrains)))
        subset = filter(ep -> first(ep).terrain == name,validation)
        for chunk in Iterators.partition(g1_contact_windows(subset,32;stride=4),64)
            count += length(chunk)
            state = stack([first(w.steps) for w in chunk],:state)
            ctx = grounded_context(terrains[name],kin,state)
            for i in 1:32
                rows = [w.steps[i] for w in chunk]
                result = grounded_step(fit.model,fit.ps,terrains[name],kin,state,
                    stack(rows,:action),stack(rows,:previous_action),zeros(Float32,9,length(rows));context=ctx)
                state,ctx = result.state,result.next_context
                j = findfirst(==(i),G1_VALIDATION_STEPS)
                j === nothing && continue
                err = squared_error(state,stack(rows,:next_state))
                sums[1,j] += err.root_position_m
                sums[2,j] += err.joint_rad
                for b in eachindex(rows),foot in 1:2
                    sums[3,j] += (Float64(result.contact_probability[foot,b])-rows[b].contact[foot])^2/2
                    sums[4,j] += abs(Float64(result.forces[3,foot,b])-rows[b].force[foot][3])/2
                end
            end
        end
    end
    return (; sums,count)
end

function g1_select_motion(kin,terrains,train)
    all(ep -> first(ep).split == "train",train) && !isempty(train) ||
        error("motion selection accepts training episodes only")
    seeds = sort!(unique(Int(first(ep).seed) for ep in train))
    length(seeds) >= 2 || throw(ArgumentError("at least two training seeds required"))
    candidates = [(mass=0.0,recovery=0.0)]
    for mass in (0.005,0.01,0.025,0.05,0.10,0.20,0.50), recovery in (0.125,0.25,0.50)
        push!(candidates,(; mass,recovery))
    end
    totals = [zeros(Float64,4,length(G1_VALIDATION_STEPS)) for _ in candidates]
    count = 0
    folds = NamedTuple[]
    for seed in seeds
        training = filter(ep -> first(ep).seed != seed,train)
        validation = filter(ep -> first(ep).seed == seed,train)
        fit = fit_world_model(kin,terrains,training)
        data = g1_motion_data(fit,kin,terrains,training)
        n = 0
        for (k,c) in enumerate(candidates)
            candidate = g1_refit_motion(fit,data,c.mass,c.recovery)
            score = g1_validation_errors(candidate,kin,terrains,validation)
            all(isfinite,score.sums) || error("nonfinite validation score")
            totals[k] .+= score.sums
            k == 1 && (n = score.count)
            n == score.count || error("validation coverage mismatch")
        end
        count += n
        fold = (; validation_seed=seed, training_seeds=filter(!=(seed),seeds),
            training_episodes=length(training),validation_episodes=length(validation),windows=n)
        push!(folds,fold)
        println("Fold ",JSON3.write(fold));flush(stdout)
    end
    function normalize(values)
        scores = values./count
        scores[1:2,:] .= sqrt.(scores[1:2,:])
        return scores
    end
    reference = normalize(first(totals))
    choices = map(eachindex(candidates)) do i
        scores = normalize(totals[i])
        ratio = max.(scores,1e-12)./max.(reference,1e-12)
        eligible = maximum(ratio[1:2,1]) <= 1.05
        (; candidates[i]..., eligible, geometric_ratio=exp(mean(log.(ratio))),
            root_rms_m=vec(scores[1,:]), joint_rms_rad=vec(scores[2,:]),
            brier=vec(scores[3,:]), force_mae_n=vec(scores[4,:]))
    end
    selected = argmin(c -> c.eligible ? c.geometric_ratio : Inf,choices)
    println("Selected ",JSON3.write(selected)); flush(stdout)
    baseline = fit_world_model(kin,terrains,train)
    data = g1_motion_data(baseline,kin,terrains,train)
    fitted = g1_refit_motion(baseline,data,selected.mass,selected.recovery)
    method = (; kind="detached rollouts, frozen contact and force outputs",
        rule="Minimize geometric mean of validation error ratios to the baseline across 4 metrics at 3 endpoints. Require one-step validation position and joint RMS at most 1.05 times baseline.",
        steps=G1_VALIDATION_STEPS, rollout_length=32, fitting_stride=8,validation_stride=4,
        clean_samples=size(data.clean_x,2),rollout_samples=size(data.rolled_x,2),
        validation_windows=count,folds,choices,selected)
    return merge(fitted,(;method))
end

function evaluate_g1_motion(xml,trace,report,forecasts,checkpoint)
    ispath(checkpoint) && error("choose a new checkpoint path")
    function train_motion(kin,terrains,train)
        fit = g1_select_motion(kin,terrains,train)
        serialize(checkpoint,(; fit.ps,fit.normalization,fit.width,fit.seed,fit.method,joint_mask=kin.joint_mask))
        return fit
    end
    return evaluate_g1_contacts(xml,trace,report,forecasts;trainer=train_motion)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==5 || error("Usage: fit_g1_tgi_motion.jl G1.xml TRACE.jsonl REPORT.json FORECASTS.jsonl MODEL.jls")
    evaluate_g1_motion(ARGS...)
end
