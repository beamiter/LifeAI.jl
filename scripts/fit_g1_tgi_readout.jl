#!/usr/bin/env julia
# Offline contact/force readout for recorded feedback actions. The world
# model and the state transition are untouched. Fit and evaluation are
# separate commands so the same readout can be frozen before new walks.
using LinearAlgebra, Serialization, SHA, Statistics
include("g1_tgi_episodes.jl")

function g1_action_inputs(mode,action,previous)
    size(action)==size(previous) && size(action,1)==29 && size(action,2)>0 ||
        throw(DimensionMismatch("expected two 29-by-batch action matrices"))
    all(isfinite,action) && all(isfinite,previous) || throw(ArgumentError("nonfinite action"))
    a,b = Float64.(action),Float64.(previous)
    mode == :previous && return b
    mode == :current && return a
    mode == :pair && return vcat(a,b)
    d = a .- b
    mode == :change && return vcat(a,b,d)
    mode == :absolute && return vcat(a,b,d,abs.(d))
    mode == :quadratic && return vcat(a,b,d,d.^2,a.^2,a.*d)
    mode == :combined && return vcat(a,b,d,abs.(d),abs.(a),a.^2,d.^2,a.*d)
    throw(ArgumentError("unknown action features $mode"))
end

function g1_action_candidates()
    # The first candidate reproduces the original two-action ridge control.
    candidates = [(mode=m, gamma=0., penalty=0.01) for m in (:pair,:previous,:current)]
    for m in (:pair,:change,:absolute,:quadratic,:combined), p in (0.0001,0.001,0.01,0.1)
        (m==:pair && p==0.01) || push!(candidates,(mode=m,gamma=0.,penalty=p))
    end
    for g in (0.5,2.), p in (1e-6,1e-5,1e-4)
        push!(candidates,(mode=:change,gamma=g,penalty=p))
    end
    return candidates
end

# Columns are standardized feature vectors. A nonzero gamma selects a
# Gaussian kernel on mean squared feature distance. Use the same global
# target mean as the linear reference, fitted separately inside each fold.
function g1_action_kernel(x,y,gamma)
    d = x'*y
    norms = sum(abs2,x;dims=1)'
    other = sum(abs2,y;dims=1)
    scale = -gamma/size(x,1)
    @. d = exp(scale*max(0.,norms+other-2*d))
    return d
end

function g1_action_fit(spec,rows)
    all(r->r.split=="train",rows) && !isempty(rows) || error("expected training rows only")
    isfinite(spec.penalty) && spec.penalty>0 && isfinite(spec.gamma) && spec.gamma>=0 ||
        throw(ArgumentError("invalid readout specification"))
    x = g1_action_inputs(spec.mode,hcat((r.action for r in rows)...),
        hcat((r.previous_action for r in rows)...))
    y = [Float64(j<=2 ? r.contact[j] : r.force[j-2][3]) for j in 1:4, r in rows]
    all(isfinite,y) || error("invalid training labels")
    center = mean(x;dims=2)
    scale = max.(std(x;dims=2,corrected=false),0.01)
    z = (x .- center) ./ scale
    intercept = mean(y;dims=2)
    dual = spec.gamma>0
    gram = dual ? g1_action_kernel(z,z,spec.gamma) : z*z'
    gram[diagind(gram)] .+= spec.penalty*length(rows)
    rhs = dual ? Matrix((y .- intercept)') : z*(y .- intercept)'
    weights = cholesky!(Symmetric(gram)) \ rhs
    all(isfinite,weights) || error("nonfinite readout weights")
    return (; spec,center,scale,intercept,weights,anchors=dual ? z : nothing)
end

function g1_action_predict(model,action::AbstractMatrix,previous::AbstractMatrix)
    z = (g1_action_inputs(model.spec.mode,action,previous) .- model.center) ./ model.scale
    design = isnothing(model.anchors) ? z : g1_action_kernel(model.anchors,z,model.spec.gamma)
    raw = model.weights'*design .+ model.intercept
    all(isfinite,raw) || error("nonfinite readout")
    return (; probability=clamp.(raw[1:2,:],0.,1.), fz=max.(raw[3:4,:],0.))
end

function g1_action_batch(model,rows)
    return g1_action_predict(model,hcat((r.action for r in rows)...),
        hcat((r.previous_action for r in rows)...))
end

function g1_action_select(rows)
    all(r->r.split=="train",rows) || error("held-out rows cannot enter model selection")
    seeds = sort!(unique(Int(r.seed) for r in rows))
    length(seeds)>=2 || error("at least two training seeds required")
    specs = g1_action_candidates()
    losses = zeros(Float64,2,length(specs))
    folds = NamedTuple[]
    for seed in seeds
        training = filter(r->r.seed!=seed,rows)
        # Evaluation always starts after one recorded transition.
        validation = filter(r->r.seed==seed && r.t>0,rows)
        isempty(validation) && error("no validation transitions for seed $seed")
        for (k,spec) in pairs(specs)
            model = g1_action_fit(spec,training)
            for batch in Iterators.partition(validation,256)
                prediction = g1_action_batch(model,batch)
                for (i,r) in enumerate(batch), f in 1:2
                    losses[1,k] += abs2(prediction.probability[f,i]-r.contact[f])
                    losses[2,k] += abs(prediction.fz[f,i]-r.force[f][3])
                end
            end
        end
        push!(folds,(; validation_seed=seed,training_seeds=filter(!=(seed),seeds),
            training=length(training),validation=length(validation)))
        println("Validated seed ",seed," on ",length(validation)," transitions");flush(stdout)
    end
    losses ./= 2*sum(f.validation for f in folds)
    all(isfinite,losses) || error("nonfinite cross-validation scores")
    ref = losses[:,1]
    choices = map(eachindex(specs)) do i
        ratio = max.(losses[:,i],1e-12)./max.(ref,1e-12)
        (; specs[i]..., brier=losses[1,i], force_mae_n=losses[2,i],
            eligible=all(losses[:,i] .<= ref), geometric_ratio=sqrt(prod(ratio)))
    end
    best = argmin(i -> choices[i].eligible ? choices[i].geometric_ratio : Inf, eachindex(choices))
    return (; folds,choices,selected=best,model=g1_action_fit(specs[best],rows))
end

function g1_readout_data(trace)
    metadata = JSON3.read(read(joinpath(dirname(trace),"summary.json")))
    bytes2hex(open(sha256,trace)) == metadata.trace_sha256 || error("trace hash mismatch")
    episodes = read_episodes(trace,G1ContactTransition)
    seeds = g1_check_contacts(episodes,metadata)
    train = [r for ep in episodes if first(ep).split=="train" for r in ep]
    # Bind the checkpoint to the exact original training lines, excluding
    # all test episodes. Regenerating the same train split is deterministic.
    ctx = SHA.SHA2_256_CTX()
    for line in eachline(trace;keep=true)
        JSON3.read(line).split=="train" && SHA.update!(ctx,codeunits(line))
    end
    identity = (; training_sha256=bytes2hex(SHA.digest!(ctx)),
        training_seeds=seeds.train,training_transitions=length(train),
        xml_sha256=String(metadata.xml_sha256),policy_sha256=String(metadata.checkpoint_sha256),
        control_dt=Float64(metadata.control_dt),joint_names=String.(collect(metadata.joint_names)))
    return (; episodes,train,identity,seeds,trace_sha256=String(metadata.trace_sha256))
end

function fit_g1_readout(trace,output)
    ispath(output) && error("choose a new fit directory")
    data = g1_readout_data(trace)
    selection = g1_action_select(data.train)
    mkdir(output)
    checkpoint = joinpath(output,"readout.jls")
    serialize(checkpoint,(; data.identity, selection.model))
    digest = bytes2hex(open(sha256,checkpoint))
    report = (; schema="g1-action-fit-v1",data.identity,checkpoint_sha256=digest,
        rule="Minimize geometric mean of Brier and Fz MAE ratios to the first candidate, with neither error increasing. Ties go to the first candidate.",
        selection.folds,selection.choices,selected_index=selection.selected)
    write(joinpath(output,"fit.json"),JSON3.write(report)*"\n")
    println("Selected ",JSON3.write(selection.choices[selection.selected]))
    println("SHA256 ",digest)
end

function predict_g1_readout(trace,checkpoint,expected_sha256,output)
    ispath(output) && error("choose a new prediction directory")
    # Only load a trusted, independently identified Julia checkpoint.
    payload = read(checkpoint)
    bytes2hex(sha256(payload)) == expected_sha256 || error("unexpected readout checkpoint")
    stored = deserialize(IOBuffer(payload))
    data = g1_readout_data(trace)
    stored.identity == data.identity || error("training data, robot or policy changed")
    mkdir(output)
    file = joinpath(output,"predictions.jsonl")
    count = 0
    open(file,"w") do io
        for episode in data.episodes
            first(episode).split=="test" || continue
            for batch in Iterators.partition(@view(episode[2:end]),256)
                pred = g1_action_batch(stored.model,batch)
                for (i,r) in enumerate(batch)
                    JSON3.write(io,(; episode=r.episode,target=r.t,
                        probability=pred.probability[:,i],fz=pred.fz[:,i]))
                    println(io)
                    count += 1
                end
            end
        end
    end
    count>0 || error("no test predictions")
    report = (; schema="g1-action-prediction-v1",data.identity,data.seeds,data.trace_sha256,
        checkpoint_sha256=expected_sha256,spec=stored.model.spec,transitions=count,
        predictions_sha256=bytes2hex(open(sha256,file)))
    write(joinpath(output,"report.json"),JSON3.write(report)*"\n")
    println("Predicted ",count," transitions")
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS)==3 && ARGS[1]=="fit"
        fit_g1_readout(ARGS[2:end]...)
    elseif length(ARGS)==5 && ARGS[1]=="predict"
        predict_g1_readout(ARGS[2:end]...)
    else
        error("Usage: fit_g1_tgi_readout.jl fit TRACE OUTPUT_DIR | predict TRACE TRUSTED_MODEL SHA256 OUTPUT_DIR")
    end
end
