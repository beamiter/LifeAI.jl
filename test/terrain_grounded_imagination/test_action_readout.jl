module G1ActionReadoutTests
using Test
include(joinpath(@__DIR__,"..","..","scripts","fit_g1_tgi_readout.jl"))

function sequence(seed,split;reverse_label=false)
    previous_action = zeros(29)
    previous_contact = [false,false]
    rows = NamedTuple[]
    for t in 0:9
        a = [cos(0.8*(t+seed)),sin(0.8*(t+seed)),zeros(27)...]
        contact = [reverse_label ⊻ (a[j]>0) for j in 1:2]
        force = [[0.,0.,contact[j] ? 60. : 0.] for j in 1:2]
        push!(rows,(; action=a,previous_action,contact,previous_contact,force,
            seed,split,t,episode="flat-$seed",terrain="flat",
            state=zeros(71),next_state=zeros(71)))
        previous_action = a
        previous_contact = contact
    end
    return rows
end

function write_source(dir,episodes)
    trace = joinpath(dir,"trajectory.jsonl")
    open(trace,"w") do io
        for ep in episodes, r in ep
            println(io,JSON3.write(r))
        end
    end
    manifest = [(; r.seed,r.split,r.episode,r.terrain,frames=length(ep)) for ep in episodes for r in (first(ep),)]
    write(joinpath(dir,"summary.json"),JSON3.write((; episodes=manifest,xml_sha256="fixture",
        checkpoint_sha256="walk",control_dt=0.02,joint_names=string.(1:29),trace_sha256=bytes2hex(open(sha256,trace)))))
    return trace
end

@testset "G1 causal action readout" begin
    train = [sequence(seed,"train") for seed in 0:2]
    rows = vcat(train...)
    heldout = sequence(3,"test")
    a = hcat((r.action for r in heldout)...)
    b = hcat((r.previous_action for r in heldout)...)
    @test g1_action_inputs(:previous,a,b)==b
    @test g1_action_inputs(:current,a,b)==a
    @test g1_action_inputs(:pair,a,b)==vcat(a,b)
    @test_throws DimensionMismatch g1_action_inputs(:pair,a[1:28,:],b)
    @test_throws ArgumentError g1_action_inputs(:unknown,a,b)
    @test_throws ArgumentError g1_action_inputs(:current,a,fill(Inf,size(b)))
    specs = g1_action_candidates()
    @test length(unique(specs))==28
    @test_throws ArgumentError g1_action_fit(merge(first(specs),(penalty=0.,)),rows)
    @test_throws ErrorException g1_action_fit(first(specs),heldout)
    @test_throws ErrorException g1_action_select(vcat(rows,heldout))
    @test_throws ErrorException g1_action_select(first(train))
    for spec in (first(specs),last(specs))
        model = g1_action_fit(spec,rows)
        pred = g1_action_predict(model,a,b)
        single = g1_action_predict(model,a[:,1:1],b[:,1:1])
        @test size(pred.probability)==size(pred.fz)==(2,10)
        @test all(p->0<=p<=1,pred.probability) && all(>=(0),pred.fz)
        @test single.probability≈pred.probability[:,1:1] atol=1e-10
        @test single.fz≈pred.fz[:,1:1] atol=1e-9
    end
    mktempdir() do dir
        trace = write_source(dir,[train;[heldout]])
        raw = read_episodes(trace)
        typed = read_episodes(trace,G1ContactTransition)
        @test eltype(first(typed)) === G1ContactTransition
        for field in fieldnames(G1ContactTransition)
            @test all(getfield(r,field)==getproperty(o,field) for (x,y) in zip(typed,raw)
                for (r,o) in zip(x,y))
        end
        row = JSON3.read(first(readlines(trace)))
        wrong = merge((;row...),(contact=[0,1],))
        @test_throws ErrorException G1ContactTransition(JSON3.read(JSON3.write(wrong)))
        fitted = joinpath(dir,"fitted")
        fit_g1_readout(trace,fitted)
        report = JSON3.read(read(joinpath(fitted,"fit.json")))
        @test report.identity.training_transitions==30
        @test report.choices[report.selected_index].eligible
        @test all(f->f.validation==9 && f.training==20 && f.validation_seed ∉ f.training_seeds,report.folds)
        file = joinpath(fitted,"readout.jls")
        function run(name;digest=report.checkpoint_sha256)
            output = joinpath(dir,name)
            predict_g1_readout(trace,file,digest,output)
            return readlines(joinpath(output,"predictions.jsonl"))
        end
        @test_throws ErrorException run("bad";digest=repeat("0",64))
        results = run("one")
        @test length(results)==9
        @test JSON3.read(first(results)).target==1
        @test_throws ErrorException run("one")
        write_source(dir,[train;[sequence(3,"test";reverse_label=true)]])
        @test run("relabelled")==results
        train[1] = sequence(0,"train";reverse_label=true)
        write_source(dir,[train;[heldout]])
        @test_throws ErrorException run("changed")
    end
end
end
