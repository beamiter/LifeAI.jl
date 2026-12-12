module G1ContactProtocolTests

using Test
include(joinpath(@__DIR__,"..","..","scripts","fit_g1_tgi_motion.jl"))

function episode(seed, split)
    rows = NamedTuple[]
    for i in 0:8
        contact = [iseven(i),isodd(i)]
        previous = isempty(rows) ? [false,false] : last(rows).contact
        push!(rows,(; episode="flat-$seed", seed, split, terrain="flat", t=i,
            previous_contact=previous,contact,force=[[0.,0.,active ? 10. : 0.] for active in contact]))
    end
    return rows
end

function declarations(episodes)
    return (; episodes=[(; r.episode, r.seed, r.split, r.terrain, frames=length(ep))
        for ep in episodes for r in (first(ep),)])
end

@testset "G1 contact protocol and held-out windows" begin
    train, test = episode(0,"train"),episode(4,"test")
    episodes = [train,test]
    metadata = declarations(episodes)
    @test g1_check_contacts(episodes,metadata) == (train=[0],test=[4])
    @test g1_contact_prior([train]).probability == [5/9,4/9]
    @test_throws ErrorException g1_contact_prior(episodes)
    @test_throws ErrorException g1_select_motion(nothing,nothing,episodes)
    @test_throws ArgumentError g1_select_motion(nothing,nothing,[train])
    @test_throws ErrorException g1_check_contacts([train,train],metadata)
    leaked = [train,[merge(r,(seed=0,)) for r in test]]
    @test_throws ErrorException g1_check_contacts(leaked,declarations(leaked))
    broken = deepcopy(episodes)
    broken[2][3].previous_contact[1] = !broken[2][3].previous_contact[1]
    @test_throws ErrorException g1_check_contacts(broken,metadata)
    broken = deepcopy(episodes)
    broken[2][3].force[1][3] = 1.0
    @test_throws ErrorException g1_check_contacts(broken,metadata)
    disjoint = g1_contact_windows([test],4)
    @test [w.previous.t for w in disjoint] == [0,4]
    @test [first(w.steps).t for w in disjoint] == [1,5]
    @test [last(w.steps).t for w in disjoint] == [4,8]
    rolling = g1_contact_windows([test],4;stride=1)
    @test length(rolling) == 5
    @test all(first(w.steps).t == w.previous.t+1 for w in rolling)
    @test_throws ArgumentError g1_contact_windows([test],0)
    @test_throws ArgumentError g1_contact_windows([test],4;stride=0)
    @test_throws ErrorException g1_contact_windows([test],9)
end

@testset "G1 proper scores and force errors" begin
    scores = g1_contact_scores([false,true,true,false],[0.,10.,20.,0.],
        [0.,0.5,0.25,0.75],[1.,9.,23.,2.])
    @test scores.brier == (0.25+0.75^2+0.75^2)/4
    @test scores.accuracy == 0.5
    @test (scores.tp,scores.fn,scores.fp,scores.tn) == (1,1,1,1)
    @test scores.force_mae_n == 1.75
    @test scores.force_bias_n == 1.25
    @test scores.loaded_force_mae_n == 2.0
    @test isnothing(g1_contact_scores([false],[0.],[0.],[1.]).loaded_force_mae_n)
    @test_throws ArgumentError g1_contact_scores([true],[0.],[NaN],[0.])
    @test_throws ArgumentError g1_contact_scores([true],[0.],[1.1],[0.])
    @test_throws DimensionMismatch g1_contact_scores([true],[0.],[],[0.])
end

@testset "G1 motion refit leaves the original model and wrench heads unchanged" begin
    rng = Xoshiro(2026121307)
    layer_3 = (; weight=randn(rng,Float32,2534,2),bias=randn(rng,Float32,2534))
    fit = (;width=2,ps=(;layer_3))
    original = deepcopy(fit)
    data = (;clean_x=randn(rng,Float32,37,17),clean_y=randn(rng,Float32,70,17),
        rolled_x=randn(rng,Float32,37,23),increment=randn(rng,Float32,70,23),
        recovery=randn(rng,Float32,70,23))
    @test g1_refit_motion(fit,data,0.0,0.0) === fit
    @test_throws ArgumentError g1_refit_motion(fit,data,1.0,0.25)
    @test_throws ArgumentError g1_refit_motion(fit,data,0.2,-0.25)
    updated = g1_refit_motion(fit,data,0.2,0.25)
    @test original == fit
    @test updated.ps.layer_3.weight[71:end,:] == layer_3.weight[71:end,:]
    @test updated.ps.layer_3.bias[71:84] == layer_3.bias[71:84]
    @test updated.ps.layer_3.weight[1:70,:] != layer_3.weight[1:70,:]
    @test updated.ps.layer_3.bias[85:end] != layer_3.bias[85:end]
end

@testset "G1 contact batches preserve field and column order" begin
    function sample(t)
        return G1ContactTransition("flat-0","train","flat",0,t,fill(t+1/3,71),
            fill(t+2/3,71),fill(t+1/5,29),fill(t-1/5,29),[isodd(t),iseven(t)],
            [iseven(t),isodd(t)],[zeros(3),zeros(3)])
    end
    rows = sample.(1:4)
    for subset in (rows,@view(rows[2:3])), key in (:state,:next_state,:action,:previous_action,:contact)
        expected = hcat((Float32.(getproperty(r,key)) for r in subset)...)
        @test reinterpret(UInt32,stack(subset,key)) == reinterpret(UInt32,expected)
    end
    pop!(rows[3].action)
    @test_throws DimensionMismatch stack(rows,:action)
end

end
