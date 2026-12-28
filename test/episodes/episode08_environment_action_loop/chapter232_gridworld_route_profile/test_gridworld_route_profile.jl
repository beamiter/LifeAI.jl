module Chapter232RouteProfile
using Test, LifeAI, JSON3
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "gridworld_route_profile.jl"))

function initial(spec; known_size=(spec.width, spec.height))
    env = GridWorldEnvironment(spec)
    e = GridWorldExplorer(observe_agent_environment(env); spec_sha256=spec.sha256, known_size)
    return env, e
end

@testset "Mandatory cells are conditional on what can be seen" begin
    spec = first(GridWorldProfiles.examples())
    env, e = initial(spec)
    before = copy(e.passable)
    p = gridworld_route_profile(e)
    @test p.status === :ready && p.routes == 1 && p.lower_bound == 6
    @test p.layers == [[(x,4)] for x in 1:7]
    @test [m.known for m in p.mandatory] == [true,false,false,false,false]
    @test e.passable == before && isempty(env.transitions)
    @test p.state_sha256 == e.observation.state_sha256 && p.remaining_actions == 10
    # No wall is observable at the start. A different hidden map must
    # yield the same layers, although the task fingerprints differ.
    clear = GridWorldSpec(; id="clear", width=7, height=7, start=(1,4), goal=(7,4), max_actions=10)
    @test gridworld_route_profile(last(initial(clear))).layers == p.layers
    empty!(p.layers[1])
    @test first(gridworld_route_profile(e).layers) == [(1,4)]
    for _ in 1:2
        update_gridworld_explorer!(e, step_agent_environment!(env, plan_gridworld_detour(e).action))
    end
    fork = gridworld_route_profile(e)
    @test fork.routes == 6 && fork.lower_bound == 6
    @test fork.layers[2] == [(3,3),(3,5)] && isempty(fork.mandatory)
    @test all(layer -> (4,4) ∉ layer, fork.layers)

    rows = map(GridWorldProfiles.describe, GridWorldProfiles.examples())
    @test last(rows[1].frames).status === :succeeded && last(rows[1].frames).routes == 1
    tight = last(rows[4].frames)
    @test tight.status === :insufficient_budget && tight.lower_bound == 6 && tight.routes == 6
    @test isnothing(tight.direction) && length(tight.layers) == 7
    isolated = only(rows[5].frames)
    @test isolated.status === :unreachable && isolated.routes == 0 && isempty(isolated.layers)
    io = IOBuffer()
    GridWorldProfiles.render(io, rows)
    html = String(take!(io))
    @test occursin("<!doctype html>", html) && !occursin("__PROFILE_DATA__", html)
    @test !occursin(r"sha256|walls", JSON3.write(rows))
    @test_throws ArgumentError GridWorldProfiles.main(["--unknown"]; io=devnull)
end

@testset "Large coordinates, saturation and skipped route searches" begin
    square(n) = GridWorldSpec(; id="open", width=n, height=n, start=(1,1), goal=(n,n), max_actions=90)
    _, large = initial(square(40))
    p = gridworld_route_profile(large)
    @test p.routes == typemax(Int) && isempty(p.mandatory)
    @test length.(p.layers) == [1:40;39:-1:1]
    # A forced first exit remains mandatory even with a saturated count.
    funnel = GridWorldSpec(; id="forced", width=40, height=40, start=(1,1), goal=(40,40),
                           max_actions=90, walls=[(1,2)])
    q = gridworld_route_profile(last(initial(funnel)))
    @test q.routes == typemax(Int) && only(q.mandatory) == (step=1, position=(2,1), known=true)
    @test_throws ArgumentError GridWorldProfiles.describe(square(257))
    _, huge = initial(square(257))
    x = gridworld_route_profile(huge)
    @test x.status === :search_limit && isnothing(x.routes) && isnothing(x.lower_bound)
    @test isempty(x.layers) && isempty(x.mandatory)
    _, at_limit = initial(square(256))
    @test gridworld_route_profile(at_limit).lower_bound == 510
    # A previous survey observed both blocked neighbors of the goal.
    at_limit.passable[(256,255)] = at_limit.passable[(255,256)] = false
    @test gridworld_route_profile(at_limit).status === :unreachable
    @test plan_gridworld_detour(at_limit).status === plan_gridworld_tradeoff(at_limit).status === :unreachable
    z = typemax(Int)
    spec = GridWorldSpec(; id="far", width=z, height=1, start=(z-2,1), goal=(z,1), max_actions=1)
    env, e = initial(spec; known_size=nothing)
    @test gridworld_route_profile(e).layers == [[(z-2,1)],[(z-1,1)],[(z,1)]]
    update_gridworld_explorer!(e, step_agent_environment!(env, AgentEnvironmentAction("move","east")))
    exhausted = gridworld_route_profile(e)
    @test exhausted.status === :exhausted && isnothing(exhausted.routes) && isempty(exhausted.layers)

    # A far observation enlarges the search bounds without changing the
    # best route to a close destination. Exercise both storage layouts.
    _, near = initial(square(3); known_size=nothing)
    old = (gridworld_route_profile(near), plan_gridworld_tradeoff(near))
    near.passable[(249,249)] = true
    @test old == (gridworld_route_profile(near), plan_gridworld_tradeoff(near))
end

# Independent, forward enumeration of simple paths on the public 3x3
# rectangle. Only previously observed obstacles are excluded.
function enumerate_paths(e)
    paths = [[e.position]]
    while !isempty(paths)
        solved = filter(path -> last(path) == e.goal, paths)
        isempty(solved) || return solved
        following = empty(paths)
        for path in paths, d in ((1,0),(-1,0),(0,1),(0,-1))
            pos = last(path) .+ d
            all(v -> 1 <= v <= 3, pos) && pos ∉ path && get(e.passable, pos, true) || continue
            push!(following, [path; [pos]])
        end
        paths = following
    end
    return paths
end

@testset "All 128 layouts matched against explicit shortest paths at every step" begin
    cells = [(x,y) for x in 1:3 for y in 1:3 if (x,y) ∉ ((1,1),(3,3))]
    for mask in 0:127
        walls = [cell for (i, cell) in enumerate(cells) if !iszero(mask & (1 << (i-1)))]
        spec = GridWorldSpec(; id="tiny", width=3, height=3, start=(1,1), goal=(3,3),
                             max_actions=10, walls)
        env, e = initial(spec)
        while true
            p = gridworld_route_profile(e)
            paths = enumerate_paths(e)
            layers = isempty(paths) ? [] :
                [sort!(unique([path[i] for path in paths])) for i in eachindex(first(paths))]
            required = [(step=i-1, position=only(layers[i]), known=haskey(e.passable,only(layers[i])))
                        for i in 2:length(layers)-1 if length(layers[i]) == 1]
            @test p.routes == length(paths) && p.layers == layers && p.mandatory == required
            f = plan_gridworld_detour(e)
            @test f.status == p.status && f.lower_bound == p.lower_bound
            f.status === :ready || break
            update_gridworld_explorer!(e, step_agent_environment!(env, f.action))
        end
    end
end
end
