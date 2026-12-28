# Does a newly observed obstacle invalidate all previously shortest routes?
# The policy sees local views and public dimensions only.
module GridWorldRouteObservations
using LifeAI, Random, JSON3

function trial(spec)
    env = GridWorldEnvironment(spec)
    e = GridWorldExplorer(observe_agent_environment(env); spec_sha256=spec.sha256, known_size=(8,8))
    moves = uncertain = blocked = longer = disconnected = 0
    p = gridworld_route_profile(e)
    while p.status === :ready
        f = plan_gridworld_detour(e)
        @assert f.lower_bound == p.lower_bound
        t = step_agent_environment!(env, f.action)
        @assert t.accepted
        update_gridworld_explorer!(e, t)
        q = gridworld_route_profile(e)
        @assert q.status !== :exhausted && q.status !== :search_limit
        # Count moves, not cells. A single view can expose multiple walls.
        pending = any(c -> !c.known, p.mandatory)
        hit = any(c -> !c.known && !get(e.passable, c.position, true), p.mandatory)
        lost = q.status === :unreachable
        raised = !lost && q.lower_bound > p.lower_bound - 1
        @assert lost || q.lower_bound >= p.lower_bound - 1
        @assert !hit || (lost || raised)
        moves += 1
        uncertain += pending
        blocked += hit
        longer += raised
        disconnected += lost
        p = q
    end
    return (; success=p.status === :succeeded, moves, uncertain, blocked, longer, disconnected)
end

function layouts(rng, rate, count)
    return [[(x,y) for y in 1:8 for x in 1:8 if (x,y) ∉ ((1,1),(8,8)) && rand(rng) < rate]
            for _ in 1:count]
end

function sweep(; count=1000, seed=2320818)
    rng = Xoshiro(seed)
    for rate in (0.1, 0.25, 0.4)
        rows = map(layouts(rng, rate, count)) do walls
            trial(GridWorldSpec(; id="profile", width=8, height=8, start=(1,1), goal=(8,8),
                                walls, max_actions=18))
        end
        fields = keys(first(rows))
        totals = NamedTuple{fields}(Tuple(sum(r[k] for r in rows) for k in fields))
        println(JSON3.write((; seed, rate, count, totals...)))
        flush(stdout)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldRouteObservations.sweep()
end
