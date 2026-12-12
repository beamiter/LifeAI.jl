# Shared trajectory and train/test validation for the G1 offline evaluations.
using JSON3

# A JSON3 object retains its input bytes and token tape. Keep only the
# fields used by contact forecasts, with concrete numeric arrays for the
# repeated batched lookups. Legacy callers can still request full rows.
struct G1ContactTransition
    episode::String
    split::String
    terrain::String
    seed::Int
    t::Int
    state::Vector{Float64}
    next_state::Vector{Float64}
    action::Vector{Float64}
    previous_action::Vector{Float64}
    contact::Vector{Bool}
    previous_contact::Vector{Bool}
    force::Vector{Vector{Float64}}
end

function G1ContactTransition(r::JSON3.Object)
    all(x->x isa Integer && !(x isa Bool),(r.seed,r.t)) || error("invalid seed or step")
    all(x->length(x)==2 && all(v->v isa Bool,x),(r.contact,r.previous_contact)) ||
        error("expected Boolean contact labels")
    return G1ContactTransition(r.episode,r.split,r.terrain,r.seed,r.t,r.state,r.next_state,
        r.action,r.previous_action,r.contact,r.previous_contact,[Vector{Float64}(v) for v in r.force])
end

read_episodes(path) = read_episodes(path, JSON3.Object)
function read_episodes(path,::Type{Record}) where Record
    episodes = Dict{String, Vector{Record}}()
    for line in eachline(path)
        r = JSON3.read(line)
        rows = get!(episodes, String(r.episode), Record[])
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
        push!(rows, Record === JSON3.Object ? r : Record(r))
    end
    return [episodes[k] for k in sort!(collect(keys(episodes)))]
end

function g1_check_contacts(episodes,metadata)
    info = Dict(String(e.episode)=>e for e in metadata.episodes)
    length(info) == length(metadata.episodes) == length(episodes) ||
        error("duplicate or missing episode metadata")
    seen = Set{String}()
    seeds = Dict("train"=>Set{Int}(),"test"=>Set{Int}())
    for ep in episodes
        isempty(ep) && error("empty trajectory")
        firstrow = first(ep)
        name = String(firstrow.episode)
        name in seen && error("duplicate trajectory $name")
        push!(seen,name)
        declared = info[name]
        declared.frames == length(ep) && declared.seed == firstrow.seed &&
            declared.split == firstrow.split && declared.terrain == firstrow.terrain ||
            error("episode metadata mismatch at $name")
        push!(seeds[firstrow.split],Int(firstrow.seed))
        for (i,r) in enumerate(ep)
            r.episode == name && r.seed == firstrow.seed && r.t == i-1 &&
                r.terrain == firstrow.terrain && r.split == firstrow.split ||
                error("trajectory identity changed at $name step $i")
            length(r.previous_contact) == length(r.contact) == length(r.force) == 2 ||
                error("invalid contact geometry")
            for foot in 1:2
                r.previous_contact[foot] isa Bool && r.contact[foot] isa Bool ||
                    error("expected Boolean contact labels")
                i == 1 || r.previous_contact[foot] == ep[i-1].contact[foot] ||
                    error("broken contact chain at $name step $i")
                r.contact[foot] == (sqrt(sum(abs2,r.force[foot])) > 1.0) ||
                    error("contact and force disagree at $name step $i")
            end
        end
    end
    !isempty(seeds["train"]) && !isempty(seeds["test"]) && isdisjoint(seeds["train"],seeds["test"]) ||
        error("training and test seeds must be disjoint and nonempty")
    return (train=sort!(collect(seeds["train"])), test=sort!(collect(seeds["test"])))
end
