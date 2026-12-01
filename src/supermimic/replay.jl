mutable struct ReplayBuffer
    capacity::Int
    state::Matrix{Float32}
    next_state::Matrix{Float32}
    action::Matrix{Float32}
    previous_action::Matrix{Float32}
    context::Matrix{Float32}
    clip::Vector{Int}
    frame::Vector{Int}
    done::BitVector
    predecessor::Vector{Int}
    successor::Vector{Int}
    stream::Vector{Int}
    last_by_stream::Dict{Int,Int}
    count::Int
    cursor::Int
    sequence_pools::Dict{Int,Vector{Int}}
    pool_positions::Dict{Int,Vector{Int}}
end

function ReplayBuffer(capacity::Integer, state_dim::Integer, action_dim::Integer,
                      context_dim::Integer=0)
    capacity > 0 && state_dim > 0 && action_dim > 0 && context_dim >= 0 ||
        throw(ArgumentError("replay dimensions must be positive, with nonnegative context_dim"))
    n = Int(capacity)
    return ReplayBuffer(n, zeros(Float32, state_dim, n), zeros(Float32, state_dim, n),
        zeros(Float32, action_dim, n), zeros(Float32, action_dim, n),
        zeros(Float32, context_dim, n), zeros(Int, n), zeros(Int, n), falses(n),
        zeros(Int, n), zeros(Int, n), zeros(Int, n), Dict{Int,Int}(), 0, 1,
        Dict{Int,Vector{Int}}(), Dict{Int,Vector{Int}}())
end

Base.length(buffer::ReplayBuffer) = buffer.count

function _sequence_available(buffer::ReplayBuffer, start::Int, steps::Int)
    slot = start
    for step in 1:steps
        slot == 0 && return false
        step == steps && return true
        buffer.done[slot] && return false
        slot = buffer.successor[slot]
    end
    return false
end

function _set_sequence_membership!(buffer::ReplayBuffer, steps::Int, slot::Int)
    pool = buffer.sequence_pools[steps]
    positions = buffer.pool_positions[steps]
    position = positions[slot]
    available = _sequence_available(buffer, slot, steps)
    if available && position == 0
        push!(pool, slot)
        positions[slot] = length(pool)
    elseif !available && position != 0
        moved = pop!(pool)
        if position <= length(pool)
            pool[position] = moved
            positions[moved] = position
        end
        positions[slot] = 0
    end
    return nothing
end

function _replay_vector(value::AbstractVector, dimension::Int, name::String)
    length(value) == dimension || throw(DimensionMismatch("$name must have $dimension entries"))
    converted = Float32.(value)
    all(isfinite, converted) || throw(ArgumentError("$name must contain finite Float32 values"))
    return converted
end

"""Record one transition, preserving temporal links independently for each stream.
`done` covers both terminal states and time limits. The supplied `next_state`
must be the transition's state before an environment reset.
"""
function record!(buffer::ReplayBuffer, state::AbstractVector, next_state::AbstractVector,
                 action::AbstractVector, previous_action::AbstractVector,
                 context::AbstractVector, clip::Int, frame::Int, done::Bool; stream::Int=1)
    values = (_replay_vector(state, size(buffer.state, 1), "state"),
        _replay_vector(next_state, size(buffer.state, 1), "next_state"),
        _replay_vector(action, size(buffer.action, 1), "action"),
        _replay_vector(previous_action, size(buffer.action, 1), "previous_action"),
        _replay_vector(context, size(buffer.context, 1), "context"))
    slot = buffer.cursor
    # Only starts whose chain reaches the replaced or appended slot can change.
    affected = Dict{Int,Vector{Int}}()
    for steps in keys(buffer.sequence_pools)
        ancestors = Int[slot]
        parent = buffer.predecessor[slot]
        for _ in 2:steps
            parent == 0 && break
            push!(ancestors, parent)
            parent = buffer.predecessor[parent]
        end
        affected[steps] = ancestors
    end
    parent = buffer.predecessor[slot]
    child = buffer.successor[slot]
    parent == 0 || (buffer.successor[parent] = 0)
    child == 0 || (buffer.predecessor[child] = 0)
    old_stream = buffer.stream[slot]
    if get(buffer.last_by_stream, old_stream, 0) == slot
        delete!(buffer.last_by_stream, old_stream)
    end
    buffer.predecessor[slot] = 0
    buffer.successor[slot] = 0
    previous = get(buffer.last_by_stream, stream, 0)
    if previous != 0 && !buffer.done[previous]
        buffer.successor[previous] = slot
        buffer.predecessor[slot] = previous
    end
    buffer.state[:, slot] = values[1]
    buffer.next_state[:, slot] = values[2]
    buffer.action[:, slot] = values[3]
    buffer.previous_action[:, slot] = values[4]
    buffer.context[:, slot] = values[5]
    buffer.clip[slot] = clip
    buffer.frame[slot] = frame
    buffer.done[slot] = done
    buffer.stream[slot] = stream
    buffer.last_by_stream[stream] = slot
    buffer.count = min(buffer.count + 1, buffer.capacity)
    buffer.cursor = mod1(slot + 1, buffer.capacity)
    for steps in keys(buffer.sequence_pools)
        ancestors = affected[steps]
        parent = buffer.predecessor[slot]
        for _ in 2:steps
            parent == 0 && break
            push!(ancestors, parent)
            parent = buffer.predecessor[parent]
        end
        for start in ancestors
            _set_sequence_membership!(buffer, steps, start)
        end
    end
    return buffer
end

function _replay_batch_size(batch::Integer)
    batch > 0 || throw(ArgumentError("batch must be positive"))
    return Int(batch)
end

function sample_starts(rng::AbstractRNG, buffer::ReplayBuffer, batch::Integer)
    count = _replay_batch_size(batch)
    isempty(buffer) && throw(ArgumentError("cannot sample an empty replay buffer"))
    indices = rand(rng, 1:buffer.count, count)
    return (; state=buffer.state[:, indices], previous_action=buffer.previous_action[:, indices],
        context=buffer.context[:, indices], clip=buffer.clip[indices], frame=buffer.frame[indices])
end

Base.isempty(buffer::ReplayBuffer) = iszero(buffer.count)

function sequence_pool(buffer::ReplayBuffer, horizon::Int)
    0 < horizon <= buffer.capacity ||
        throw(ArgumentError("sequence length must be between 1 and replay capacity"))
    if !haskey(buffer.sequence_pools, horizon)
        buffer.sequence_pools[horizon] = Int[]
        buffer.pool_positions[horizon] = zeros(Int, buffer.capacity)
        for slot in 1:buffer.count
            _set_sequence_membership!(buffer, horizon, slot)
        end
    end
    return buffer.sequence_pools[horizon]
end

function sample_sequences(rng::AbstractRNG, buffer::ReplayBuffer, steps::Integer, batch::Integer)
    horizon = Int(steps)
    count = _replay_batch_size(batch)
    pool = sequence_pool(buffer, horizon)
    isempty(pool) && throw(ArgumentError("no complete sequence of $horizon transitions is available"))
    starts = rand(rng, pool, count)
    states = Array{Float32}(undef, size(buffer.state, 1), count, horizon + 1)
    actions = Array{Float32}(undef, size(buffer.action, 1), count, horizon)
    context = Array{Float32}(undef, size(buffer.context, 1), count, horizon)
    for column in 1:count
        slot = starts[column]
        states[:, column, 1] = buffer.state[:, slot]
        for step in 1:horizon
            states[:, column, step + 1] = buffer.next_state[:, slot]
            actions[:, column, step] = buffer.action[:, slot]
            context[:, column, step] = buffer.context[:, slot]
            slot = buffer.successor[slot]
        end
    end
    return (; states, actions, context)
end
