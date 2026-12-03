function _check_return_shapes(rewards, terminations, next_values)
    size(rewards) == size(terminations) == size(next_values) ||
        throw(DimensionMismatch("rewards, terminations and next values must have the same batch × time shape"))
    isempty(rewards) && throw(ArgumentError("returns require at least one trajectory and one step"))
    return nothing
end

function _backward_returns(blend, rewards, terminations, next_values, gamma)
    horizon = size(rewards, 2)
    @views total = rewards[:, horizon] .+ gamma .* (1 .- terminations[:, horizon]) .* next_values[:, horizon]
    totals = Zygote.Buffer(Vector{typeof(total)}(undef, horizon))
    totals[horizon] = total
    for t in (horizon - 1):-1:1
        @views bootstrap = blend(t, next_values[:, t], total)
        @views total = rewards[:, t] .+ gamma .* (1 .- terminations[:, t]) .* bootstrap
        totals[t] = total
    end
    return hcat(copy(totals)...)
end

"""
    event_cut_lambda_returns(rewards, terminations, next_values, initial_contacts, contacts, unsupported;
                             gamma=0.99f0, pg_event=0.3f0)

Compute imagined actor returns with the official touchdown rule. Rewards, soft
termination probabilities and next-state critic values have shape `batch × time`.
Contact probabilities and unsupported sole fractions have shape `2 × batch × time`.
Supply the start-state contacts as `2 × batch` and select the first unsupported
channel from terrain features, which estimates the unsupported area of the sole.

At a step where either foot satisfies `current_contact * (1 - previous_contact) *
unsupported > pg_event`, the recurrence uses that step's next-state value. The
event mask is detached, so gradients on the selected branch reach the critic input,
reward and soft termination. A nonpositive `pg_event` disables cuts. The last step
always bootstraps from its next-state value. Return `(; returns, events)`, both
with shape `batch × time`.
"""
function event_cut_lambda_returns(rewards::AbstractMatrix, terminations::AbstractMatrix,
    next_values::AbstractMatrix, initial_contacts::AbstractMatrix, contacts::AbstractArray{<:Real,3},
    unsupported::AbstractArray{<:Real,3}; gamma::Real=0.99f0, pg_event::Real=0.3f0)
    _check_return_shapes(rewards, terminations, next_values)
    batch, horizon = size(rewards)
    size(initial_contacts) == (2, batch) && size(contacts) == size(unsupported) == (2, batch, horizon) ||
        throw(DimensionMismatch("touchdown events require two soles per trajectory and step"))

    events = Zygote.ignore() do
        if pg_event <= 0
            fill!(similar(rewards, Bool), false)
        else
            previous = cat(initial_contacts, view(contacts, :, :, 1:(horizon - 1)); dims=3)
            scores = contacts .* (1 .- previous) .* unsupported
            dropdims(maximum(scores; dims=1); dims=1) .> pg_event
        end
    end

    returns = _backward_returns(rewards, terminations, next_values, gamma) do t, value, total
        ifelse.(view(events, :, t), value, total)
    end
    return (; returns, events)
end

"""
    critic_lambda_targets(rewards, terminations, next_values; gamma=0.99f0, lambda=0.95f0)

Build detached critic regression targets, with one constant `lambda` for all
`batch × time` steps. `next_values[:, t]` evaluates the state after transition `t`.
The last target bootstraps from that state's value.
"""
function critic_lambda_targets(rewards::AbstractMatrix, terminations::AbstractMatrix, next_values::AbstractMatrix;
    gamma::Real=0.99f0, lambda::Real=0.95f0)
    _check_return_shapes(rewards, terminations, next_values)
    return Zygote.ignore() do
        _backward_returns(rewards, terminations, next_values, gamma) do _, value, total
            (1 - lambda) .* value .+ lambda .* total
        end
    end
end

function _imagination_step(policy, transition, reward, critic, state, previous_action, t)
    action = policy(state, previous_action, t)
    result = transition(state, action, previous_action, t)
    feedback = reward(result, action, previous_action, t)
    return (; result, action, feedback.reward, feedback.termination, next_value=critic(result, t))
end

"""
    imagine_rollout(policy, transition, reward, critic, state, previous_action, initial_contacts;
                    horizon=32, gamma=0.99f0, pg_event=0.3f0, lambda=0.95f0)

Run a differentiable autoregressive rollout from a batch of start states. The
callbacks are `policy(state, previous_action, t)`, `transition(state, action,
previous_action, t)`, `reward(transition_result, action, previous_action, t)` and
`critic(transition_result, t)`, with steps indexed from 1. `transition` returns
fields `state`, `contact_probability`, `unsupported`, plus any context used by the
next-state reward and value callbacks. Contact and unsupported fractions are
`2 × batch`. `reward` returns vector fields `reward` and `termination`, and `critic`
returns a vector of next-state values.

The return value contains the actor `loss`, `steps`, `returns`, `events` and
detached `critic_targets`. For an actor update, differentiate with respect to the
policy parameters and capture the fixed model and critic parameters in the callbacks.
The transitions and next-state values still propagate derivatives to the actor.
For frozen foothold predictions, detach the predictions inside the policy callback
before computing the differentiable terrain features.
"""
function imagine_rollout(policy, transition, reward, critic, state, previous_action, initial_contacts::AbstractMatrix;
    horizon::Int=32, gamma::Real=0.99f0, pg_event::Real=0.3f0, lambda::Real=0.95f0)
    horizon >= 1 || throw(ArgumentError("imagination horizon must be positive"))
    step = _imagination_step(policy, transition, reward, critic, state, previous_action, 1)
    trajectory = Zygote.Buffer(Vector{typeof(step)}(undef, horizon))
    trajectory[1] = step
    for t in 2:horizon
        step = _imagination_step(policy, transition, reward, critic, step.result.state, step.action, t)
        trajectory[t] = step
    end
    steps = copy(trajectory)
    rewards = hcat(map(step -> step.reward, steps)...)
    terminations = hcat(map(step -> step.termination, steps)...)
    next_values = hcat(map(step -> step.next_value, steps)...)
    contacts = cat(map(step -> step.result.contact_probability, steps)...; dims=3)
    unsupported = cat(map(step -> step.result.unsupported, steps)...; dims=3)
    returns, events = event_cut_lambda_returns(rewards, terminations, next_values, initial_contacts, contacts,
        unsupported; gamma, pg_event)
    critic_targets = critic_lambda_targets(rewards, terminations, next_values; gamma, lambda)
    loss = -mean(view(returns, :, 1))
    return (; loss, steps, returns, events, critic_targets)
end

_window_state(states::AbstractArray{<:Real,3}, t) = selectdim(states, 3, t)
_window_state(states, t) = states[t]
_window_length(states::AbstractArray{<:Real,3}) = size(states, 3)
_window_length(states) = length(states)

_smooth_l1(x) = abs(x) < 1 ? x * x / 2 : abs(x) - one(x) / 2

"""
    supervised_rollout_loss(transition, state_error, initial_state, window;
                            state_scale=1f0, contact_weight=0.5f0, force_weight=0.5f0, force_scale=100f0)

Train the world model on a replay window, normally eight transitions. The window
contains `actions` and `previous_actions` (`action × batch × time`), `states`
(target next states for each step, as a sequence or a `state × batch × time`
array), `contacts` (`2 × batch × time`), `forces` (`3 × 2 × batch × time`, in N),
and `mask` (`batch × time`). Supply the replay's first state as `initial_state`.

Call `transition(state, action, previous_action, t)` on the preceding prediction.
It returns fields `state`, `contact_logits` and `forces`. The `state_error` callback
maps a prediction and target to a `feature × batch` residual. Use `state_scale` for
the residual scales from the world model's running statistics and error floor.
The loss sums the masked, per-sample dynamics, binary contact and smooth L1 force
terms across steps and divides by batch size, matching the upstream objective.
"""
function supervised_rollout_loss(transition, state_error, initial_state, window;
    state_scale=1f0, contact_weight::Real=0.5f0, force_weight::Real=0.5f0, force_scale::Real=100f0)
    batch, horizon = size(window.mask)
    batch > 0 && horizon > 0 || throw(ArgumentError("replay window must contain trajectories and steps"))
    force_scale > 0 || throw(ArgumentError("force scale must be positive"))
    size(window.actions) == size(window.previous_actions) && size(window.actions)[2:end] == (batch, horizon) &&
        _window_length(window.states) == horizon && size(window.contacts) == (2, batch, horizon) &&
        size(window.forces) == (3, 2, batch, horizon) || throw(DimensionMismatch("inconsistent replay window shapes"))

    state = initial_state
    dynamics, contact, force = 0, 0, 0
    for t in 1:horizon
        result = transition(state, selectdim(window.actions, 3, t), selectdim(window.previous_actions, 3, t), t)
        state = result.state
        residual = state_error(state, _window_state(window.states, t)) ./ state_scale
        dyn_error = vec(mean(abs2, residual; dims=1))
        labels = selectdim(window.contacts, 3, t)
        x = result.contact_logits
        contact_error = vec(mean(NNlib.softplus.(x) .- x .* labels; dims=1))
        force_delta = (result.forces .- selectdim(window.forces, 4, t)) ./ force_scale
        force_error = vec(mean(sum(_smooth_l1.(force_delta); dims=1); dims=2))
        mask = view(window.mask, :, t)
        dynamics += sum(dyn_error .* mask)
        contact += sum(contact_error .* mask)
        force += sum(force_error .* mask)
    end
    dynamics /= batch
    contact /= batch
    force /= batch
    return (; loss=dynamics + contact_weight * contact + force_weight * force, dynamics, contact, force)
end
