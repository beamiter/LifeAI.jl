using Test
using Zygote

@testset "Touchdown event cuts" begin
    rewards = [1.0 2.0 4.0; 10.0 20.0 40.0]
    termination = [0.0 0.25 0.0; 0.5 0.0 1.0]
    values = [5.0 6.0 7.0; 50.0 60.0 70.0]
    initial = [0.0 0.95; 0.0 0.0]
    contacts = cat([0.25 0.95; 0.0 0.0], [0.25 0.95; 0.8 0.0], [0.0 0.95; 0.8 0.0]; dims=3)
    unsupported = ones(size(contacts))

    gated = event_cut_lambda_returns(rewards, termination, values, initial, contacts, unsupported; gamma=0.5)
    @test gated.events == Bool[0 1 0; 0 0 0]
    @test gated.returns ≈ [3.125 4.25 7.5; 20.0 40.0 40.0]
    uncut = event_cut_lambda_returns(rewards, termination, values, initial, contacts, unsupported;
        gamma=0.5, pg_event=0.0)
    @test !any(uncut.events)
    @test uncut.returns ≈ [3.40625 4.8125 7.5; 20.0 40.0 40.0]
    equal_threshold = event_cut_lambda_returns(rewards, termination, values, initial, contacts, unsupported;
        gamma=0.5, pg_event=0.8)
    @test !any(equal_threshold.events)

    objective(r, d, v, c0, c, u) = sum(event_cut_lambda_returns(r, d, v, c0, c, u; gamma=0.5).returns[:, 1])
    gr, gd, gv, g0, gc, gu = gradient(objective, rewards, termination, values, initial, contacts, unsupported)
    @test gr == [1.0 0.5 0.0; 1.0 0.25 0.125]
    @test gv == [0.0 0.1875 0.0; 0.0 0.0 0.0]
    @test gd ≈ [-2.125 -1.5 0.0; -20.0 -5.0 -4.375]
    @test g0 === gc === gu === nothing

    targets = critic_lambda_targets(rewards, termination, values; gamma=0.5, lambda=0.5)
    @test targets ≈ [3.3828125 4.53125 7.5; 21.875 45.0 40.0]
    @test only(gradient(v -> sum(critic_lambda_targets(rewards, termination, v)), values)) === nothing

    single = event_cut_lambda_returns(rewards[:, 1:1], termination[:, 1:1], values[:, 1:1],
        initial, contacts[:, :, 1:1], unsupported[:, :, 1:1]; gamma=0.5)
    @test single.returns ≈ reshape([3.5, 22.5], 2, 1)
    @test_throws DimensionMismatch event_cut_lambda_returns(rewards, termination, values, initial,
        contacts[:, :, 1:2], unsupported)
end

@testset "Differentiable callback rollout" begin
    initial = fill(0.5, 1, 2)
    previous = fill(0.1, 1, 2)
    contact = zeros(2, 2)
    policy(p) = (s, a, _) -> p .* s .+ 0.1 .* a
    function transition(s, a, previous_action, t)
        state = s .+ a .- 0.06 .* previous_action
        contact_probability = [0.2 (t == 2 ? 0.8 : 0.0); 0.0 0.0]
        return (; state, contact_probability, unsupported=ones(2, 2))
    end
    reward(result, a, previous_action, _) =
        (; reward=vec(result.state .- 0.2 .* (a .- previous_action) .^ 2), termination=vec(result.state ./ 10))
    critic(result, _) = vec(0.4 .* result.state)
    rollout(p) = imagine_rollout(policy(p), transition, reward, critic, initial, previous, contact;
        horizon=3, gamma=0.8)

    p = 0.2
    imagined = rollout(p)
    @test imagined.events == Bool[0 0 0; 0 1 0]
    @test imagined.steps[1].action ≈ fill(0.11, 1, 2)
    @test imagined.steps[1].result.state ≈ fill(0.604, 1, 2)
    @test imagined.steps[2].action ≈ fill(0.1318, 1, 2)
    @test imagined.steps[2].result.state ≈ fill(0.7292, 1, 2)
    @test imagined.loss ≈ -sum(imagined.returns[:, 1]) / 2
    h = 1e-6
    derivative = only(gradient(p -> rollout(p).loss, p))
    @test derivative ≈ (rollout(p + h).loss - rollout(p - h).loss) / (2h) rtol=1e-7
    @test only(gradient(p -> sum(rollout(p).critic_targets), p)) === nothing

    default = imagine_rollout(policy(0.0), transition, reward, critic, initial, previous, contact)
    @test size(default.returns) == (2, 32)
    @test length(default.steps) == 32
    @test_throws ArgumentError imagine_rollout(policy(p), transition, reward, critic, initial, previous, contact;
        horizon=0)
end

@testset "Masked eight-step world-model regression" begin
    state = zeros(Float32, 1, 2)
    mask = trues(2, 8)
    mask[2, 4:end] .= false
    window = (; actions=ones(Float32, 1, 2, 8), previous_actions=zeros(Float32, 1, 2, 8),
        states=zeros(Float32, 1, 2, 8), contacts=zeros(Float32, 2, 2, 8),
        forces=zeros(Float32, 3, 2, 2, 8), mask)
    function transition(p)
        return (s, a, previous, _) -> (; state=s .+ p .* a .+ 0.5f0 .* previous,
            contact_logits=zeros(Float32, 2, 2), forces=fill(50f0, 3, 2, 2))
    end
    loss(p) = supervised_rollout_loss(transition(p), -, state, window; state_scale=2f0)

    result = loss(2f0)
    @test result.dynamics == 109f0
    @test result.contact ≈ 5.5f0 * log(2f0)
    @test result.force == 5.5f0 * 3f0 * 0.5f0^2 / 2f0
    @test result.loss ≈ result.dynamics + 0.5f0 * (result.contact + result.force)
    @test result.loss isa Float32
    @test only(gradient(p -> loss(p).loss, 2f0)) ≈ 109f0

    sequence = merge(window, (; states=[zeros(Float32, 1, 2) for _ in 1:8]))
    @test supervised_rollout_loss(transition(2f0), -, state, sequence; state_scale=[2f0]) == result
    @test_throws DimensionMismatch supervised_rollout_loss(transition(2f0), -, state,
        merge(window, (; forces=zeros(Float32, 3, 2, 2, 7))))
end
