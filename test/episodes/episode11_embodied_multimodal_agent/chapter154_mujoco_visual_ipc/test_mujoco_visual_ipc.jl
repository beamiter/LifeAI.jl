using JSON3
using LifeAI
using Test

const _MUJOCO_VISUAL_TEST_TASK = "mujoco-visual-test"

const _MUJOCO_VISUAL_TEST_WORKER = raw"""
using Base64
using JSON3
using SHA

mode, log_path, task = ARGS
step = 0
for line in eachline(stdin)
    request = JSON3.read(line)
    open(log_path, "a") do log
        println(log, line)
    end
    if request.op == "reset"
        global step = 0
        controls = [0.0, 0.0]
    elseif request.op == "step"
        controls = Float64.(request.controls)
        length(controls) == 2 || error("expected two controls")
        mode == "eof" && break
        mode == "timeout" && sleep(60)
        mode == "late" && sleep(2)
        global step += 1
    else
        error("unexpected request operation")
    end

    terminal = step >= 2
    pixels = UInt8[35step + 17(row - 1) + 5(col - 1) + channel
        for row in 1:2 for col in 1:3 for channel in 1:3]
    if request.op == "step" && mode == "frame"
        pop!(pixels)
    end
    sequence = Int(request.seq) + Int(request.op == "step" && mode == "seq")
    digest = bytes2hex(sha256(JSON3.write((; task, step, controls))))
    println(JSON3.write((; seq=sequence, version=1, task, step, terminal,
        success=terminal, state_sha256=digest, frame_base64=base64encode(pixels),
        width=3, height=2)))
    flush(stdout)
end
"""

function _with_mujoco_visual_test_worker(test, mode; timeout_seconds=10.0)
    mktempdir() do dir
        script = joinpath(dir, "worker.jl")
        log_path = joinpath(dir, "requests.jsonl")
        write(script, _MUJOCO_VISUAL_TEST_WORKER)
        project_dir = dirname(Base.active_project())
        cmd = Cmd(vcat(Base.julia_cmd().exec,
            ["--startup-file=no", "--project=$project_dir", script, mode, log_path,
                _MUJOCO_VISUAL_TEST_TASK]))
        env = MuJoCoVisualEnvironment(cmd; task_id=_MUJOCO_VISUAL_TEST_TASK, timeout_seconds)
        try
            test(env, log_path)
        finally
            close(env)
        end
    end
end

_mujoco_visual_test_requests(path) = JSON3.read.(readlines(path))
_mujoco_visual_test_rgb(step) = UInt8[35step + 17(row - 1) + 5(col - 1) + channel
    for row in 1:2, col in 1:3, channel in 1:3]

function _mujoco_visual_test_tool_call(joint1, joint2; key=nothing)
    args = key === nothing ? (; joint1, joint2) : (; joint1, joint2, idempotency_key=key)
    return "<tool_call>\n" * JSON3.write((; name="set_joint_targets", arguments=args)) * "\n</tool_call>"
end

@testset "MuJoCo visual worker protocol" begin
    @testset "RGB layout, safe dispatch, replay, interlock and reset" begin
        _with_mujoco_visual_test_worker("ok") do env, log_path
            interlock = Ref(false)
            adapter = SafeEnvironmentAdapter(env; adapter_id="mujoco-test-safe",
                external_interlock=() -> interlock[])
            initial = observe_visual_environment(adapter)
            @test initial.observation.task_id == _MUJOCO_VISUAL_TEST_TASK
            @test initial.observation.step == 0
            @test !initial.observation.terminal && !initial.observation.success
            @test initial.frame_rgb == _mujoco_visual_test_rgb(0)
            @test [req.op for req in _mujoco_visual_test_requests(log_path)] == ["reset"]
            # Camera observations are snapshots. Mutating a returned RGB array must not
            # corrupt the simulator's cached frame or previously digested observations.
            image = render_environment_rgb(env)
            image[1, 1, 1] = 0xff
            @test render_environment_rgb(env) == initial.frame_rgb

            invalid = execute_safe_action!(adapter,
                AgentEnvironmentAction("set_joint_targets", "1.1,0.0"); idempotency_key="too-large")
            @test invalid.side_effect_certainty === :not_executed
            @test length(_mujoco_visual_test_requests(log_path)) == 1
            @test observe_agent_environment(adapter).state_sha256 == initial.observation.state_sha256

            action = AgentEnvironmentAction("set_joint_targets", "-1.0,0.75")
            first = execute_safe_action!(adapter, action; idempotency_key="first")
            @test first.status === :executed
            @test first.side_effect_certainty === :committed
            @test first.transition.accepted
            @test first.transition.before_state_sha256 == initial.observation.state_sha256
            @test first.transition.after_state_sha256 == observe_agent_environment(adapter).state_sha256
            @test render_environment_rgb(adapter) == _mujoco_visual_test_rgb(1)

            replay = execute_safe_action!(adapter, action; idempotency_key="first")
            @test replay.status === :replayed
            @test replay.replayed_from_sequence == first.sequence
            @test replay.transition.sha256 == first.transition.sha256
            conflict = execute_safe_action!(adapter,
                AgentEnvironmentAction("set_joint_targets", "0.5,0.5"); idempotency_key="first")
            @test conflict.status === :rejected
            @test conflict.failure_mode === :idempotency_conflict
            @test [req.op for req in _mujoco_visual_test_requests(log_path)] == ["reset", "step"]

            interlock[] = true
            stopped = execute_safe_action!(adapter, action; idempotency_key="interlocked")
            @test stopped.status === :estopped
            @test stopped.side_effect_certainty === :not_executed
            @test observe_agent_environment(adapter).step == 1
            @test length(_mujoco_visual_test_requests(log_path)) == 2
            @test_throws ArgumentError reset_agent_environment!(adapter)
            @test_throws ArgumentError clear_agent_estop!(adapter; operator="tester", reason="test")
            interlock[] = false
            clear_agent_estop!(adapter; operator="tester", reason="test")
            @test reset_agent_environment!(adapter) === adapter
            reset = observe_visual_environment(adapter)
            @test reset.sha256 == initial.sha256

            memory = load_agent_memory_store(joinpath(dirname(log_path), "memory.jsonl"); create=true)
            media = String[]
            policy = (messages, visual, step) -> begin
                push!(media, messages[2].content[1].type)
                @test visual.frame_rgb == _mujoco_visual_test_rgb(step - 1)
                @test length(visual.frame_history) == step
                return step == 1 ? _mujoco_visual_test_tool_call(-1.0, 0.75; key="first") :
                    _mujoco_visual_test_tool_call(0.5, 1.0)
            end
            trace = run_embodied_vla_episode(adapter, policy; episode_id="mujoco-test-clean",
                media_mode=:video, max_steps=3, memory_store=memory)
            @test media == ["image", "video"]
            @test trace.terminal && trace.success && !trace.estop_active
            @test all(s -> s.outcome.status === :executed, trace.steps)
            @test trace.steps[2].idempotency_key == "mujoco-test-clean-step-2"
            @test trace.final_observation.frame_rgb == _mujoco_visual_test_rgb(2)
            @test trace.memory_written && length(memory.records) == 1
            @test verify_embodied_vla_trace(trace)
            requests = _mujoco_visual_test_requests(log_path)
            @test [req.op for req in requests] == ["reset", "step", "reset", "step", "step"]
            @test [collect(req.controls) for req in requests if req.op == "step"] ==
                [[-1.0, 0.75], [-1.0, 0.75], [0.5, 1.0]]
        end
    end

    @testset "Uncertain $mode preserves the last committed state" for mode in ("seq", "frame", "eof", "timeout")
        _with_mujoco_visual_test_worker(mode; timeout_seconds=mode == "timeout" ? 5.0 : 10.0) do env, log_path
            adapter = SafeEnvironmentAdapter(env; adapter_id="mujoco-test-$mode",
                policy=ActionSafetyPolicy(; default_timeout_seconds=20.0))
            initial = observe_visual_environment(adapter)
            memory = load_agent_memory_store(joinpath(dirname(log_path), "memory.jsonl"); create=true)
            policy = (_messages, _visual, _step) -> _mujoco_visual_test_tool_call(0.5, -0.5)
            elapsed = @elapsed trace = run_embodied_vla_episode(adapter, policy;
                episode_id="mujoco-failure-$mode", memory_store=memory)
            mode == "timeout" && @test elapsed < 15.0
            step = only(trace.steps)
            @test step.outcome.status === :failed
            @test step.outcome.failure_mode === :uncertain_side_effect
            @test step.outcome.side_effect_certainty === :uncertain
            @test step.outcome.transition === nothing
            @test trace.estop_active && !trace.success && !trace.terminal
            @test !trace.memory_written && isempty(memory.records)
            @test trace.final_observation.observation.state_sha256 == initial.observation.state_sha256
            @test trace.final_observation.frame_rgb == initial.frame_rgb
            @test verify_embodied_vla_trace(trace)
            @test [req.op for req in _mujoco_visual_test_requests(log_path)] == ["reset", "step"]

            clear_agent_estop!(adapter; operator="tester", reason="verify poisoned connection")
            original = execute_safe_action!(adapter,
                AgentEnvironmentAction("set_joint_targets", "0.5,-0.5");
                idempotency_key=step.idempotency_key)
            @test original.status === :rejected
            @test original.failure_mode === :uncertain_side_effect
            @test_throws AgentActionExecutionError reset_agent_environment!(adapter)
            refused = execute_safe_action!(adapter,
                AgentEnvironmentAction("set_joint_targets", "0.0,0.0"); idempotency_key="after-failure")
            @test refused.status !== :executed
            @test refused.side_effect_certainty === :not_executed
            @test [req.op for req in _mujoco_visual_test_requests(log_path)] == ["reset", "step"]
            @test observe_agent_environment(adapter).step == 0
        end
    end

    @testset "Outer safety timeout prevents a late commit" begin
        _with_mujoco_visual_test_worker("late") do env, log_path
            adapter = SafeEnvironmentAdapter(env; adapter_id="mujoco-test-outer-timeout",
                policy=ActionSafetyPolicy(; default_timeout_seconds=1.0))
            initial = observe_visual_environment(adapter)
            policy = (_messages, _visual, _step) -> _mujoco_visual_test_tool_call(0.5, -0.5)
            trace = run_embodied_vla_episode(adapter, policy; episode_id="mujoco-outer-timeout")
            step = only(trace.steps)
            @test step.outcome.status === :timed_out
            @test step.outcome.failure_mode === :timeout
            @test step.outcome.side_effect_certainty === :uncertain
            @test trace.estop_active && !trace.success
            @test trace.final_observation.observation.state_sha256 == initial.observation.state_sha256
            @test trace.final_observation.frame_rgb == initial.frame_rgb
            @test verify_embodied_vla_trace(trace)
            @test [req.op for req in _mujoco_visual_test_requests(log_path)] == ["reset", "step"]

            # Even after the fake worker would have replied successfully, the
            # observation must remain at the state preceding the timed-out command.
            sleep(2.1)
            @test observe_agent_environment(adapter).state_sha256 == initial.observation.state_sha256
            @test render_environment_rgb(adapter) == initial.frame_rgb
        end
    end
end


@testset "VLA memory requires accepted transitions after replay" begin
    mktempdir() do dir
        spec = Kinematic2DSpec(; id="vla-rejected-replay", start=(1.0, 1.0),
            goal=(2.5, 1.0), goal_radius=0.25, obstacle_center=(8.0, 8.0))
        adapter = SafeEnvironmentAdapter(Kinematic2DEnvironment(spec); adapter_id="vla-rejected-replay")
        memory = load_agent_memory_store(joinpath(dir, "memory.jsonl"); create=true)
        policy = (_messages, _visual, step) -> begin
            arguments = step <= 2 ? (; dx=3.0, dy=0.0, idempotency_key="oversized") :
                (; dx=1.5, dy=0.0)
            return "<tool_call>\n" * JSON3.write((; name="drive", arguments)) * "\n</tool_call>"
        end
        trace = run_embodied_vla_episode(adapter, policy; episode_id="vla-unclean-success",
            max_steps=3, memory_store=memory, height=32, width=32)
        @test trace.success && trace.terminal && !trace.estop_active
        @test [step.outcome.status for step in trace.steps] == [:executed, :replayed, :executed]
        @test [step.outcome.transition.accepted for step in trace.steps] == [false, false, true]
        @test !trace.memory_written && isempty(memory.records)
        @test verify_embodied_vla_trace(trace)
    end
end
