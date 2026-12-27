module Chapter222Revisits
using Test, LifeAI, JSON3
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "revisit_gridworld.jl"))
const R = GridWorldRevisits
const policy = gridworld_exploration_memory_policy()
const run_id = "chapter222/fork/12"

function walked(spec, directions)
    adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
    for (i, d) in enumerate(directions)
        step_agent_environment!(adapter, AgentEnvironmentAction("move", d); idempotency_key="test-$i")
    end
    return adapter
end

@testset "Exploration admission preserves original actions and shortens a fresh visit" begin
    spec = R.Demo.fork()
    adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
    first = R.Demo.explore(adapter)
    audit = safe_adapter_audit_payload(adapter)
    event = only(agent_environment_memory_events(adapter, spec; run_id, policy))
    @test event.metadata["policy"] == "verified_exploration_v1"
    @test JSON3.read(event.text).actions == [frame.direction for frame in first.frames[1:end-1]]
    @test_throws ArgumentError agent_environment_memory_events(adapter, spec;
        run_id, policy=gridworld_successful_episode_memory_policy())
    @test_throws ArgumentError agent_environment_memory_events(adapter, R.Demo.fork(; budget=11);
                                                               run_id, policy)
    mktempdir() do dir
        path = joinpath(dir, "routes.jsonl")
        store = load_agent_memory_store(path; create=true)
        receipt = append_agent_environment_events!(store, adapter, spec; run_id, policy)
        @test receipt.admitted && receipt.appended_ids == [event.id]
        @test receipt.source_trace_sha256 == event.source_trace_sha256
        @test receipt.transition_chain_sha256 == event.transition_chain_sha256
        @test safe_adapter_audit_payload(adapter) == audit
        bytes = read(path)
        fresh = load_agent_memory_store(path)
        record = only(fresh.records)
        @test validate_agent_environment_memory_record(record, spec).id == event.id
        @test agent_memory_fingerprint(fresh) == receipt.store_after_sha256
        retry = append_agent_environment_events!(fresh, adapter, spec; run_id, policy)
        @test isempty(retry.appended_ids) && retry.existing_ids == [event.id]
        @test retry.store_before_sha256 == retry.store_after_sha256
        row = R.revisit(fresh, spec)
        @test row.first_path[1] == row.revisit_path[1] == spec.start
        @test last(row.first_path) == last(row.revisit_path) == spec.goal
        @test length(row.first_actions) == 10
        @test row.saved == 4 && row.verified_outcomes == length(row.revisit_steps) == 6
        @test [s.source_step for s in row.revisit_steps] == collect(5:10)
        @test all(s -> s.memory_id == event.id && !s.reversed, row.revisit_steps)
        @test read(path) == bytes
        other = R.Demo.fork(; detour=false)
        direct = SafeEnvironmentAdapter(GridWorldEnvironment(other))
        R.Demo.explore(direct)
        @test_throws ArgumentError append_agent_environment_events!(fresh, direct, other; run_id, policy)
        @test_throws ArgumentError R.revisit(fresh, other)
        @test read(path) == bytes
        # Changing only the claimed policy must invalidate the source binding.
        record.metadata["policy"] = "verified_successful_episode_v1"
        @test_throws ArgumentError validate_agent_environment_memory_record(record, spec)
        record.metadata["policy"] = String(policy.name)
        record.metadata["source_trace_sha256"] = repeat("0", 64)
        @test_throws ArgumentError R.revisit(fresh, spec)
    end
end

@testset "Exploration writeback rejects unsafe, partial and off-policy histories" begin
    spec = R.Demo.fork()
    direct = ["south", "east", "east", "east", "east", "north"]
    mktempdir() do dir
        path = joinpath(dir, "memory.jsonl")
        store = load_agent_memory_store(path; create=true)
        admit(adapter) = append_agent_environment_events!(store, adapter, adapter.environment.spec;
                                                         run_id, policy)
        @test admit(walked(spec, ["north"])).reason == "policy_requires_terminal_episode"
        @test admit(walked(R.Demo.fork(; budget=1), ["north"])).reason ==
            "policy_requires_successful_episode"
        @test admit(walked(spec, ["east"; direct])).reason == "policy_rejects_blocked_actions"
        @test admit(walked(spec, direct)).reason == "policy_requires_exploration_decisions"
        for scenario in (:stop, :repeated, :reset)
            adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
            R.Demo.explore(adapter)
            if scenario === :stop
                trigger_agent_estop!(adapter, "pause")
            elseif scenario === :repeated
                out = execute_safe_action!(adapter, AgentEnvironmentAction("move", "north");
                                           idempotency_key="explore-1")
                @test out.status === :replayed
            else
                actions = [t.action for t in adapter.environment.transitions]
                reset_agent_environment!(adapter)
                @test_throws ArgumentError R.Demo.explore(adapter)
                @test adapter.environment.actions == 0
                for (i, action) in enumerate(actions)
                    step_agent_environment!(adapter, action; idempotency_key="second-$i")
                end
                @test adapter.environment.success
            end
            result = admit(adapter)
            @test !result.admitted && result.reason == "policy_requires_clean_adapter_audit"
            @test result.store_before_sha256 == result.store_after_sha256
            @test isempty(result.event_ids) && isnothing(result.source_trace_sha256)
        end
        unaudited = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
        step_agent_environment!(unaudited.environment, AgentEnvironmentAction("move", "north"))
        @test_throws ArgumentError admit(unaudited)
        tampered = walked(spec, direct)
        tampered.environment.transitions[1] = tampered.environment.transitions[2]
        @test_throws ArgumentError admit(tampered)
        empty!(tampered.audit_log)
        @test_throws ArgumentError admit(tampered)
        @test !ispath(path) && isempty(store.records)
    end
end

function output(args)
    io = IOBuffer()
    R.main(args; io)
    return String(take!(io))
end

@testset "Separate learn and read-only recall modes agree" begin
    mktempdir() do dir
        path = joinpath(dir, "routes.jsonl")
        @test_throws ArgumentError output(["--recall", path])
        @test !ispath(path)
        learned = output(["--learn", path, "--json"])
        original = read(path)
        @test length(readlines(path)) == 10
        @test output(["--recall", path, "--json"]) == learned
        @test output(["--learn", path, "--json"]) == learned
        @test read(path) == original
        report = JSON3.read(learned)
        @test report.total == 10 && report.improved == 2
        @test report.first_steps == 66 && report.revisit_steps == 56
        for r in report.results
            @test r.verified_outcomes == length(r.revisit_steps) <= length(r.first_actions)
            @test r.saved == length(r.first_path) - length(r.revisit_path)
            @test all(s -> s.memory_id == r.memory_id, r.revisit_steps)
        end
        html = output(["--recall", path, "--html"])
        @test occursin("fork/12", html) && !occursin("__REVISIT_DATA__", html)
        @test !occursin(r"(?:src|href)\s*=|@import|https?://"i, html)
        @test !occursin(path, html)
    end
    @test occursin("--learn", output(["--help"]))
    for args in (["--learn"], ["--recall", "--json"], ["--other"],
                 ["--learn", "path", "--recall", "path"], ["--html", "--json"])
        @test_throws ArgumentError output(args)
    end
end
end
