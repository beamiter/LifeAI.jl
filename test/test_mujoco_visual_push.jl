using LifeAI
using Test

function _mujoco_push_test_clearance(start, target, puck)
    movement = target .- start
    distance = hypot(movement...)
    dx, dy = puck .- start
    distance == 0.0 && return hypot(dx, dy)
    ux, uy = movement ./ distance
    projection = dx * ux + dy * uy
    0 <= projection <= distance && return abs(dx * uy - dy * ux)
    return min(hypot(dx, dy), hypot((puck .- target)...))
end

_mujoco_push_test_joints(target) = (target.joint1, target.joint2)
_mujoco_push_test_bounded(point) = all(joint -> isfinite(joint) && -1.0 <= joint <= 1.0, point)

@testset "MuJoCo push control geometry" begin
    contact_radius = 0.44

    @testset "Approach stays behind the puck across goal directions" begin
        puck = (0.05, -0.10)
        for direction in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (-0.6, 0.8))
            ux, uy = direction
            robot = puck .- 0.75 .* direction
            goal = puck .+ 0.60 .* direction
            approach = LifeAI._mujoco_push_target(robot, puck, goal; contact_radius)
            point = _mujoco_push_test_joints(approach)
            dx, dy = point .- puck
            @test approach.phase === :approach
            @test _mujoco_push_test_bounded(point)
            @test dx * ux + dy * uy <= -contact_radius + 1e-10
            @test abs(dx * uy - dy * ux) <= 1e-10
            @test _mujoco_push_test_clearance(robot, point, puck) >= contact_radius - 1e-10

            push = LifeAI._mujoco_push_target(point, puck, goal; contact_radius)
            joints = _mujoco_push_test_joints(push)
            dx, dy = joints .- point
            @test push.phase === :push
            @test _mujoco_push_test_bounded(joints)
            @test dx * ux + dy * uy > 0
            @test abs(dx * uy - dy * ux) <= 1e-10
            @test LifeAI._mujoco_push_target(robot, puck, goal; contact_radius) == approach
        end
    end

    @testset "Detour does not cross the puck before approach" begin
        puck = (0.0, 0.0)
        goal = (0.65, 0.0)
        initial = (0.70, 0.0)
        detour = LifeAI._mujoco_push_target(initial, puck, goal; contact_radius)
        @test detour.phase === :detour
        @test _mujoco_push_test_clearance(initial, _mujoco_push_test_joints(detour), puck) >= contact_radius - 1e-10

        current = initial
        stages = Symbol[]
        went_sideways = false
        for _ in 1:8
            target = LifeAI._mujoco_push_target(current, puck, goal; contact_radius)
            point = _mujoco_push_test_joints(target)
            phase = target.phase
            push!(stages, phase)
            went_sideways |= phase === :detour && !iszero(point[2])
            @test _mujoco_push_test_bounded(point)
            if phase === :push
                @test current[1] < puck[1]
                @test point[1] > current[1]
                break
            end
            @test phase in (:detour, :approach, :retreat)
            @test point != current
            @test _mujoco_push_test_clearance(current, point, puck) >= contact_radius - 1e-10
            current = point
        end
        @test went_sideways
        @test :approach in stages
        @test last(stages) === :push
        @test LifeAI._mujoco_push_target(initial, puck, goal; contact_radius) == detour
    end

    @testset "A side contact retreats away from the puck" begin
        puck, goal = (0.0, 0.0), (0.65, 0.0)
        robot = (0.0, contact_radius)
        retreat = LifeAI._mujoco_push_target(robot, puck, goal; contact_radius)
        @test retreat.phase === :retreat
        @test iszero(retreat.joint1)
        @test retreat.joint2 > robot[2]
        @test _mujoco_push_test_bounded(_mujoco_push_test_joints(retreat))
        @test _mujoco_push_test_clearance(robot, _mujoco_push_test_joints(retreat), puck) ≈ contact_radius
    end

    @testset "Tool response carries only joint targets" begin
        plan = LifeAI._mujoco_push_target((-0.65, 0.0), (0.0, 0.0), (0.65, 0.0); contact_radius)
        parsed = parse_qwen3_tool_calls(LifeAI._mujoco_push_response(plan))
        @test isempty(parsed.invalid)
        call = only(parsed.calls)
        @test call.name == "set_joint_targets"
        @test Set(keys(call.arguments)) == Set(("joint1", "joint2"))
        @test call.arguments["joint1"] == plan.joint1
        @test call.arguments["joint2"] == plan.joint2
    end

    @testset "Unsafe geometry throws before a target exists" begin
        robot, puck, goal = (-0.65, 0.0), (0.0, 0.0), (0.65, 0.0)
        @test_throws ArgumentError LifeAI._mujoco_push_target(robot, puck, puck; contact_radius)
        @test_throws ArgumentError LifeAI._mujoco_push_target(puck, puck, goal; contact_radius)
        @test_throws ArgumentError LifeAI._mujoco_push_target((NaN, 0.0), puck, goal; contact_radius)
        @test_throws ArgumentError LifeAI._mujoco_push_target(robot, (0.0, Inf), goal; contact_radius)
        @test_throws ArgumentError LifeAI._mujoco_push_target(robot, puck, (1.1, 0.0); contact_radius)
        @test_throws ArgumentError LifeAI._mujoco_push_target((0.2, 0.05), (-0.92, 0.0), goal;
            contact_radius)
        for radius in (0.0, -0.1, NaN, Inf, 1.0, true)
            @test_throws ArgumentError LifeAI._mujoco_push_target(robot, puck, goal; contact_radius=radius)
        end
    end
end
