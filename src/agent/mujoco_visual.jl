using Base64: base64decode

const _MUJOCO_VISUAL_PROTOCOL_VERSION = 1
const _MUJOCO_VISUAL_MAX_DIMENSION = 1024
const _MUJOCO_VISUAL_MAX_REPLY_BYTES = 4 * _MUJOCO_VISUAL_MAX_DIMENSION^2 + 4096

struct _MuJoCoVisualSnapshot
    observation::AgentEnvironmentObservation
    frame::Array{UInt8,3}
end

"""
    MuJoCoVisualEnvironment(command::Cmd; task_id, timeout_seconds=10.0)

Run a local MuJoCo camera worker over its stdin and stdout. The command should
launch the worker directly. Each reset or action returns a complete state and
RGB frame. The last acknowledged snapshot stays readable after a worker failure.
Call close(env) to terminate the worker and release its pipes.
"""
mutable struct MuJoCoVisualEnvironment <: AbstractAgentEnvironment
    worker::Base.Process
    task_id::String
    timeout_seconds::Float64
    sequence::Int
    snapshot::Union{Nothing,_MuJoCoVisualSnapshot}
    usable::Bool
    request_lock::ReentrantLock
    state_lock::ReentrantLock
end

function MuJoCoVisualEnvironment(command::Cmd; task_id::AbstractString, timeout_seconds::Real=10.0)
    id = _agent_environment_id(String(task_id))
    timeout = _safety_positive_float64(timeout_seconds, "timeout_seconds")
    env = MuJoCoVisualEnvironment(
        open(command, "r+"), id, timeout, 0, nothing, true, ReentrantLock(), ReentrantLock(),
    )
    try
        return reset_agent_environment!(env)
    catch
        close(env)
        rethrow()
    end
end

function _terminate_mujoco_worker!(env::MuJoCoVisualEnvironment)
    lock(env.state_lock) do
        env.usable = false
    end
    kill(env.worker, Base.SIGKILL)
    return nothing
end

function Base.close(env::MuJoCoVisualEnvironment)
    _terminate_mujoco_worker!(env)
    close(env.worker)
    wait(env.worker)
    return nothing
end

function _mujoco_snapshot(env::MuJoCoVisualEnvironment)
    return lock(env.state_lock) do
        something(env.snapshot)
    end
end

observe_agent_environment(env::MuJoCoVisualEnvironment) = _mujoco_snapshot(env).observation
render_environment_rgb(env::MuJoCoVisualEnvironment) = copy(_mujoco_snapshot(env).frame)

function _visual_environment_snapshot(env::MuJoCoVisualEnvironment)
    snapshot = _mujoco_snapshot(env)
    return snapshot.observation, snapshot.frame
end

function _decode_mujoco_snapshot(reply, env::MuJoCoVisualEnvironment, seq::Int, expected_step::Int)
    _strict_host_int(reply.version, "version") == _MUJOCO_VISUAL_PROTOCOL_VERSION ||
        throw(ArgumentError("unsupported MuJoCo worker protocol version"))
    _strict_host_int(reply.seq, "seq") == seq || throw(ArgumentError("unexpected MuJoCo reply sequence"))
    reply.task == env.task_id || throw(ArgumentError("unexpected MuJoCo reply task"))
    _strict_host_int(reply.step, "step") == expected_step || throw(ArgumentError("unexpected MuJoCo step"))
    terminal, success = reply.terminal, reply.success
    terminal isa Bool && success isa Bool && (!success || terminal) && (expected_step != 0 || !terminal) ||
        throw(ArgumentError("invalid MuJoCo terminal/success flags"))

    state_sha = reply.state_sha256
    state_sha isa AbstractString && occursin(r"^[0-9a-f]{64}\z", state_sha) ||
        throw(ArgumentError("invalid MuJoCo state digest"))
    width = _strict_host_int(reply.width, "width")
    height = _strict_host_int(reply.height, "height")
    1 <= width <= _MUJOCO_VISUAL_MAX_DIMENSION && 1 <= height <= _MUJOCO_VISUAL_MAX_DIMENSION ||
        throw(ArgumentError("invalid MuJoCo camera dimensions"))
    pixel_bytes = 3 * height * width
    encoded = reply.frame_base64
    encoded isa AbstractString && ncodeunits(encoded) == 4 * cld(pixel_bytes, 3) ||
        throw(ArgumentError("invalid MuJoCo RGB frame length"))
    bytes = base64decode(encoded)
    length(bytes) == pixel_bytes || throw(ArgumentError("invalid decoded MuJoCo RGB frame length"))
    frame = permutedims(reshape(bytes, 3, width, height), (3, 2, 1))
    previous = env.snapshot
    previous === nothing || size(frame) == size(previous.frame) ||
        throw(ArgumentError("MuJoCo camera dimensions changed"))
    rendered = String(JSON3.write((; environment="mujoco", step=expected_step, terminal, success)))
    obs = AgentEnvironmentObservation(
        env.task_id, expected_step, terminal, success, String(state_sha), rendered, _sha256_hex(rendered),
    )
    return _MuJoCoVisualSnapshot(obs, frame)
end

function _mujoco_exchange!(env::MuJoCoVisualEnvironment, expected_step::Int, request::NamedTuple)
    usable = lock(env.state_lock) do
        env.usable && process_running(env.worker)
    end
    usable || throw(AgentActionExecutionError(
        "mujoco_worker_unavailable", "MuJoCo worker is closed or disconnected";
        side_effect_certainty=:not_executed,
    ))
    seq = env.sequence += 1
    kind, result, _ = try
        _run_with_timeout(env.timeout_seconds) do
            println(env.worker, JSON3.write(merge((; seq), request)))
            flush(env.worker)
            buffer = IOBuffer(; maxsize=_MUJOCO_VISUAL_MAX_REPLY_BYTES)
            copyuntil(buffer, env.worker, UInt8('\n'); keep=true)
            line = take!(buffer)
            !isempty(line) && last(line) == UInt8('\n') ||
                throw(ArgumentError("missing, incomplete, or oversized MuJoCo reply"))
            _decode_mujoco_snapshot(JSON3.read(line), env, seq, expected_step)
        end
    catch
        _terminate_mujoco_worker!(env)
        rethrow()
    end
    kind === :ok && return result

    _terminate_mujoco_worker!(env)
    result isa InterruptException && throw(result)
    detail = kind === :timed_out ? "MuJoCo worker exceeded its response deadline" :
        "Invalid MuJoCo worker reply: " * first(sprint(showerror, result), 256)
    throw(AgentActionExecutionError("mujoco_reply_unconfirmed", detail))
end

function _mujoco_commit!(env::MuJoCoVisualEnvironment, snapshot::_MuJoCoVisualSnapshot)
    lock(env.state_lock) do
        env.usable || throw(AgentActionExecutionError(
            "mujoco_reply_unconfirmed", "MuJoCo worker was terminated before acknowledgment",
        ))
        env.snapshot = snapshot
    end
    return nothing
end

function reset_agent_environment!(env::MuJoCoVisualEnvironment)
    lock(env.request_lock) do
        snapshot = _mujoco_exchange!(env, 0, (; op="reset"))
        _mujoco_commit!(env, snapshot)
    end
    return env
end

function _mujoco_normalized_control(value)
    value isa Real && !(value isa Bool) && -1 <= value <= 1 ||
        throw(ArgumentError("MuJoCo joint targets must be finite numbers in [-1, 1]"))
    return Float64(value)
end

function step_agent_environment!(env::MuJoCoVisualEnvironment, action::AgentEnvironmentAction)
    action.name == "set_joint_targets" || throw(ArgumentError("unknown MuJoCo action"))
    words = split(action.value, ',')
    length(words) == 2 || throw(ArgumentError("MuJoCo action requires two joint targets"))
    controls = map(word -> _mujoco_normalized_control(tryparse(Float64, strip(word))), words)
    return lock(env.request_lock) do
        before = _mujoco_snapshot(env).observation
        before.terminal && throw(ArgumentError("MuJoCo episode is already terminal"))
        snapshot = _mujoco_exchange!(env, before.step + 1, (; op="step", controls))
        after = snapshot.observation
        reason = after.success ? "goal reached" : after.terminal ? "action budget exhausted" : "accepted"
        payload = (;
            schema_version=EMBODIED_VLA_FORMAT_VERSION,
            step=after.step,
            action=(; name=action.name, value=action.value),
            accepted=true,
            reason,
            before_state_sha256=before.state_sha256,
            after_state_sha256=after.state_sha256,
            observation_sha256=after.rendered_sha256,
        )
        transition = AgentEnvironmentTransition(
            after.step, action, true, reason, before.state_sha256, after.state_sha256, after,
            _sha256_hex(String(JSON3.write(payload))),
        )
        _mujoco_commit!(env, snapshot)
        return transition
    end
end

_on_safe_action_timeout!(env::MuJoCoVisualEnvironment) = _terminate_mujoco_worker!(env)

function safe_visual_tool_registry(adapter::SafeEnvironmentAdapter{MuJoCoVisualEnvironment})
    tool = safe_environment_tool(
        adapter;
        name="set_joint_targets",
        description="Set two absolute targets for the MuJoCo arm. Both targets are normalized to [-1, 1].",
        properties=(;
            joint1=(; type="number", description="Normalized first joint target"),
            joint2=(; type="number", description="Normalized second joint target"),
        ),
        required=["joint1", "joint2"],
        action_from_arguments=function (arguments)
            joint1 = _mujoco_normalized_control(_tool_argument(arguments, "joint1"))
            joint2 = _mujoco_normalized_control(_tool_argument(arguments, "joint2"))
            return AgentEnvironmentAction("set_joint_targets", "$joint1,$joint2")
        end,
    )
    return ToolRegistry([tool])
end

# Project normalized image edges through a centered overhead pinhole camera
# onto the target plane, normal to the camera axis.
function _mujoco_overhead_targets(x, y, height, width, distance, fov, travel)
    frame_height = 2 * distance * tand(fov / 2)
    return ((x - 0.5) * (width / height) * frame_height / travel,
            (0.5 - y) * frame_height / travel)
end

function _mujoco_joint_targets_tool_call(controls)
    tool = JSON3.write((; name="set_joint_targets", arguments=controls))
    return "<tool_call>\n$tool\n</tool_call>"
end

function _mujoco_grounded_reach(
    response::AbstractString, image_size::Tuple{Integer,Integer};
    camera_distance, vertical_fov_degrees, joint_travel,
)
    height, width = image_size
    height > 0 && width > 0 || throw(ArgumentError("camera dimensions must be positive"))
    distance = _safety_positive_float64(camera_distance, "camera_distance")
    fov = _safety_positive_float64(vertical_fov_degrees, "vertical_fov_degrees")
    fov < 180 || throw(ArgumentError("vertical_fov_degrees must be less than 180"))
    travel = _safety_positive_float64(joint_travel, "joint_travel")
    evidence_sha256 = _sha256_hex(response)
    receipt = "grounding_sha256=$evidence_sha256"
    bbox_2d = nothing
    try
        bbox_2d = parse_qwen3_vl_grounding_box(response)
        x1, y1, x2, y2 = bbox_2d
        joint1, joint2 = _mujoco_overhead_targets(
            (x1 + x2) / 2000, (y1 + y2) / 2000, height, width, distance, fov, travel,
        )
        controls = (joint1=_mujoco_normalized_control(joint1), joint2=_mujoco_normalized_control(joint2))
        tool_call = _mujoco_joint_targets_tool_call(controls)
        return (; bbox_2d, controls, response="$receipt\n$tool_call", evidence_sha256, error=nothing)
    catch error
        error isa ArgumentError || rethrow()
        return (; bbox_2d, controls=nothing, response=receipt, evidence_sha256,
            error=sprint(showerror, error))
    end
end
