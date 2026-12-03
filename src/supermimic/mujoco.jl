# Native MuJoCo integration. Only the public C state API is used, so mjModel and
# mjData layouts may change between MuJoCo releases without breaking this adapter.
struct UnstableSimulation <: Exception
    time::Float64
end

Base.showerror(io::IO, error::UnstableSimulation) =
    print(io, "MuJoCo discarded an unstable step at simulation t=", error.time)
const G1_TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]

mutable struct MuJoCoEnv
    library::Ptr{Cvoid}
    model::Ptr{Cvoid}
    data::Ptr{Cvoid}
    task::GenCoordTask
    joint_names::Vector{String}
    stiffness::Vector{Float64}
    damping::Vector{Float64}
    effort_limit::Vector{Float64}
    qpos::Vector{Float64}
    qvel::Vector{Float64}
    force::Vector{Float64}
    force_state::Cint
    temporary_directory::String
end

_mj(env::MuJoCoEnv, symbol::Symbol) = Libdl.dlsym(env.library, symbol)

function _g1_motor(name)
    # Rotor inertias and gear ratios from mjlab's official g1_constants.py.
    motor = if occursin("wrist_pitch", name) || occursin("wrist_yaw", name)
        ((0.068e-4, 0.0, 0.0), (1.0, 5.0, 5.0), 5.0)
    elseif occursin("hip_roll", name) || occursin("knee", name)
        ((0.489e-4, 0.109e-4, 0.738e-4), (1.0, 4.5, 5.0), 139.0)
    elseif occursin("hip_pitch", name) || occursin("hip_yaw", name) || name == "waist_yaw_joint"
        ((0.489e-4, 0.098e-4, 0.533e-4), (1.0, 4.5, 1 + 48 / 22), 88.0)
    else
        ((0.139e-4, 0.017e-4, 0.169e-4), (1.0, 1 + 46 / 18, 1 + 56 / 16), 25.0)
    end
    inertia, gears, effort = motor
    armature = inertia[1] * (gears[2] * gears[3])^2 + inertia[2] * gears[3]^2 + inertia[3]
    if occursin("ankle", name) || name in ("waist_pitch_joint", "waist_roll_joint")
        armature *= 2
        effort *= 2
    end
    frequency = 20pi
    return (armature=armature, stiffness=armature * frequency^2,
            damping=4armature * frequency, effort=effort)
end

function _g1_neutral(name)
    occursin("hip_pitch", name) && return -0.312f0
    occursin("knee", name) && return 0.669f0
    occursin("ankle_pitch", name) && return -0.363f0
    occursin("elbow", name) && return 0.6f0
    occursin("shoulder_pitch", name) && return 0.2f0
    name == "left_shoulder_roll_joint" && return 0.2f0
    name == "right_shoulder_roll_joint" && return -0.2f0
    return 0f0
end

_xml_attribute(tag, key, default="") = let value = match(Regex("\\b" * key * "=\"([^\"]*)\""), tag)
    value === nothing ? default : value.captures[1]
end

"""
    MuJoCoEnv(xml_path; library=ENV["MUJOCO_LIBRARY"], dt=0.02, decimation=4,
              g1=true, add_floor=true)

Load a floating-base robot using MuJoCo's native C library. For the official G1
MJCF, `g1=true` installs the published motor armatures, PD gains, torque limits,
action scales and neutral joint positions. Applied actions are joint targets.
The original XML and assets are kept intact. A temporary XML uses their absolute
paths, adds a plane when requested, and sets the physics timestep to dt/decimation.
"""
function MuJoCoEnv(xml_path::AbstractString;
                  library=get(ENV, "MUJOCO_LIBRARY", "libmujoco"),
                  dt=0.02f0, decimation=4, g1=true, add_floor=true,
                  stiffness=nothing, damping=nothing, effort_limit=nothing,
                  skeleton=nothing)
    isfile(xml_path) || throw(ArgumentError("MuJoCo XML does not exist: $xml_path"))
    isfinite(dt) && dt > 0 && decimation > 0 ||
        throw(ArgumentError("dt and decimation must be finite and positive"))
    xml = read(xml_path, String)
    occursin("<include", xml) && throw(ArgumentError("Use a self-contained robot XML with assets; XML includes require compilation into a single MJCF first"))
    # Resolve asset paths before moving the XML to a temporary directory.
    xml_directory = dirname(abspath(xml_path))
    xml = replace(xml, r"\b(meshdir|texturedir)=\"([^\"]*)\"" => value -> begin
        result = match(r"(meshdir|texturedir)=\"([^\"]*)\"", value)
        string(result.captures[1], "=\"", joinpath(xml_directory, result.captures[2]), "\"")
    end)
    timestep = Float64(dt) / decimation
    physics_option = """
        <option timestep="$timestep" gravity="0 0 -9.81" integrator="implicitfast"
                solver="Newton" iterations="10" ls_iterations="20"/>
        """
    xml = occursin(r"<option\b", xml) ? replace(xml, r"<option\b[^>]*(?:/>|>.*?</option>)"s => physics_option) :
        replace(xml, "</mujoco>" => physics_option * "</mujoco>")
    if add_floor
        xml = replace(xml, "<worldbody>" => "<worldbody><geom name=\"supermimic_floor\" type=\"plane\" size=\"0 0 0.1\" friction=\"0.6 0.005 0.0001\"/>")
    end
    joint_tags = [m.match for m in eachmatch(r"<joint\b[^>]*/>"s, xml) if !isempty(_xml_attribute(m.match, "name"))]
    names = [_xml_attribute(tag, "name") for tag in joint_tags]
    isempty(names) && throw(ArgumentError("No named hinge joints found in XML"))
    if g1
        length(names) == 29 && "left_hip_pitch_joint" in names || throw(ArgumentError("g1=true requires the 29-DOF G1 model; set g1=false and provide PD gains for another robot"))
        for tag in joint_tags
            armature = _g1_motor(_xml_attribute(tag, "name")).armature
            replacement = replace(tag, r"\sarmature=\"[^\"]*\"" => "")
            replacement = replace(replacement, "/>" => " armature=\"$armature\"/>")
            xml = replace(xml, tag => replacement)
        end
    end
    temporary_directory = mktempdir()
    temporary_xml = joinpath(temporary_directory, "robot.xml")
    handle = C_NULL
    model = C_NULL
    data = C_NULL
    try
        write(temporary_xml, xml)
        handle = Libdl.dlopen(library)
        error = zeros(UInt8, 4096)
        model = ccall(Libdl.dlsym(handle, :mj_loadXML), Ptr{Cvoid},
                      (Cstring, Ptr{Cvoid}, Ptr{UInt8}, Cint), temporary_xml, C_NULL, error, length(error))
        model == C_NULL && throw(ArgumentError("MuJoCo could not load XML: $(unsafe_string(pointer(error)))"))
        state_size = Libdl.dlsym(handle, :mj_stateSize)
        nq = Int(ccall(state_size, Cint, (Ptr{Cvoid}, Cint), model, 2))
        nv = Int(ccall(state_size, Cint, (Ptr{Cvoid}, Cint), model, 4))
        nq == length(names) + 7 && nv == length(names) + 6 || throw(ArgumentError("Expected one free root and named single-DOF joints"))
        # Releases that added mjSTATE_HISTORY shifted the generalized force
        # bit from 64 to 128. On older releases 128 is Cartesian body forces.
        force_state = ccall(state_size, Cint, (Ptr{Cvoid}, Cint), model, 128) == nv ? Cint(128) : Cint(64)
        ccall(state_size, Cint, (Ptr{Cvoid}, Cint), model, force_state) == nv ||
            throw(ArgumentError("cannot identify MuJoCo's generalized-force state"))
        # MuJoCo object enum mjOBJ_JOINT=3. Joint 0 is the free root.
        model_names = [unsafe_string(ccall(Libdl.dlsym(handle, :mj_id2name), Cstring,
                                         (Ptr{Cvoid}, Cint, Cint), model, 3, j)) for j in 1:length(names)]
        model_names == names || throw(ArgumentError("XML joint order differs from compiled model order"))
        data = ccall(Libdl.dlsym(handle, :mj_makeData), Ptr{Cvoid}, (Ptr{Cvoid},), model)
        data == C_NULL && Base.error("MuJoCo failed to allocate mjData")
        motors = g1 ? _g1_motor.(names) : nothing
        kp = stiffness === nothing ? (g1 ? getproperty.(motors, :stiffness) : throw(ArgumentError("Provide stiffness for g1=false"))) : Float64.(stiffness)
        kd = damping === nothing ? (g1 ? getproperty.(motors, :damping) : throw(ArgumentError("Provide damping for g1=false"))) : Float64.(damping)
        effort = effort_limit === nothing ? (g1 ? getproperty.(motors, :effort) : throw(ArgumentError("Provide effort_limit for g1=false"))) : Float64.(effort_limit)
        all(length(x) == length(names) for x in (kp, kd, effort)) || throw(DimensionMismatch("PD gain vectors must match joint count"))
        all(isfinite(x) && x > 0 for x in kp) && all(isfinite(x) && x >= 0 for x in kd) &&
            all(isfinite(x) && x > 0 for x in effort) || throw(ArgumentError("invalid PD gains or effort limits"))
        limits = [parse.(Float32, split(_xml_attribute(tag, "range", "-Inf Inf"))) for tag in joint_tags]
        lower, upper = first.(limits), last.(limits)
        if g1
            # mjlab's G1 articulation uses the central 90% of each joint range.
            all(isfinite, lower) && all(isfinite, upper) ||
                throw(ArgumentError("G1 hinge joints require explicit finite limits"))
            margin = 0.05f0 .* (upper .- lower)
            lower, upper = lower .+ margin, upper .- margin
        end
        task = GenCoordTask(length(names); dt=Float32(dt), decimation=Int(decimation),
                            action_scale=Float32.(0.25 .* effort ./ kp),
                            neutral_position=g1 ? _g1_neutral.(names) : zeros(Float32, length(names)),
                            joint_lower=lower, joint_upper=upper, skeleton=skeleton)
        env = MuJoCoEnv(handle, model, data, task, names, kp, kd, effort,
                        zeros(nq), zeros(nv), zeros(nv), force_state, temporary_directory)
        finalizer(close, env)
        return env
    catch
        data != C_NULL && ccall(Libdl.dlsym(handle, :mj_deleteData), Cvoid, (Ptr{Cvoid},), data)
        model != C_NULL && ccall(Libdl.dlsym(handle, :mj_deleteModel), Cvoid, (Ptr{Cvoid},), model)
        handle != C_NULL && Libdl.dlclose(handle)
        rm(temporary_directory; recursive=true, force=true)
        rethrow()
    end
end

const _SKELETON_XML_EXPORT = raw"""
import sys, struct, xml.etree.ElementTree as ET
xml, destination, *tracked = sys.argv[1:]
root = ET.parse(xml).getroot()
world = root.find('worldbody')
bodies = []
parents = []
def visit(body, parent):
    index = len(bodies) + 1
    bodies.append(body)
    parents.append(parent)
    for child in body.findall('body'):
        visit(child, index)
for body in world.findall('body'):
    visit(body, 0)
if sum(p == 0 for p in parents) != 1:
    raise ValueError('Skeleton requires one floating-base robot')
def vector(element, key, default):
    return [float(v) for v in element.get(key, default).split()]
positions, quaternions, joint_bodies, joint_positions, joint_axes, joint_names = [], [], [], [], [], []
for i, body in enumerate(bodies, 1):
    if any(k in body.attrib for k in ('euler', 'axisangle', 'xyaxes', 'zaxis')):
        raise ValueError('Use explicit body quaternions in the skeleton XML')
    positions.extend(vector(body, 'pos', '0 0 0'))
    quaternions.extend(vector(body, 'quat', '1 0 0 0'))
    joints = body.findall('joint')
    if len(joints) > 1:
        raise ValueError('Only one hinge joint per body is supported')
    for joint in joints:
        if i == 1 and joint.get('type') == 'free':
            continue
        if joint.get('type', 'hinge') != 'hinge':
            raise ValueError('Only hinge joints are supported')
        joint_bodies.append(i)
        joint_names.append(joint.get('name', ''))
        joint_positions.extend(vector(joint, 'pos', '0 0 0'))
        axis = vector(joint, 'axis', '0 0 1')
        norm = sum(v*v for v in axis)**0.5
        joint_axes.extend(v / norm for v in axis)
names = [b.get('name') for b in bodies]
indices = [names.index(n) + 1 for n in tracked] if tracked else list(range(1, len(bodies)+1))
if not indices or indices[0] != 1:
    raise ValueError('Tracked bodies must start with floating root')
with open(destination, 'wb') as output:
    output.write(struct.pack('<III', len(bodies), len(joint_bodies), len(indices)))
    for values, fmt in ((parents, 'i'), (positions, 'f'), (quaternions, 'f'),
                        (joint_bodies, 'i'), (joint_positions, 'f'), (joint_axes, 'f'), (indices, 'i')):
        output.write(struct.pack('<' + str(len(values)) + fmt, *values))
    for name in joint_names:
        encoded = name.encode('utf-8')
        output.write(struct.pack('<I', len(encoded)))
        output.write(encoded)
"""

"""Read a single-root hinge skeleton from MJCF using Python's standard XML parser once."""
function load_skeleton(xml_path::AbstractString;
                       python=get(ENV, "PYTHON", "python3"), tracked_body_names=String[],
                       with_joint_names=false)
    directory = mktempdir()
    try
        destination = joinpath(directory, "skeleton.bin")
        run(`$python -c $_SKELETON_XML_EXPORT $xml_path $destination $tracked_body_names`)
        return open(destination, "r") do io
            bodies, joints, tracked = (Int(ltoh(read(io, UInt32))) for _ in 1:3)
            read_values(T, count) = read!(io, Vector{T}(undef, count))
            parents = Int.(read_values(Int32, bodies))
            body_positions = reshape(read_values(Float32, 3bodies), 3, bodies)
            body_quaternions = reshape(read_values(Float32, 4bodies), 4, bodies)
            joint_bodies = Int.(read_values(Int32, joints))
            joint_positions = reshape(read_values(Float32, 3joints), 3, joints)
            joint_axes = reshape(read_values(Float32, 3joints), 3, joints)
            tracked_bodies = Int.(read_values(Int32, tracked))
            skeleton = DifferentiableSkeleton(; parents, body_positions, body_quaternions,
                joint_bodies, joint_positions, joint_axes, tracked_bodies)
            with_joint_names || return skeleton
            joint_names = [String(read(io, Int(ltoh(read(io, UInt32))))) for _ in 1:joints]
            return (; skeleton, joint_names)
        end
    finally
        rm(directory; recursive=true, force=true)
    end
end

function Base.close(env::MuJoCoEnv)
    env.model == C_NULL && return nothing
    ccall(_mj(env, :mj_deleteData), Cvoid, (Ptr{Cvoid},), env.data)
    ccall(_mj(env, :mj_deleteModel), Cvoid, (Ptr{Cvoid},), env.model)
    Libdl.dlclose(env.library)
    env.model = C_NULL
    env.data = C_NULL
    rm(env.temporary_directory; recursive=true, force=true)
    return nothing
end

function _mujoco_read!(env)
    env.model != C_NULL || throw(ArgumentError("MuJoCo environment is closed"))
    ccall(_mj(env, :mj_getState), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint), env.model, env.data, env.qpos, 2)
    ccall(_mj(env, :mj_getState), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint), env.model, env.data, env.qvel, 4)
end

function state(env::MuJoCoEnv)
    _mujoco_read!(env)
    angular_world = zeros(Float64, 3)
    ccall(_mj(env, :mju_rotVecQuat), Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
          angular_world, env.qvel[4:6], env.qpos[4:7])
    return Float32.(vcat(env.qpos, env.qvel[1:3], angular_world, env.qvel[7:end]))
end

function reset!(env::MuJoCoEnv, fullstate::AbstractVector)
    env.model != C_NULL || throw(ArgumentError("MuJoCo environment is closed"))
    n = env.task.joints
    length(fullstate) == 13 + 2n || throw(DimensionMismatch("Expected $(13 + 2n) state values"))
    all(isfinite, fullstate) || throw(ArgumentError("Reset state must be finite"))
    env.qpos .= fullstate[1:n+7]
    quaternion_norm = sqrt(sum(abs2, env.qpos[4:7]))
    quaternion_norm > 0 || throw(ArgumentError("Reset quaternion must have nonzero norm"))
    env.qpos[4:7] ./= quaternion_norm
    env.qvel[1:3] .= fullstate[n+8:n+10]
    inverse_quaternion = env.qpos[4:7] .* [1.0, -1.0, -1.0, -1.0]
    ccall(_mj(env, :mju_rotVecQuat), Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
          pointer(env.qvel, 4), Float64.(fullstate[n+11:n+13]), inverse_quaternion)
    env.qvel[7:end] .= fullstate[n+14:end]
    ccall(_mj(env, :mj_resetData), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), env.model, env.data)
    ccall(_mj(env, :mj_setState), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint), env.model, env.data, env.qpos, 2)
    ccall(_mj(env, :mj_setState), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint), env.model, env.data, env.qvel, 4)
    ccall(_mj(env, :mj_forward), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), env.model, env.data)
    return state(env)
end

function simulation_time(env::MuJoCoEnv)
    env.model != C_NULL || throw(ArgumentError("MuJoCo environment is closed"))
    time = Ref(0.0)
    ccall(_mj(env, :mj_getState), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Cdouble}, Cint),
          env.model, env.data, time, 1)
    return time[]
end

function step!(env::MuJoCoEnv, target::AbstractVector)
    length(target) == env.task.joints || throw(DimensionMismatch("Target length must match joint count"))
    all(isfinite, target) || throw(ArgumentError("Joint targets must be finite"))
    start_time = simulation_time(env)
    for _ in 1:env.task.decimation
        _mujoco_read!(env)
        env.force[7:end] .= clamp.(env.stiffness .* (target .- env.qpos[8:end]) .-
                                  env.damping .* env.qvel[7:end], .-env.effort_limit, env.effort_limit)
        ccall(_mj(env, :mj_setState), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Cint), env.model, env.data, env.force, env.force_state)
        ccall(_mj(env, :mj_step), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), env.model, env.data)
    end
    # MuJoCo may automatically reset on nonfinite or extreme accelerations.
    # Its state can look finite after a reset, but is no longer a transition.
    elapsed = simulation_time(env) - start_time
    isapprox(elapsed, Float64(env.task.dt); rtol=1e-5, atol=1e-9) ||
        throw(UnstableSimulation(start_time))
    result = state(env)
    all(isfinite, result) || throw(UnstableSimulation(start_time))
    return result
end

const _MOTION_NPZ_EXPORT = raw"""
import sys, struct
import numpy as np
path, destination, target_fps, *arguments = sys.argv[1:]
separator = arguments.index('--source-order')
names, supplied_order = arguments[:separator], arguments[separator+1:]
target_fps = float(target_fps)
with np.load(path, allow_pickle=False) as data:
    if 'fps' not in data:
        raise ValueError('Motion archive must specify fps')
    fps = float(np.asarray(data['fps']).reshape(-1)[0])
    if not np.isfinite(fps) or abs(fps - target_fps) > 1e-3:
        raise ValueError(f'Motion fps {fps} must match control fps {target_fps}; resample before loading')
    joints = np.asarray(data['joint_pos'], dtype=np.float32)
    velocities = np.asarray(data['joint_vel'], dtype=np.float32)
    if 'joint_names' in data:
        source_names = [str(n.decode() if isinstance(n, bytes) else n) for n in data['joint_names']]
    elif supplied_order:
        source_names = supplied_order
    else:
        raise ValueError('Motion has no joint_names. Set joint_order=env.joint_names explicitly if this archive uses MuJoCo model order')
    if len(set(source_names)) != len(source_names) or set(source_names) != set(names):
        raise ValueError('Motion joint names must match robot joints exactly')
    order = [source_names.index(n) for n in names]
    joints, velocities = joints[:, order], velocities[:, order]
    if 'root_pos_w' in data:
        root = [data[k] for k in ('root_pos_w', 'root_quat_w', 'root_lin_vel_w', 'root_ang_vel_w')]
    else:
        # mjlab motion archives store the floating root as body zero.
        if 'body_names' in data and str(data['body_names'][0]) not in ('pelvis', 'root', 'base_link'):
            raise ValueError('Expected floating root at body index zero')
        root = [data[k][:, 0, :] for k in ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')]
    positions, quaternions, linear, angular = root
    count = joints.shape[0]
    if joints.ndim != 2 or velocities.shape != joints.shape or count < 2:
        raise ValueError('Motion needs at least two frames and matching joint_pos/joint_vel matrices')
    for values, width in zip(root, (3, 4, 3, 3)):
        if values.shape != (count, width):
            raise ValueError('Root motion arrays have inconsistent shapes')
    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    if np.any(norms < 1e-6):
        raise ValueError('Motion quaternion has zero norm')
    quaternions = quaternions / norms
    state = np.concatenate((positions, quaternions, joints, linear, angular, velocities), axis=1).astype('<f4')
    if not np.isfinite(state).all():
        raise ValueError('Motion contains nonfinite values')
    with open(destination, 'wb') as output:
        output.write(struct.pack('<II', state.shape[1], count))
        output.write(state.tobytes(order='C'))
"""

"""
    load_motion(path, env; python=get(ENV, "PYTHON", "python3"), joint_order=nothing)

Import an official mjlab NPZ motion as a `state_dimension × frames` Float32
matrix. NumPy is invoked once for archive decoding. Simulation and learning use
Julia thereafter. The archive must have the environment's control frequency and
world-frame root velocities with scalar-first (wxyz) quaternions. `joint_names`
metadata is used to reorder columns. For legacy archives without names, supply
their joint order explicitly via `joint_order`.
"""
function load_motion(path::AbstractString, env::MuJoCoEnv;
                     python=get(ENV, "PYTHON", "python3"), joint_order=nothing)
    isfile(path) || throw(ArgumentError("Motion file does not exist: $path"))
    directory = mktempdir()
    try
        destination = joinpath(directory, "motion.bin")
        supplied_order = joint_order === nothing ? String[] : String.(joint_order)
        run(`$python -c $_MOTION_NPZ_EXPORT $path $destination $(1 / env.task.dt) $(env.joint_names) --source-order $supplied_order`)
        matrix = open(destination, "r") do io
            dimensions, frames = Int(ltoh(read(io, UInt32))), Int(ltoh(read(io, UInt32)))
            dimensions == 13 + 2env.task.joints || throw(DimensionMismatch("Motion joint count does not match robot"))
            values = Vector{Float32}(undef, dimensions * frames)
            read!(io, values)
            eof(io) || throw(ArgumentError("Invalid motion conversion length"))
            reshape(values, dimensions, frames)
        end
        return matrix
    finally
        rm(directory; recursive=true, force=true)
    end
end
