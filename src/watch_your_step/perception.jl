# Raw observation layout from the official Watch Your Step Unitree G1 environment.
# https://github.com/leggedrobotics/foothold-prediction-model/blob/284555bddc9ef4817d82be0a3f6491fbe7a32af4/fpm/env_cfg.py

function _wys_check_vector(values, count, name)
    values isa Union{AbstractVector,Tuple} && length(values) == count ||
        throw(DimensionMismatch("$name must contain exactly $count values"))
    all(value -> value isa Real && !(value isa Bool) && isfinite(value), values) ||
        throw(ArgumentError("$name must contain finite real values"))
    return nothing
end

"""
    foothold_state(base_lin_vel_b, base_ang_vel_b, projected_gravity_b,
                   velocity_command, joint_pos_rel, joint_vel_rel)

Assemble the official 70-feature G1 foothold prediction input. The first four
blocks contain three values each in the robot base frame, followed by the 29
relative positions and 29 relative velocities in the policy's joint order.
Pass unscaled velocities. The actor's own angular and joint velocity scales
do not apply to the foothold predictor.
"""
function foothold_state(base_lin_vel_b, base_ang_vel_b, projected_gravity_b,
                        velocity_command, joint_pos_rel, joint_vel_rel)
    for (values, count, name) in (
        (base_lin_vel_b, 3, "base linear velocity"),
        (base_ang_vel_b, 3, "base angular velocity"),
        (projected_gravity_b, 3, "projected gravity"),
        (velocity_command, 3, "velocity command"),
        (joint_pos_rel, 29, "relative joint positions"),
        (joint_vel_rel, 29, "relative joint velocities"),
    )
        _wys_check_vector(values, count, name)
    end
    blocks = (base_lin_vel_b, base_ang_vel_b, projected_gravity_b,
        velocity_command, joint_pos_rel, joint_vel_rel)
    result = Float32[value for values in blocks for value in values]
    all(isfinite, result) || throw(ArgumentError("foothold state exceeds Float32 range"))
    return result
end

@inline function _wys_rotate(q, v)
    w, x, y, z = q
    vx, vy, vz = v
    a = 2 * (y * vz - z * vy)
    b = 2 * (z * vx - x * vz)
    c = 2 * (x * vy - y * vx)
    return (vx + w * a + (y * c - z * b),
            vy + w * b + (z * a - x * c),
            vz + w * c + (x * b - y * a))
end

function _wys_quaternion(values, ::Type{T}, name) where {T}
    _wys_check_vector(values, 4, name)
    q = map(T, Tuple(values))
    magnitude_squared = sum(abs2, q)
    isapprox(magnitude_squared, one(T); rtol=T(1e-4)) ||
        throw(ArgumentError("$name must be a unit quaternion in scalar-first order"))
    return q, magnitude_squared
end

"""
    foothold_scan(footholds_b, ray_hit_z_w;
                  root_pos_w, root_quat_w, sensor_pos_w, sensor_quat_w,
                  scan_resolution=0.05, scan_size=(1.6, 1.0), patch_size=7,
                  xy_drift=(0.0, 0.0), z_drift=0.0)

Sample two terrain patches using the official Watch Your Step ray-grid
convention. Supply the predicted base-frame coordinates as
`[x₁, y₁, x₂, y₂]` or as two matrix rows. The ray input is a vector of hit Z
coordinates in world space, with X varying fastest, or an X-by-Y matrix.
Both poses use world coordinates and scalar-first quaternions.

The default 102 features are the first foothold's XY and its 49 relative
heights followed by the second foothold's XY and its 49 relative heights.
Within each patch Y runs fastest. Heights are `sensor_z - hit_z - 0.5`
with nonfinite hit values replaced by zero. Apply a recorded episode's
sensor drift using `xy_drift` and `z_drift`. The actor can clip or augment
the returned observation separately.
"""
function foothold_scan(footholds_b, ray_hit_z_w::Union{AbstractVector{<:Real},AbstractMatrix{<:Real}};
                       root_pos_w, root_quat_w, sensor_pos_w, sensor_quat_w,
                       scan_resolution=0.05, scan_size=(1.6, 1.0), patch_size::Integer=7,
                       xy_drift=(0.0, 0.0), z_drift=0.0)
    Base.require_one_based_indexing(ray_hit_z_w)
    predictions = if footholds_b isa AbstractMatrix
        Base.require_one_based_indexing(footholds_b)
        size(footholds_b) == (2, 2) || throw(DimensionMismatch("expected two planar footholds as rows"))
        (footholds_b[1, 1], footholds_b[1, 2], footholds_b[2, 1], footholds_b[2, 2])
    else
        footholds_b
    end
    _wys_check_vector(predictions, 4, "predicted footholds")
    _wys_check_vector(root_pos_w, 3, "root position")
    _wys_check_vector(sensor_pos_w, 3, "sensor position")
    _wys_check_vector(xy_drift, 2, "XY drift")
    _wys_check_vector(scan_size, 2, "scan size")
    scan_resolution isa Real && !(scan_resolution isa Bool) &&
        isfinite(scan_resolution) && scan_resolution > 0 ||
        throw(ArgumentError("scan resolution must be finite and positive"))
    all(>(0), scan_size) || throw(ArgumentError("scan dimensions must be positive"))
    z_drift isa Real && !(z_drift isa Bool) && isfinite(z_drift) ||
        throw(ArgumentError("Z drift must be a finite real value"))
    !(patch_size isa Bool) && patch_size > 0 || throw(ArgumentError("patch size must be positive"))
    intervals_x = first(scan_size) / scan_resolution
    intervals_y = last(scan_size) / scan_resolution
    intervals_x < typemax(Int) && intervals_y < typemax(Int) ||
        throw(ArgumentError("scan dimensions exceed the supported ray grid"))
    nx = trunc(Int, intervals_x) + 1
    ny = trunc(Int, intervals_y) + 1
    grid_size = ray_hit_z_w isa AbstractVector ? (Base.checked_mul(nx, ny),) : (nx, ny)
    size(ray_hit_z_w) == grid_size || throw(DimensionMismatch("ray hit grid must have size $grid_size"))

    dtype = promote_type(Float32, eltype(predictions), eltype(ray_hit_z_w), eltype(root_pos_w),
                         eltype(sensor_pos_w), eltype(root_quat_w), eltype(sensor_quat_w))
    T = isconcretetype(dtype) && dtype <: AbstractFloat ? dtype : Float64
    root_q, _ = _wys_quaternion(root_quat_w, T, "root orientation")
    sensor_q, sensor_norm2 = _wys_quaternion(sensor_quat_w, T, "sensor orientation")
    w, x, y, z = sensor_q
    sensor_q_inv = (w / sensor_norm2, -x / sensor_norm2, -y / sensor_norm2, -z / sensor_norm2)
    root_x, root_y, root_z = map(T, Tuple(root_pos_w))
    sensor_x, sensor_y, sensor_z = map(T, Tuple(sensor_pos_w))
    drift_x, drift_y = map(T, Tuple(xy_drift))
    vertical_drift = T(z_drift)
    resolution = T(scan_resolution)
    origin_x = -T(first(scan_size) / 2)
    origin_y = -T(last(scan_size) / 2)
    half_width = patch_size ÷ 2
    offsets = -half_width:(patch_size - half_width - 1)
    patch_cells = Base.checked_mul(patch_size, patch_size)
    output = Vector{T}(undef, Base.checked_mul(2, Base.checked_add(2, patch_cells)))
    next_output = 1
    for foot in 1:2
        px = T(predictions[firstindex(predictions) + 2 * foot - 2])
        py = T(predictions[firstindex(predictions) + 2 * foot - 1])
        tx, ty, tz = _wys_rotate(root_q, (px, py, zero(T)))
        delta = ((root_x + tx) - sensor_x, (root_y + ty) - sensor_y, (root_z + tz) - sensor_z)
        local_x, local_y, _ = _wys_rotate(sensor_q_inv, delta)
        anchor_x = round(((local_x + drift_x) - origin_x) / resolution)
        anchor_y = round(((local_y + drift_y) - origin_y) / resolution)
        isfinite(anchor_x) && isfinite(anchor_y) ||
            throw(ArgumentError("foot projection must produce finite scan coordinates"))
        output[next_output] = px
        output[next_output + 1] = py
        next_output += 2
        for dx in offsets, dy in offsets
            ix = Int(clamp(anchor_x + dx, 0, nx - 1))
            iy = Int(clamp(anchor_y + dy, 0, ny - 1))
            hit_z = ray_hit_z_w[1 + iy * nx + ix]
            height = (sensor_z - (isfinite(hit_z) ? T(hit_z) : zero(T))) - T(0.5)
            output[next_output] = iszero(vertical_drift) ? height : height + vertical_drift
            next_output += 1
        end
    end
    return output
end
