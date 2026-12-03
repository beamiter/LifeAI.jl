# G1 2.5D geometry adapted from ETH Zurich's Terrain-Grounded Imagination
# (MIT), tgi/src/tgi/mdp/{heightmap,terrain,mdp}.py, revision
# ac75a3233f4fcdffb9d677be9d7284fb801a7619.

"""A fixed world-Z heightfield, indexed as X × Y with a common XY spacing."""
struct HeightMap{T<:AbstractFloat}
    heights::Matrix{T}
    origin_xy::NTuple{2,T}
    resolution::T
    lava::Union{Nothing,Matrix{T}}
    support::Union{Nothing,Matrix{T}}
    edge::Union{Nothing,Matrix{T}}
end

function HeightMap(heights::AbstractMatrix{<:Real}, origin_xy, resolution::Real;
                   lava=nothing, support=nothing, edge=nothing)
    all(>=(2), size(heights)) || throw(ArgumentError("heightmap needs at least two cells per axis"))
    length(origin_xy) == 2 || throw(DimensionMismatch("heightmap origin must contain X and Y"))
    T = eltype(heights) <: AbstractFloat ? promote_type(Float32, eltype(heights)) : Float32
    z, origin, spacing = Matrix{T}(heights), (T(origin_xy[1]), T(origin_xy[2])), T(resolution)
    all(isfinite, z) && all(isfinite, origin) && isfinite(spacing) && spacing > 0 ||
        throw(ArgumentError("heightmap heights, origin and positive resolution must be finite"))
    function field(values)
        values === nothing && return nothing
        size(values) == size(z) || throw(DimensionMismatch("heightmap fields must match the height grid"))
        data = Matrix{T}(values)
        all(x -> 0 <= x <= 1, data) || throw(ArgumentError("heightmap fields must be in [0, 1]"))
        return data
    end
    return HeightMap(z, origin, spacing, field(lava), field(support), field(edge))
end

HeightMap(heights::AbstractMatrix; origin_xy=(0, 0), resolution=0.04f0, kwargs...) =
    HeightMap(heights, origin_xy, resolution; kwargs...)

function _terrain_xy(xy::AbstractVector)
    length(xy) == 2 || throw(DimensionMismatch("terrain points must have two XY coordinates"))
    return xy[1], xy[2]
end

function _terrain_xy(xy::AbstractArray)
    size(xy, 1) == 2 || throw(DimensionMismatch("terrain points must have two XY coordinates"))
    return selectdim(xy, 1, 1), selectdim(xy, 1, 2)
end

function _terrain_cells(map, xy)
    x, y = _terrain_xy(xy)
    return (x .- map.origin_xy[1]) ./ map.resolution, (y .- map.origin_xy[2]) ./ map.resolution
end

function _terrain_bilinear(field, map, xy)
    x, y = _terrain_cells(map, xy)
    nx, ny = size(field)
    limit = typeof(map.resolution)(1.001)
    u, v = clamp.(x, 0, nx - limit), clamp.(y, 0, ny - limit)
    i, j, h00, h10, h01, h11 = Zygote.ignore() do
        i, j = floor.(Int, u), floor.(Int, v)
        grid = Ref(field)
        return i, j, getindex.(grid, i .+ 1, j .+ 1), getindex.(grid, i .+ 2, j .+ 1),
               getindex.(grid, i .+ 1, j .+ 2), getindex.(grid, i .+ 2, j .+ 2)
    end
    a, b = u .- i, v .- j
    low = h00 .* (1 .- a) .+ h10 .* a
    high = h01 .* (1 .- a) .+ h11 .* a
    return low .* (1 .- b) .+ high .* b
end

"""Bilinear terrain elevation at a point or a 2 × … array of world XY points."""
terrain_height(map::HeightMap, xy::AbstractArray) = _terrain_bilinear(map.heights, map, xy)

"""Uninterpolated elevation, used by the G1 foothold observation and sole support metric."""
function terrain_height_nearest(map::HeightMap, xy::AbstractArray)
    return Zygote.ignore() do
        x, y = _terrain_cells(map, xy)
        nx, ny = size(map.heights)
        i = round.(Int, clamp.(x, 0, nx - 1)) .+ 1
        j = round.(Int, clamp.(y, 0, ny - 1)) .+ 1
        getindex.(Ref(map.heights), i, j)
    end
end

function _terrain_field(field, map, xy, default)
    field === nothing || return _terrain_bilinear(field, map, xy)
    x, _ = _terrain_xy(xy)
    return zero.(x) .+ default
end

terrain_support(map::HeightMap, xy::AbstractArray) = _terrain_field(map.support, map, xy, one(map.resolution))
terrain_lava(map::HeightMap, xy::AbstractArray) = _terrain_field(map.lava, map, xy, zero(map.resolution))
terrain_edge(map::HeightMap, xy::AbstractArray) = _terrain_field(map.edge, map, xy, zero(map.resolution))

function _terrain_pool(field, radius, reducer)
    nx, ny = size(field)
    along_x = [reducer(view(field, max(1, i - radius):min(nx, i + radius), j))
               for i in 1:nx, j in 1:ny]
    return [reducer(view(along_x, i, max(1, j - radius):min(ny, j + radius)))
            for i in 1:nx, j in 1:ny]
end

"""Build the G1 Gaussian-smoothed field of supportable terrain and exclude lava cells."""
function terrain_support_field(map::HeightMap{T}; window=0.5, hole_depth=0.25, sigma=0.05) where {T}
    all(x -> isfinite(x) && x > 0, (window, hole_depth, sigma)) ||
        throw(ArgumentError("support field window, hole depth and smoothing must be finite and positive"))
    radius = max(3, round(Int, window / map.resolution) | 1) ÷ 2
    local_top = _terrain_pool(map.heights, radius, maximum)
    support = T.(map.heights .> local_top .- T(hole_depth))
    map.lava === nothing || (support .*= 1 .- map.lava)
    radius = max(1, round(Int, 3sigma / map.resolution))
    offsets = -radius:radius
    weights = exp.(-T(0.5) .* (T.(offsets) .* (map.resolution / T(sigma))).^2)
    weights ./= sum(weights)
    nx, ny = size(support)
    along_x = [sum(weights[k] * support[clamp(i + offset, 1, nx), j]
                   for (k, offset) in enumerate(offsets)) for i in 1:nx, j in 1:ny]
    values = [sum(weights[k] * along_x[i, clamp(j + offset, 1, ny)]
                  for (k, offset) in enumerate(offsets)) for i in 1:nx, j in 1:ny]
    return clamp.(values, zero(T), one(T))
end

function _terrain_edge_field(map::HeightMap{T}) where {T}
    radius = max(1, round(Int, T(0.04) / map.resolution))
    top = _terrain_pool(map.heights, radius, maximum)
    bottom = _terrain_pool(map.heights, radius, minimum)
    return T.(top .- bottom .> T(0.03))
end

"""Terrain queries and yaw-aligned scan grids for the 2.5D Unitree G1 task."""
struct TerrainFeatures{T<:AbstractFloat}
    map::HeightMap{T}
    foot_grid::Matrix{T}
    base_grid::Matrix{T}
    critic_grid::Matrix{T}
    hole_grid::Matrix{T}
end

function _terrain_grid(T, x0, x1, nx, y0, y1, ny)
    xs = range(T(x0), T(x1); length=nx)
    ys = range(T(y0), T(y1); length=ny)
    return hcat((T[x, y, 0] for x in xs for y in ys)...)
end

function TerrainFeatures(map::HeightMap{T}; build_support=true, build_edge=true) where {T}
    support = map.support === nothing && build_support ? terrain_support_field(map) : map.support
    edge = map.edge === nothing && build_edge ? _terrain_edge_field(map) : map.edge
    prepared = HeightMap(map.heights, map.origin_xy, map.resolution, map.lava, support, edge)
    return TerrainFeatures(prepared,
        _terrain_grid(T, -0.1, 0.1, 5, -0.04, 0.04, 3),
        _terrain_grid(T, -0.3, 0.9, 7, -0.4, 0.4, 5),
        _terrain_grid(T, -0.5, 0.9, 8, -0.4, 0.4, 5),
        _terrain_grid(T, -0.3, 0.3, 5, -0.3, 0.3, 5))
end

function _terrain_pose_check(p, q)
    size(p, 1) == 3 && size(q, 1) == 4 && size(p)[2:end] == size(q)[2:end] ||
        throw(DimensionMismatch("terrain queries require matching XYZ and scalar-first quaternion poses"))
    return nothing
end

@views function _terrain_grid_points(p, q, grid)
    yaw = reshape(SuperMimic._sm_yaw(q), 4, 1, :)
    points = reshape(p, 3, 1, :) .+ SuperMimic._sm_rotate(yaw, reshape(grid, 3, :, 1))
    return points[1:2, :, :]
end

function _sole_grid_points(terrain, p, q)
    _terrain_pose_check(p, q)
    size(p, 2) == 2 || throw(DimensionMismatch("G1 terrain features require two sole sites"))
    return _terrain_grid_points(reshape(p, 3, :), reshape(q, 4, :), terrain.foot_grid)
end

function _terrain_extreme(samples, select)
    indices = Zygote.ignore() do
        rows = size(samples, 1)
        [select(view(samples, :, j)) + (j - 1) * rows for j in axes(samples, 2)]
    end
    return samples[indices]
end

"""
    world_model_terrain(terrain, pelvis_p, pelvis_q, foot_p, foot_q)

Evaluate current-state terrain around the pelvis and the two sole sites.
Pelvis poses are 3 × batch and 4 × batch, and foot poses add a left/right axis
before the batch axis. The 68 features are pelvis clearance, 35 pelvis-relative
heights, left/right center clearance, then 15 center-relative heights per sole.
The other fields are 2 × batch, ordered left then right.
"""
@views function world_model_terrain(terrain::TerrainFeatures, pelvis_p::AbstractMatrix, pelvis_q::AbstractMatrix,
                                   foot_p::AbstractArray{<:Real,3}, foot_q::AbstractArray{<:Real,3})
    _terrain_pose_check(pelvis_p, pelvis_q)
    batch = size(pelvis_p, 2)
    size(foot_p, 3) == batch || throw(DimensionMismatch("pelvis and sole batches must match"))
    map = terrain.map
    base_h = terrain_height(map, pelvis_p[1:2, :])
    base_clearance = pelvis_p[3:3, :] .- reshape(base_h, 1, :)
    base_xy = _terrain_grid_points(pelvis_p, pelvis_q, terrain.base_grid)
    base = clamp.(terrain_height(map, base_xy) .- reshape(base_h, 1, :), -1, 1)

    foot_xy = _sole_grid_points(terrain, foot_p, foot_q)
    heights = terrain_height(map, foot_xy)
    center = (size(heights, 1) + 1) ÷ 2
    center_h = heights[center:center, :]
    clearance = reshape(foot_p[3, :, :], 2, batch) .- reshape(center_h, 2, batch)
    relative = clamp.(heights .- center_h, -1, 1)
    features = vcat(base_clearance, base, clearance, reshape(relative, :, batch))

    deviation = relative .- mean(relative; dims=1)
    variance = sum(abs2, deviation; dims=1) ./ (size(relative, 1) - 1)
    safe_variance = ifelse.(variance .> 0, variance, one(eltype(variance)))
    roughness = reshape(ifelse.(variance .> 0, sqrt.(safe_variance), zero(eltype(variance))), 2, batch)
    # Nearest heights preserve sharp stone rims in the forward pass. The
    # straight-through estimator supplies the bilinear coordinate gradient.
    exact_correction = Zygote.ignore() do
        nearest = terrain_height_nearest(map, foot_xy)
        clamp.(nearest .- nearest[center:center, :], -1, 1) .- relative
    end
    offset = typeof(map.resolution)(0.03)
    width = typeof(map.resolution)(0.01)
    unsupported = reshape(mean(NNlib.sigmoid.((abs.(relative .+ exact_correction) .- offset) ./ width); dims=1),
                          2, batch)
    support_deficit = 1 .- reshape(mean(terrain_support(map, foot_xy); dims=1), 2, batch)
    return (; features, clearance, roughness, unsupported, support_deficit)
end

"""Pelvis height above the highest terrain point in its yaw-aligned near field."""
@views function hole_margin(terrain::TerrainFeatures, pelvis_p::AbstractMatrix, pelvis_q::AbstractMatrix)
    _terrain_pose_check(pelvis_p, pelvis_q)
    xy = _terrain_grid_points(pelvis_p, pelvis_q, terrain.hole_grid)
    return pelvis_p[3:3, :] .- reshape(_terrain_extreme(terrain_height(terrain.map, xy), argmax), 1, :)
end

"""The critic's 40 pelvis-relative heights on an 8 × 5 yaw-aligned scan."""
@views function critic_terrain_scan(terrain::TerrainFeatures, pelvis_p::AbstractMatrix, pelvis_q::AbstractMatrix)
    _terrain_pose_check(pelvis_p, pelvis_q)
    xy = _terrain_grid_points(pelvis_p, pelvis_q, terrain.critic_grid)
    return clamp.(pelvis_p[3:3, :] .- terrain_height(terrain.map, xy) .- 0.75f0, -1, 1)
end

"""Sole-center gap to the highest terrain under each foot, with world-up normals."""
@views function foot_contact_geometry(terrain::TerrainFeatures, foot_p::AbstractArray{<:Real,3},
                                     foot_q::AbstractArray{<:Real,3})
    xy = _sole_grid_points(terrain, foot_p, foot_q)
    top = _terrain_extreme(terrain_height(terrain.map, xy), argmax)
    gap = foot_p[3, :, :] .- reshape(top, size(foot_p, 2), :)
    normal = vcat(zero.(foot_p[1:2, :, :]), one.(foot_p[3:3, :, :]))
    return (; gap, normal, position=foot_p, quaternion=foot_q)
end

"""Minimum tilted-sole clearance, clipped gap variance, and edge share for the reward."""
function sole_terrain_context(terrain::TerrainFeatures, foot_p::AbstractArray{<:Real,3},
                              foot_q::AbstractArray{<:Real,3})
    xy = _sole_grid_points(terrain, foot_p, foot_q)
    batch = size(foot_p, 3)
    offsets = SuperMimic._sm_rotate(reshape(foot_q, 4, 1, :), reshape(terrain.foot_grid, 3, :, 1))
    gap = reshape(view(foot_p, 3, :, :), 1, :) .+ view(offsets, 3, :, :) .- terrain_height(terrain.map, xy)
    min_clearance = reshape(_terrain_extreme(gap, argmin), 2, batch)
    deviation = clamp.(gap .- mean(gap; dims=1), -0.05f0, 0.05f0)
    variance = reshape(mean(abs2, deviation; dims=1), 2, batch)
    edge_share = reshape(mean(terrain_edge(terrain.map, xy); dims=1), 2, batch)
    return (; min_clearance, variance, edge_share)
end
