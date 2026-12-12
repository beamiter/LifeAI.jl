# One group per token and sparse layer, with the shared expert last. Only
# scratch is retained. Weights, routing factors and the result belong to the call.
function _flint_expert_workspace(hidden, widths, projections)
    gate_up = ntuple(2length(widths)) do i
        CUDA.CuArray{Float32}(undef, projections[cld(i,2)][1].padded_m, 1)
    end
    down = map(p -> CUDA.CuArray{Float32}(undef, p[3].padded_m, 1), projections)
    packed = map(p -> CUDA.CuArray{UInt8}(undef, p[3].padded_k ÷ 2, 1), projections)
    scales = map(p -> CUDA.zeros(UInt8, 128 * 4 * cld(p[3].padded_k, 64)), projections)
    scalars = map(_ -> CUDA.CuArray{Float32}(undef, 4), projections)
    sm120 = hidden == 2048 && widths == (512,512,512,512,512,512,1024) &&
        CUDA.capability(CUDA.device()) == v"12.0" && CUDA.compiler_version() >= v"12.8"
    return _FlintExpertWorkspace(hidden, widths, sm120, gate_up, down, packed, scales, scalars)
end

# One block owns one expert's entire activation. Overwrite its dead gate,
# reduce only logical rows and pack the down projection in the same launch.
function _flint_expert_pack_kernel!(packed, scales, scalars, gate_up, widths, weight_scales)
    expert = CUDA.blockIdx().x
    thread = CUDA.threadIdx().x
    @inbounds begin
        gate, up = _flint_select_arg(gate_up, 2expert-1), _flint_select_arg(gate_up, 2expert)
        width, weight_scale = _flint_select_arg(widths, expert), _flint_select_arg(weight_scales, expert)
        payload = _flint_select_arg(packed, expert)
        blocks = _flint_select_arg(scales, expert)
        params = _flint_select_arg(scalars, expert)
    end
    row = thread
    while row <= width
        @inbounds begin
            value = gate[row]
            gate[row] = (value / (1f0 + exp(-value))) * up[row]
        end
        row += CUDA.blockDim().x
    end
    # The reduction reads back the same rows each thread wrote. Its block
    # barriers also make every row visible before the packing pass.
    maximum_value = _native_fp4_decode_amax(gate, width)
    if thread == 1
        _native_fp4_decode_set_scalars!(params, maximum_value, weight_scale)
    end
    CUDA.sync_threads()
    padded_k = 2length(payload)
    block = thread - 1
    while block < padded_k ÷ 16
        _native_fp4_pack_block!(payload, blocks, params, gate, padded_k, width, block)
        block += CUDA.blockDim().x
    end
    return
end

function _flint_expert_group!(scratch::_FlintExpertWorkspace{N}, projections, x, factors, context, stream, gate) where N
    weights = ntuple(i -> projections[cld(i,2)][isodd(i) ? 1 : 2], 2N)
    grouped = _flint_use_grouped_decode(scratch, projections)
    if grouped
        _flint_sm120_gate_up!(scratch, weights, x, context)
    else
        _native_fp4_decode_multi!(scratch.gate_up, weights, x, context, stream; check_finite=false)
    end
    weight_scales = map(p -> p[3].weight.global_scale, projections)
    CUDA.@cuda threads=256 blocks=N _flint_expert_pack_kernel!(
        scratch.packed, scratch.scales, scratch.scalars, scratch.gate_up, scratch.widths, weight_scales)
    if grouped
        _flint_sm120_down!(scratch, projections)
    else
        for i in 1:N
            _native_fp4_decode_matmul!(scratch.down[i], projections[i][3], context, stream,
                scratch.packed[i], scratch.scales[i], pointer(scratch.scalars[i],1), pointer(scratch.scalars[i],2))
        end
    end
    # The forward consumes its private branch before the next layer. Direct
    # callers still receive independent results, including for padded weights.
    output = gate === nothing ? nothing : gate.branch
    result = LifeAI._flint_merge_decode_experts(last(scratch.down), Base.front(scratch.down), factors; output)
    return size(result,1) == scratch.hidden ? result : result[1:scratch.hidden, :]
end

function LifeAI._flint_decode_experts(projections::NTuple{N,NTuple{3,CUDANVFP4Weight}},
        x::CUDA.CuMatrix{Float32}, factors::NTuple{K,Float32}; gate=nothing) where {N,K}
    2 <= N <= 8 && K == N-1 || throw(ArgumentError("expected one to seven routed experts and one shared expert"))
    size(x,2) == 1 || throw(ArgumentError("Flint expert decode expects one token"))
    hidden = size(x,1)
    device = CUDA.context()
    CUDA.context(x) == device || throw(ArgumentError("Flint input belongs to another CUDA context"))
    return lock(_FP4_GLOBAL_LOCK) do
        widths = map(projections) do (gate, up, down)
            for weight in (gate, up, down)
                weight.closed && throw(ArgumentError("native NVFP4 weight is closed"))
                weight.context == device || throw(ArgumentError("Flint expert belongs to another CUDA context"))
            end
            width = size(gate,1)
            size(gate,2) == hidden && size(up) == (width, hidden) && size(down) == (hidden, width) ||
                throw(DimensionMismatch("incompatible Flint expert projection dimensions"))
            width
        end
        context = _native_fp4_context()
        stream = _native_fp4_acquire_stream!(context)
        scratch = context.experts
        if scratch === nothing || scratch.hidden != hidden || scratch.widths != widths
            scratch = _flint_expert_workspace(hidden, widths, projections)
            context.experts = scratch
        end
        _flint_expert_group!(scratch, projections, x, factors, context, stream, gate)
    end
end
