# Explicit opt-in: only the fixed native Flint geometry is supported. Device
# addresses are never serialized. The parameter snapshot owns every allocation
# addressed by the device table, even while a caller holds the original bundle.
struct _FlintProjectionAddress
    packed::UInt64
    scales::UInt64
    global_scale::Float32
end

const _FlintExpertTriple = NTuple{3,CUDANVFP4Weight}

struct _FlintDeviceParameters{T,C} <: AbstractDict{String,Any}
    model::LifeAI.FlintConfig
    tensors::Dict{String,Any}
    table::T
    groups::Vector{Vector{_FlintExpertTriple}}
    slots::Vector{Int}
    owners::Vector{CUDA.CuArray}
    context::C
    checked_epoch::Base.RefValue{UInt64}
end

Base.getindex(p::_FlintDeviceParameters, name) = p.tensors[name]
Base.get(p::_FlintDeviceParameters, name, default) = get(p.tensors, name, default)
Base.haskey(p::_FlintDeviceParameters, name) = haskey(p.tensors, name)
Base.length(p::_FlintDeviceParameters) = length(p.tensors)
Base.iterate(p::_FlintDeviceParameters, state...) = iterate(p.tensors, state...)
Base.copy(p::_FlintDeviceParameters) = copy(p.tensors)
Base.setindex!(p::_FlintDeviceParameters, value, key) =
    throw(ArgumentError("Flint device routing parameters are read-only; copy the map for host routing"))
Base.delete!(p::_FlintDeviceParameters, key) =
    throw(ArgumentError("Flint device routing parameters are read-only; copy the map for host routing"))

function _flint_projection_address!(owners, weight, m, k, device)
    weight isa CUDANVFP4Weight && weight.grouped_decode && !weight.closed ||
        throw(ArgumentError("Flint device routing needs open, grouped native NVFP4 experts"))
    weight.context == CUDA.context(weight.packed) == CUDA.context(weight.scales) == device ||
        throw(ArgumentError("Flint device routing context mismatch"))
    size(weight) == (m,k) && size(weight.packed) == (k÷2,m) && length(weight.scales) == m*(k÷16) ||
        throw(DimensionMismatch("Flint device routing projection geometry mismatch"))
    push!(owners, weight.packed, weight.scales)
    return _FlintProjectionAddress(UInt64(pointer(weight.packed)), UInt64(pointer(weight.scales)),
        weight.weight.global_scale)
end

function LifeAI._flint_device_parameters(model, parameters, probe::CUDANVFP4Weight)
    (model.hidden_size, model.num_experts, model.num_experts_per_tok,
        model.moe_intermediate_size, model.shared_expert_intermediate_size) ==
        (2048,256,6,512,1024) || throw(ArgumentError("unsupported Flint device routing geometry"))
    CUDA.capability(CUDA.device()) == v"12.0" && CUDA.compiler_version() >= v"12.8" ||
        throw(ArgumentError("Flint device routing requires SM120 and CUDA compiler 12.8 or later"))
    device = CUDA.context()
    probe.context == device && !probe.closed || throw(ArgumentError("invalid Flint projection context"))
    if parameters isa _FlintDeviceParameters
        parameters.model === model && parameters.context == device ||
            throw(ArgumentError("Flint routing table belongs to a different model or context"))
        lock(_FP4_GLOBAL_LOCK) do
            _flint_check_owners!(parameters, _native_fp4_context())
        end
        return parameters
    end
    layers = findall(i -> LifeAI.flint_is_sparse(model,i), 1:model.num_hidden_layers)
    isempty(layers) && throw(ArgumentError("Flint device routing requires sparse layers"))
    tensors = Dict{String,Any}(parameters)
    owners = CUDA.CuArray[]
    slots = zeros(Int,model.num_hidden_layers)
    table = Matrix{NTuple{3,_FlintProjectionAddress}}(undef,257,length(layers))
    groups = Vector{_FlintExpertTriple}[]
    return lock(_FP4_GLOBAL_LOCK) do
        for (slot, layer) in enumerate(layers)
            slots[layer] = slot
            prefix = "model.layers.$(layer-1).mlp."
            gate = tensors[prefix*"gate.weight"]
            gate isa CUDA.CuMatrix{Float32} && size(gate) == (256,2048) && CUDA.context(gate) == device ||
                throw(ArgumentError("Flint device routing requires a 256 by 2048 Float32 CUDA gate"))
            group = _FlintExpertTriple[]
            for i in 1:257
                width = i == 257 ? 1024 : 512
                base = prefix * (i == 257 ? "shared_expert." : "experts.$(i-1).")
                g, u, d = (tensors[base*name*"_proj.weight"] for name in ("gate","up","down"))
                table[i,slot] = (_flint_projection_address!(owners, g, width, 2048, device),
                    _flint_projection_address!(owners, u, width, 2048, device),
                    _flint_projection_address!(owners, d, 2048, width, device))
                push!(group, (g,u,d))
            end
            push!(groups, group)
        end
        device_table = CUDA.CuArray(table)
        CUDA.synchronize()
        epoch = _native_fp4_context().close_epoch
        _FlintDeviceParameters(model,tensors,device_table,groups,slots,owners,device,Ref(epoch))
    end
end

# Match Julia's CPU exp implementation instead of the device exp approximation.
# Its final Float32 rounding controls ties, including sigmoid saturation.
@inline function _flint_route_exp(x::Float32)
    x > 89f0 && return Inf32
    x < -104f0 && return 0f0
    return Base.Math.exp_impl(x, Val(:ℯ))
end
@inline _flint_route_sigmoid(x::Float32) = 1f0 / (1f0 + _flint_route_exp(-x))

function _flint_route_kernel!(ids, factors, logits, normalize, first_slot)
    lane = CUDA.threadIdx().x
    token = CUDA.blockIdx().x
    slot = first_slot + token - 1
    full = 0xffffffff
    raw = ntuple(Val(8)) do i
        @inbounds logits[lane+32*(i-1),token]
    end
    valid = CUDA.vote_all_sync(full, all(isfinite, raw))
    if !valid
        if lane == 1
            # Zero is an error sentinel. The projection kernels use valid
            # in-range rows until the host checks all layers at commit time.
            for rank in 1:6
                @inbounds ids[rank,slot], factors[rank,token] = Int32(rank-1), 0f0
            end
        end
        return
    end
    scores = map(_flint_route_sigmoid, raw)
    used = UInt32(0)
    total = 0f0
    for rank in Int32(1):Int32(6)
        best = -1f0
        index = typemax(Int32)
        Base.Cartesian.@nexprs 8 i -> begin
            if iszero(used & (UInt32(1) << (i-1))) && scores[i] > best
                best = scores[i]
                index = lane + Int32(32*(i-1))
            end
        end
        for offset in (16,8,4,2,1)
            v = CUDA.shfl_down_sync(full,best,offset)
            j = CUDA.shfl_down_sync(full,index,offset)
            if v > best || (v == best && j < index)
                best, index = v, j
            end
        end
        selected = CUDA.shfl_sync(full,index,1)
        if lane == (selected-Int32(1)) % Int32(32) + Int32(1)
            used |= UInt32(1) << ((selected-Int32(1)) ÷ Int32(32))
        end
        if lane == 1
            @inbounds ids[rank,slot], factors[rank,token] = selected, best
            total += best
        end
    end
    if lane == 1
        @inbounds begin
            if normalize && total == 0f0
                top = -Inf32
                for i in 1:6
                    top = max(top,logits[ids[i,slot],token])
                end
                for i in 1:6
                    p = _flint_route_exp(logits[ids[i,slot],token] - top)
                    factors[i,token] = p
                    total += p
                end
            end
            for rank in 1:6
                id = ids[rank,slot]
                p = factors[rank,token]
                j = rank
                while j > 1 && ids[j-1,slot] > id
                    ids[j,slot] = ids[j-1,slot]
                    factors[j,token] = factors[j-1,token]
                    j -= 1
                end
                ids[j,slot] = id
                factors[j,token] = normalize ? p/total : p
            end
        end
    end
    return
end

@inline _flint_select_arg(values::AbstractVector, index) = @inbounds values[index]
@inline function _flint_fp4_word(address::UInt64, index)
    return unsafe_load(reinterpret(Core.LLVMPtr{UInt32,CUDA.AS.Global}, address), index+1)
end

@inline function _flint_selected(ids, slot, expert)
    expert == 7 && return Int32(257)
    @inbounds return max(Int32(1), ids[expert,slot])
end

function _flint_device_gate_up_kernel!(outputs, table, ids, slot, input, scales, alpha, down_scales)
    warp = CUDA.blockIdx().x - 1
    lane = CUDA.threadIdx().x - 1
    if warp < 384
        index = 1 + warp ÷ 32
        row = 16*(warp % 32)
    else
        index = 13 + (warp-384) ÷ 64
        row = 16*(warp % 64)
    end
    expert = cld(index,2)
    @inbounds begin
        weights = table[_flint_selected(ids,slot,expert), slot]
        if row == 0 && lane == 0 && isodd(index)
            down_scales[expert] = weights[3].global_scale
        end
        w = isodd(index) ? weights[1] : weights[2]
        _flint_mma_rows!(_flint_select_arg(outputs,index),w.packed,w.scales,input,scales,
            w.global_scale*alpha[1],row,lane,2048)
    end
    return
end

function _flint_device_down_kernel!(outputs, table, ids, slot, inputs, scales, scalars)
    warp = CUDA.blockIdx().x - 1
    lane = CUDA.threadIdx().x - 1
    expert = 1 + warp ÷ 128
    row = 16*(warp % 128)
    @inbounds begin
        w = table[_flint_selected(ids,slot,expert),slot][3]
        _flint_mma_rows!(_flint_select_arg(outputs,expert), w.packed, w.scales,
            _flint_select_arg(inputs,expert), _flint_select_arg(scales,expert),
            _flint_select_arg(scalars,expert)[1],row,lane,expert == 7 ? 1024 : 512)
    end
    return
end

struct _FlintDeviceStep{G,I,F}
    gate::G
    ids::I
    factors::F
    down_scales::F
end

function _flint_check_owners!(parameters, context)
    if parameters.checked_epoch[] != context.close_epoch
        for group in parameters.groups, triple in group, w in triple
            w.closed && throw(ArgumentError("a prepared Flint routing expert was closed"))
        end
        parameters.checked_epoch[] = context.close_epoch
    end
    return nothing
end

function _flint_device_experts!(parameters, step, slot, x, logits, normalize)
    lock(_FP4_GLOBAL_LOCK) do
        context = _native_fp4_context()
        _flint_check_owners!(parameters, context)
        _native_fp4_acquire_stream!(context)
        scratch = context.experts
        widths = (512,512,512,512,512,512,1024)
        if scratch === nothing || scratch.hidden != 2048 || scratch.widths != widths
            group = parameters.groups[slot]
            sample = (ntuple(i -> group[i], 6)..., last(group))
            scratch = _flint_expert_workspace(2048, widths, sample)
            context.experts = scratch
        end
        return _flint_launch_device_experts!(scratch, parameters.table, step, slot, x, logits,
            normalize, _native_fp4_decode_buffers(context,2048))
    end
end

function _flint_launch_device_experts!(scratch::_FlintExpertWorkspace{7}, table, step, slot,
        x, logits, normalize, decode)
    x isa CUDA.CuMatrix{Float32} && size(x) == (2048,1) &&
        logits isa CUDA.CuMatrix{Float32} && size(logits) == (256,1) &&
        size(step.gate.branch) == (2048,1) && 1 <= slot <= size(table,2) ||
        throw(DimensionMismatch("Flint device routing requires one 2048-wide decode token"))
    CUDA.@cuda threads=32 blocks=1 _flint_route_kernel!(step.ids,step.factors,logits,normalize,slot)
    CUDA.@cuda threads=256 blocks=1 _native_fp4_decode_amax_kernel!(decode.scalars,x,1f0)
    CUDA.@cuda threads=128 blocks=1 _native_fp4_decode_pack_kernel!(
        decode.packed,decode.scales,decode.scalars,x,2048)
    CUDA.@cuda arch="sm_120a" threads=32 blocks=512 _flint_device_gate_up_kernel!(
        scratch.gate_up,table,step.ids,slot,decode.packed,decode.scales,decode.scalars,step.down_scales)
    CUDA.@cuda threads=256 blocks=7 _flint_expert_pack_kernel!(
        scratch.packed,scratch.scales,scratch.scalars,scratch.gate_up,scratch.widths,step.down_scales)
    CUDA.@cuda arch="sm_120a" threads=32 blocks=896 _flint_device_down_kernel!(
        scratch.down,table,step.ids,slot,scratch.packed,scratch.scales,scratch.scalars)
    out = step.gate.branch
    CUDA.@cuda threads=256 blocks=8 _flint_merge_decode_experts_kernel!(
        out,last(scratch.down),Base.front(scratch.down),step.factors)
    return out
end

function LifeAI._flint_feedforward(model, params::_FlintDeviceParameters, prefix, x, layer; gate=nothing)
    slot = params.slots[layer]
    if !(gate isa _FlintDeviceStep) || slot == 0
        return LifeAI._flint_feedforward(model,params.tensors,prefix,x,layer;
            gate=gate isa _FlintDeviceStep ? gate.gate : gate)
    end
    logits = LifeAI._flint_gate_logits(gate.gate,params[prefix*"gate.weight"],x)
    return _flint_device_experts!(params,gate,slot,x,logits,model.norm_topk_prob)
end

function _flint_device_step(model,params,workspace)
    gate = LifeAI._flint_gate_workspace(model,workspace)
    return _FlintDeviceStep(gate, CUDA.CuArray{Int32}(undef,6,length(params.groups)),
        CUDA.CuArray{Float32}(undef,6), CUDA.CuArray{Float32}(undef,7))
end

function _flint_check_device_routes!(params,step)
    ids = Array(step.ids)
    all(id -> 1 <= id <= 256, ids) || throw(ArgumentError("Flint router logits must be finite"))
    lock(_FP4_GLOBAL_LOCK) do
        for slot in axes(ids,2)
            group = params.groups[slot]
            for rank in 1:6
                _flint_record_group!(group[ids[rank,slot]])
            end
            _flint_record_group!(last(group))
        end
    end
    return nothing
end

function LifeAI._flint_forward_layers(model, params::_FlintDeviceParameters, x, cache, position, capacity, workspace)
    params.model === model || throw(ArgumentError("Flint device routes belong to a different model"))
    params.context == CUDA.context() || throw(ArgumentError("Flint device routing context mismatch"))
    if workspace === nothing
        return LifeAI._flint_forward_layers(model, params.tensors, x, cache, position, capacity, workspace)
    end
    for layer in 1:model.num_hidden_layers
        (params.slots[layer] != 0) == LifeAI.flint_is_sparse(model,layer) ||
            throw(ArgumentError("Flint sparse layer configuration changed"))
    end
    step = _flint_device_step(model,params,workspace)
    # Validate every route and account for each logical projection with one
    # readback, before publishing cache updates. The raw pointers in the table
    # need owners through GPU completion, including an interrupted submission.
    stream = CUDA.stream()
    GC.@preserve params step begin
        try
            result = LifeAI._flint_run_layers(model, params, x, cache, position, capacity, workspace, step)
            _flint_check_device_routes!(params,step)
            return result
        catch
            CUDA.synchronize(stream)
            rethrow()
        end
    end
end
