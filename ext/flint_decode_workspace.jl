# Each one-token forward owns this storage until all of its layers have been
# submitted. No array here is part of the KV cache, the weights or the logits.
struct _FlintDecodeWorkspace{M,P}
    qkv::NTuple{3,M}
    output::M
    partials::P
end

function LifeAI._flint_decode_workspace(model, parameters, x::CUDA.CuMatrix{Float32}, position)
    size(x) == (model.hidden_size, 1) || return nothing
    first_q = parameters["model.layers.0.self_attn.q_proj.weight"]
    first_q isa CUDANVFP4Weight || return nothing
    d, heads, kvheads = model.head_dim, model.num_attention_heads, model.num_key_value_heads
    widths = (d*heads, d*kvheads, d*kvheads)
    # cuBLASLt writes padded rows. Keep the ordinary trimming path for odd
    # projection geometries rather than exposing padded rows to attention.
    all(m -> m % 4 == 0, widths) && model.hidden_size % 4 == 0 || return nothing
    plan = _flint_long_attention_plan(d, heads, 1, position+1, 0)
    qkv = map(m -> CUDA.CuArray{Float32}(undef, m, 1), widths)
    partials = CUDA.CuArray{Float32}(undef, d+2, heads, 1, plan.splits)
    return _FlintDecodeWorkspace(qkv, similar(x), partials)
end

function _flint_project_decode!(outputs, weights, x)
    device = CUDA.context()
    CUDA.context(x) == device || throw(ArgumentError("Flint projection input belongs to another CUDA context"))
    size(x,2) == 1 || throw(DimensionMismatch("expected one Flint decode token"))
    for (weight, out) in zip(weights, outputs)
        weight.context == CUDA.context(out) == device ||
            throw(ArgumentError("Flint projection arrays must share the active CUDA context"))
        size(weight,2) == size(x,1) && size(weight,1) == weight.padded_m == size(out,1) &&
            size(out,2) == 1 || throw(DimensionMismatch("Flint decode projection shape mismatch"))
    end
    lock(_FP4_GLOBAL_LOCK) do
        all(w -> !w.closed, weights) || throw(ArgumentError("native NVFP4 weight is closed"))
        context = _native_fp4_context()
        stream = _native_fp4_acquire_stream!(context)
        _native_fp4_decode_multi!(outputs, weights, x, context, stream; check_finite=false)
    end
    return outputs
end

function LifeAI._flint_attention_qkv(workspace::_FlintDecodeWorkspace,
        weights::NTuple{3,CUDANVFP4Weight}, x::CUDA.CuMatrix{Float32})
    return _flint_project_decode!(workspace.qkv, weights, x), workspace
end

function LifeAI._flint_attention_output(workspace::_FlintDecodeWorkspace,
        weight::CUDANVFP4Weight, x::CUDA.CuMatrix{Float32})
    return only(_flint_project_decode!((workspace.output,), (weight,), x))
end

# The residual is always a private activation. A one-token lookup does not
# need to upload a vector of indices, validate it on-device and transpose.
function _flint_embed_token_kernel!(out, table, id)
    row = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if row <= length(out)
        @inbounds out[row] = Float32(table[id,row])
    end
    return
end

function LifeAI._flint_embed(table::CUDA.CuMatrix{T}, ids::Vector{Int}) where {T<:Union{Float32,BFloat16}}
    length(ids) == 1 || return invoke(LifeAI._flint_embed, Tuple{Any,Any}, table, ids)
    id = only(ids)
    checkbounds(table, id, :)
    CUDA.context(table) == CUDA.context() || throw(ArgumentError("Flint embedding context mismatch"))
    out = similar(table, Float32, (size(table,2),1))
    isempty(out) && return out
    CUDA.@cuda threads=256 blocks=cld(length(out),256) _flint_embed_token_kernel!(out, table, id)
    return out
end

function _flint_residual_norm_kernel!(normalized, residual, branch, weight, epsilon, warps)
    # Each row is added in Float32 before reduction. All branch reads have
    # completed at the barriers in the reduction, so normalized may reuse it.
    factor = _flint_bf16_norm_factor(residual, 0, epsilon, warps, Val(2048), branch)
    row = CUDA.threadIdx().x
    while row <= 2048
        @inbounds normalized[row] = (residual[row] * factor) * Float32(weight[row])
        row += CUDA.blockDim().x
    end
    return
end

function LifeAI._flint_residual_norm!(workspace::_FlintDecodeWorkspace, x::CUDA.CuMatrix{Float32},
        branch::CUDA.CuMatrix{Float32}, weight::CUDA.CuVector{BFloat16}, epsilon)
    fallback() = invoke(LifeAI._flint_residual_norm!, Tuple{Any,Any,Any,Any,Any},
        workspace, x, branch, weight, epsilon)
    dest = workspace.output
    size(x) == size(branch) == size(dest) == (2048,1) || return fallback()
    length(weight) == 2048 || throw(DimensionMismatch("Flint normalization weight width mismatch"))
    CUDA.context(x) == CUDA.context(branch) == CUDA.context(weight) == CUDA.context(dest) == CUDA.context() ||
        throw(ArgumentError("Flint residual arrays must share the active CUDA context"))
    warps = _flint_norm_warps(x, 1)
    warps > 0 || return fallback()
    CUDA.@cuda threads=256 blocks=1 _flint_residual_norm_kernel!(dest, x, branch, weight, Float32(epsilon), warps)
    return x, dest
end

# The gate runs once per sparse layer. Keep its cuBLAS coefficients and both
# intermediate results private to a single forward, independent of task count.
struct _FlintGateWorkspace{M,V}
    logits::M
    branch::M
    coefficients::V
end

function LifeAI._flint_gate_workspace(model, workspace::_FlintDecodeWorkspace)
    any(i -> LifeAI.flint_is_sparse(model, i), 1:model.num_hidden_layers) || return nothing
    logits = similar(workspace.output, (model.num_experts, 1))
    return _FlintGateWorkspace(logits, similar(workspace.output), CUDA.CuArray(Float32[1,0]))
end

function LifeAI._flint_gate_logits(gate::_FlintGateWorkspace, weight::CUDA.CuMatrix{Float32},
        x::CUDA.CuMatrix{Float32})
    m, k = size(weight)
    result, coefficients = gate.logits, gate.coefficients
    size(result) == (m,1) && size(x) == (k,1) ||
        throw(DimensionMismatch("Flint gate projection shape mismatch"))
    CUDA.context(weight) == CUDA.context(x) == CUDA.context(result) ==
        CUDA.context(coefficients) == CUDA.context() ||
        throw(ArgumentError("Flint router must use the active CUDA context"))
    # Match the matrix-times-column gemmEx! dispatch, including the current
    # task's math mode. Passing literal alpha/beta to gemmEx! would materialize
    # two device scalars on every invocation. Never retain a task's handle.
    compute = _FP4_BLAS.gemmExComputeType(Float32, Float32, Float32, m, k, 1)
    compute === nothing && return LifeAI._flint_linear(weight, x)
    GC.@preserve coefficients begin
        _FP4_BLAS.cublasGemmEx(_FP4_BLAS.handle(), 'N', 'N', m, 1, k,
            pointer(coefficients,1), weight, Float32, stride(weight,2), x, Float32, stride(x,2),
            pointer(coefficients,2), result, Float32, stride(result,2), compute, _FP4_BLAS.CUBLAS_GEMM_DEFAULT)
    end
    return result
end
