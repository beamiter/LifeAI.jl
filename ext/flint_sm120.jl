# Single-token Flint experts on SM120a. These kernels consume the very same
# packed FP4 payloads and swizzled UE4M3 scales as cuBLASLt. The host checks
# the released geometry before launch. Each warp computes 16 output rows.
# Reference: NVIDIA PTX ISA, "Matrix Fragments for mma.m16n8k64" and
# "Block Scaling for mma.sync".
_flint_use_grouped_decode(scratch, projections) =
    scratch.sm120 && all(p -> all(w -> w.grouped_decode, p), projections)

# A dynamic index into a tuple of CuDeviceArrays can spill the entire kernel
# argument list to local memory for every thread. Select a descriptor with
# constant field indices. All lanes in the block choose the same projection.
@generated function _flint_select_arg(items::NTuple{N,T}, index) where {N,T}
    value = :(items[$N])
    for i in N-1:-1:1
        value = :(ifelse(index == $i, items[$i], $value))
    end
    return :(Base.@_inline_meta; $value)
end

# Four Float32 accumulators per lane. Use all four scale bytes per K tile,
# with lanes 0 and 1 of each quad providing the two sets of weight scales.
@inline function _flint_mma_fp4(a0,a1,a2,a3,b0,b1,sa,sb,c)
    return Base.llvmcall(raw"""
        %acc = call {float,float,float,float} asm sideeffect "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$12,$13,$14,$15}, $10, {0,0}, $11, {0,0};", "=f,=f,=f,=f,r,r,r,r,r,r,r,r,f,f,f,f"(i32 %0,i32 %1,i32 %2,i32 %3,i32 %4,i32 %5,i32 %6,i32 %7,float %8,float %9,float %10,float %11)
        %v0 = extractvalue {float,float,float,float} %acc, 0
        %v1 = extractvalue {float,float,float,float} %acc, 1
        %v2 = extractvalue {float,float,float,float} %acc, 2
        %v3 = extractvalue {float,float,float,float} %acc, 3
        %o0 = insertvalue [4 x float] undef, float %v0, 0
        %o1 = insertvalue [4 x float] %o0, float %v1, 1
        %o2 = insertvalue [4 x float] %o1, float %v2, 2
        %o3 = insertvalue [4 x float] %o2, float %v3, 3
        ret [4 x float] %o3
    """, NTuple{4,Float32},
        Tuple{UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,Float32,Float32,Float32,Float32},
        a0,a1,a2,a3,b0,b1,sa,sb,c[1],c[2],c[3],c[4])
end

# Indices below are zero-based words in aligned, contiguous UInt8 buffers.
@inline function _flint_fp4_word(array, index)
    ptr = reinterpret(Core.LLVMPtr{UInt32,CUDA.AS.Global}, pointer(array))
    return unsafe_load(ptr, index+1)
end

@inline function _flint_mma_rows!(out, weight, scales, input, input_scales, alpha, row, lane, k)
    group, quad = lane ÷ 4, lane % 4
    stride = k ÷ 8
    wrow = row + group
    offset = wrow*stride + quad
    sfrow = wrow + 8*(quad%2)
    scale = (_native_fp4_scale_offset(sfrow, 0, k ÷ 16) - 1) ÷ 4
    c = (0f0,0f0,0f0,0f0)
    # Duplicate the input across the eight N columns, retaining only N=0.
    # Visit consecutive K tiles in the same order as the native GEMM.
    for i in 0:k÷64-1
        o = offset + 8i
        c = _flint_mma_fp4(
            _flint_fp4_word(weight,o), _flint_fp4_word(weight,o+8stride),
            _flint_fp4_word(weight,o+4), _flint_fp4_word(weight,o+8stride+4),
            _flint_fp4_word(input,8i+quad), _flint_fp4_word(input,8i+quad+4),
            _flint_fp4_word(scales,scale+128i), _flint_fp4_word(input_scales,128i), c)
    end
    if quad == 0
        @inbounds begin
            out[wrow+1] = c[1]*alpha
            out[wrow+9] = c[3]*alpha
        end
    end
    return
end

function _flint_sm120_gate_up_kernel!(outputs, weights, scales, input, input_scales, alphas)
    warp = CUDA.blockIdx().x - 1
    lane = CUDA.threadIdx().x - 1
    # Twelve 512-row routed projections, then the shared pair of 1,024 rows.
    if warp < 384
        index = 1 + warp ÷ 32
        row = 16*(warp % 32)
    else
        index = 13 + (warp-384) ÷ 64
        row = 16*(warp % 64)
    end
    @inbounds _flint_mma_rows!(
        _flint_select_arg(outputs,index), _flint_select_arg(weights,index),
        _flint_select_arg(scales,index), input, input_scales, alphas[index], row, lane, 2048)
    return
end

function _flint_sm120_down_kernel!(outputs, weights, scales, inputs, input_scales, scalars)
    warp = CUDA.blockIdx().x - 1
    lane = CUDA.threadIdx().x - 1
    index = 1 + warp ÷ 128
    row = 16*(warp % 128)
    @inbounds _flint_mma_rows!(
        _flint_select_arg(outputs,index), _flint_select_arg(weights,index),
        _flint_select_arg(scales,index), _flint_select_arg(inputs,index),
        _flint_select_arg(input_scales,index), _flint_select_arg(scalars,index)[1],
        row, lane, index == 7 ? 1024 : 512)
    return
end

function _flint_record_group!(weights)
    for w in weights
        w.native_calls += 1
        w.grouped_calls += 1
        w.last_n = 1
    end
end

# The calling expert group owns the cuBLASLt stream lease until the merge.
function _flint_sm120_gate_up!(scratch::_FlintExpertWorkspace{7}, weights::NTuple{14,CUDANVFP4Weight}, x, context)
    decode = _native_fp4_decode_multi_input!(weights, x, context)
    CUDA.@cuda arch="sm_120a" threads=32 blocks=512 _flint_sm120_gate_up_kernel!(
        scratch.gate_up, map(w->w.packed, weights), map(w->w.scales, weights),
        decode.packed, decode.scales, decode.multi_alpha)
    _flint_record_group!(weights)
end

function _flint_sm120_down!(scratch::_FlintExpertWorkspace{7}, projections)
    weights = map(last, projections)
    CUDA.@cuda arch="sm_120a" threads=32 blocks=896 _flint_sm120_down_kernel!(
        scratch.down, map(w->w.packed, weights), map(w->w.scales, weights),
        scratch.packed, scratch.scales, scratch.scalars)
    _flint_record_group!(weights)
end
