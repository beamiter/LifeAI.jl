using BFloat16s: BFloat16
using LinearAlgebra: Adjoint, Transpose

# LLVM 18 on x86 can fail to select v16bf16 insert_subvector while compiling
# a broadcast of Float32 -> BFloat16. This can affect the :bf16 arm of a
# quantizer even when the caller requested integer weights. Keep rounding
# on the host independent of vector fptrunc. Array backends keep their own
# native conversion, including CUDA and traced arrays.
_bf16_storage_cast(array) = BFloat16
@static if Sys.ARCH === :x86_64 && Base.libllvm_version.major == 18
    _bf16_storage_cast(::StridedArray) = _host_storage_bf16
    _bf16_storage_cast(a::Union{Transpose,Adjoint,PermutedDimsArray}) = _bf16_storage_cast(parent(a))
end

Base.@noinline _scalar_storage_bf16(x) = BFloat16(x)
_host_storage_bf16(x) = _scalar_storage_bf16(x)
_host_storage_bf16(x::BFloat16) = x

@inline function _host_storage_bf16(x::Float32)
    word = reinterpret(UInt32,x)
    magnitude = word & 0x7fffffff
    # Native BF16 and software conversions may differ on subnormals and
    # NaN payloads. Match the current target's scalar policy for both.
    if 0x00000000 < magnitude < 0x00800000 || magnitude > 0x7f800000
        return _scalar_storage_bf16(x)
    end
    # Add half an ulp less one, plus the low retained bit, for ties-to-even.
    rounded = word + 0x00007fff + ((word >> 16) & 0x00000001)
    return reinterpret(BFloat16, (rounded >> 16) % UInt16)
end

_bf16_storage(array) = _bf16_storage_cast(array).(array)
