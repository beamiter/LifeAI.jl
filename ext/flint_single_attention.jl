# This switch is scoped to one task for conformance tests and paired timing.
# The default leaves prefill and unsupported geometries on the original path.
const _FLINT_PARALLEL_ATTENTION = Base.ScopedValues.ScopedValue(true)
_flint_parallel_attention(q,k) = _FLINT_PARALLEL_ATTENTION[] &&
    size(q,3) == 1 && size(q,1) == size(k,1) == 128 &&
    size(q,2) in (4,32) && size(k,2) == 4 && size(k,3) <= 262144

# A partition is processed in chunks of up to four groups of 32 keys.
# Compute the four dot-product groups first. Their prefix maxima determine
# exactly the rescaling factors of the original sequential online softmax.
@inline function _flint_group_dot128(q,k,head,kvhead,column,lane,active)
    dot = 0f0
    if active
        @inbounds Base.Cartesian.@nexprs 16 j -> begin
            row = lane + Int32(1+8*(j-1))
            dot = muladd(q[row,head,1],k[row,kvhead,column],dot)
        end
    end
    dot += CUDA.shfl_down_sync(0xffffffff,dot,4,8)
    dot += CUDA.shfl_down_sync(0xffffffff,dot,2,8)
    return dot + CUDA.shfl_down_sync(0xffffffff,dot,1,8)
end

@inline function _flint_group_value128(v,scores,row,kvhead,first,base,n)
    total = 0f0
    if n == 32
        @inbounds Base.Cartesian.@nexprs 32 j -> begin
            total = muladd(scores[base+Int32(j)],v[row,kvhead,first+Int32(j-1)],total)
        end
    else
        i = Int32(0)
        while i < n
            @inbounds total = muladd(scores[base+i+Int32(1)],v[row,kvhead,first+i],total)
            i += Int32(1)
        end
    end
    return total
end

function _flint_single_partials_kernel!(partials,q,k,v,lower,upper,offset,tile,scale)
    t = CUDA.threadIdx().x
    head = CUDA.blockIdx().x
    part = CUDA.blockIdx().z
    kvhead = (head-Int32(1)) ÷ Int32(size(q,2)÷size(k,2)) + Int32(1)
    first = lower + (part-Int32(1))*tile
    stop = min(first+tile-Int32(1),upper)
    if first > stop
        if t <= 130
            @inbounds partials[t,head,1,part] = t == 129 ? -Inf32 : 0f0
        end
        return
    end
    lane = (t-Int32(1)) % Int32(8)
    index = (t-Int32(1)) ÷ Int32(8)
    # Exactly 512 threads: each covers two keys and one output coordinate.\n    # Scores, local maxima, rescalings, denominator terms, running maxima,
    # then four value vectors. No scratch aliases an input or another CTA.
    shared = CUDA.CuStaticSharedArray(Float32,656)
    accum = 0f0
    denom = 0f0
    running_max = -Inf32
    while first <= stop
        valid = min(Int32(128),stop-first+Int32(1))
        @inbounds for j in Int32(0):Int32(1)
            key = index + j*Int32(64)
            dot = _flint_group_dot128(q,k,head,kvhead,first+key+offset,lane,key<valid)
            if lane == 0
                shared[key+Int32(1)] = key < valid ? dot*scale : -Inf32
            end
        end
        CUDA.sync_threads()
        g = (t-Int32(1)) ÷ Int32(32)
        leader = (t-Int32(1)) % Int32(32) == 0
        score = -Inf32
        if t <= 128
            @inbounds score = shared[t]
            local_max = _flint_long_warp_max(score)
            leader && (@inbounds shared[129+g] = local_max)
        end
        CUDA.sync_threads()
        if t <= 128
            previous = running_max
            @inbounds for j in Int32(0):g-Int32(1)
                previous = max(previous,shared[129+j])
            end
            @inbounds begin
                current = max(previous,shared[129+g])
                p = score == -Inf32 ? 0f0 : exp(score-current)
                shared[t] = p
                denominator = _flint_long_warp_sum(p)
                if leader
                    shared[133+g] = previous == -Inf32 ? 0f0 : exp(previous-current)
                    shared[137+g] = denominator
                    shared[141+g] = current
                end
            end
        end
        CUDA.sync_threads()
        i = t - Int32(1)
        if i < 512
            group = i ÷ Int32(128)
            base = group * Int32(32)
            n = min(Int32(32),valid-base)
            if n > 0
                row = i % Int32(128) + Int32(1)
                @inbounds shared[145+i] = _flint_group_value128(v,shared,row,kvhead,first+base+offset,base,n)
            end
        end
        CUDA.sync_threads()
        live = (valid+Int32(31)) ÷ Int32(32)
        if t <= 128
            @inbounds for j in Int32(0):live-Int32(1)
                accum = accum*shared[133+j] + shared[144+j*128+t]
            end
            @inbounds running_max = shared[140+live]
        end
        if t == 1
            @inbounds for j in Int32(0):live-Int32(1)
                denom = denom*shared[133+j] + shared[137+j]
            end
        end
        # Next iteration initially overwrites only the first 128 scores.
        # Its first barrier precedes any reuse of the other shared storage.
        first += Int32(128)
    end
    if t <= 128
        @inbounds partials[t,head,1,part] = accum
    end
    if t == 1
        @inbounds partials[129,head,1,part] = running_max
        @inbounds partials[130,head,1,part] = denom
    end
    return
end
