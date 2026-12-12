# ModelOpt's word embedding and output head can be much larger than a
# projection. Read only complete rows and never retain a full host transpose.
const _FLINT_IMPORT_CHUNK_BYTES = 8 * 1024 * 1024

function _flint_read_chunk!(buffer, io, shard, location, offset, count, name)
    0 <= offset && 0 <= count <= length(buffer) &&
        offset+count <= location.data_stop-location.data_start ||
        throw(DimensionMismatch("Flint import chunk exceeds tensor $name"))
    function read_chunk(input)
        seek(input,location.data_base+location.data_start+offset)
        readbytes!(input,buffer,count;all=true) == count ||
            throw(ArgumentError("truncated data for safetensors tensor $name"))
    end
    if location.path == shard
        read_chunk(io)
    else
        open(read_chunk,location.path,"r")
    end
    return nothing
end

# The input is contiguous in the last model dimension. A block reads 32
# consecutive columns, then writes 32 consecutive vocabulary rows.
function _flint_embedding_tile_kernel!(output,values,first_row,rows)
    x, y = CUDA.threadIdx().x, CUDA.threadIdx().y
    start_col = (CUDA.blockIdx().x-1)*32
    start_row = (CUDA.blockIdx().y-1)*32
    width = size(output,2)
    tile = CUDA.CuStaticSharedArray(eltype(output),(33,32))
    @inbounds for j in (0,8,16,24)
        row, col = start_row+y+j, start_col+x
        if row <= rows && col <= width
            tile[x,y+j] = values[(row-1)*width + col]
        end
    end
    CUDA.sync_threads()
    @inbounds for j in (0,8,16,24)
        row, col = start_row+x, start_col+y+j
        if row <= rows && col <= width
            output[first_row+row-1,col] = tile[y+j,x]
        end
    end
    return
end

function _flint_cast_chunk!(dest,source,n)
    if eltype(dest) === Float32
        # Widen the original BF16 bit patterns, including NaN payloads.
        @inbounds for i in 1:n
            dest[i] = reinterpret(Float32,UInt32(reinterpret(UInt16,source[i])) << 16)
        end
    else
        cast = LifeAI._bf16_storage_cast(source)
        @views dest[1:n] .= cast.(source[1:n])
    end
    return
end

function _flint_stream_float_matrix(io,shard,location,name,::Type{T},limit) where T
    rows, width = location.shape
    S = location.dtype == "BF16" ? BFloat16 : Float32
    count = clamp(limit ÷ (width*max(sizeof(S),sizeof(T))),1,rows)
    raw = Vector{UInt8}(undef,count*width*sizeof(S))
    bytes = S === T ? raw : Vector{UInt8}(undef,count*width*sizeof(T))
    work = CUDA.CuArray{UInt8}(undef,length(bytes))
    output = CUDA.CuArray{T}(undef,rows,width)
    input = reinterpret(T,work)
    for first in 1:count:rows
        n = min(count,rows-first+1)
        _flint_read_chunk!(raw,io,shard,location,(first-1)*width*sizeof(S),n*width*sizeof(S),name)
        if S !== T
            _flint_cast_chunk!(reinterpret(T,bytes),reinterpret(S,raw),n*width)
        end
        copyto!(work,1,bytes,1,n*width*sizeof(T))
        CUDA.@cuda threads=(32,8) blocks=(cld(width,32),cld(n,32)) _flint_embedding_tile_kernel!(
            output,input,first,n)
        # Fence the staging buffer before refilling it on the CPU.
        CUDA.synchronize()
    end
    return output
end

function _flint_swizzle_tile!(scales,weight,width)
    rows, blocks = size(weight.block_scales)
    # Pad rows and the last four-block group. Clear any preceding tile's tail.
    if rows % 128 != 0 || blocks != width
        fill!(view(scales,1:cld(rows,128)*128*width),0x00)
    end
    @inbounds for row in 0:rows-1, block in 0:blocks-1
        scales[_native_fp4_scale_offset(row,block,width)] = weight.block_scales[row+1,block+1]
    end
    return scales
end

# Private to a single checkpoint load. Each byte vector grows at most to
# the largest tile encountered. GPU weights never alias the host workspace.
struct _FlintImportBuffers
    raw::Vector{UInt8}
    scales::Vector{UInt8}
    padded::Vector{UInt8}
    swizzled::Vector{UInt8}
end
_FlintImportBuffers() = _FlintImportBuffers(UInt8[],UInt8[],UInt8[],UInt8[])

function _flint_staging!(bytes,n)
    length(bytes) < n && resize!(bytes,n)
    return bytes
end

# Aligned 128-row chunks preserve the cuBLASLt scale permutation. Validate
# each chunk through NVFP4Weight, just as for ordinary portable imports.
function _flint_stream_projection(io,shard,reader,name,input,limit,activation_scaling,grouped_decode,
        scratch=_FlintImportBuffers())
    data = LifeAI._reader_location(reader,name)
    scale = LifeAI._reader_location(reader,name*"_scale")
    factor = only(LifeAI._read_flint_nvfp4_tensor(io,shard,reader,name*"_scale_2",Float32))
    rows = data.shape[1]
    m, k = cld(rows,4)*4, cld(input,32)*32
    blocks, width = input ÷ 16,cld(k,64)*4
    count = min(rows,max(1,limit ÷ (128*(k÷2)))*128)
    raw = _flint_staging!(scratch.raw,count*(input÷2))
    block_bytes = _flint_staging!(scratch.scales,count*blocks)
    payload = k == input ? raw : _flint_staging!(scratch.padded,count*(k÷2))
    k == input || fill!(view(payload,1:count*(k÷2)),0x00)
    swizzled = _flint_staging!(scratch.swizzled,cld(count,128)*128*width)
    packed = CUDA.CuArray{UInt8}(undef,k÷2,m)
    scales = CUDA.CuArray{UInt8}(undef,cld(m,128)*128*width)
    if m > rows
        fill!(packed,0x00)
    end
    for first in 1:count:rows
        n = min(count,rows-first+1)
        _flint_read_chunk!(raw,io,shard,data,(first-1)*(input÷2),n*(input÷2),name)
        _flint_read_chunk!(block_bytes,io,shard,scale,(first-1)*blocks,n*blocks,name*"_scale")
        weight = LifeAI.NVFP4Weight(
            PermutedDimsArray(reshape(view(raw,1:n*(input÷2)),input÷2,n),(2,1)),
            PermutedDimsArray(reshape(view(block_bytes,1:n*blocks),blocks,n),(2,1)),factor,input)
        if k != input
            for i in 0:n-1
                copyto!(payload,i*(k÷2)+1,raw,i*(input÷2)+1,input÷2)
            end
        end
        _flint_swizzle_tile!(swizzled,weight,width)
        copyto!(packed,(first-1)*(k÷2)+1,payload,1,n*(k÷2))
        copyto!(scales,(first-1)*width+1,swizzled,1,cld(n,128)*128*width)
        CUDA.synchronize()
    end
    return _native_fp4_build(_NativeFP4Shape(rows,input,factor),packed,scales,activation_scaling,grouped_decode)
end
