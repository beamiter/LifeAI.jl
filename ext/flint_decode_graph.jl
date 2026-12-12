# Request-local, optional CUDA graph for native single-token decode. The graph
# owns its scratch, KV addresses and device scalar inputs. It may be replayed
# only by its creating task on the same CUDA stream, after successful prefill.
mutable struct _FlintGraphSession{T}
    data::T
    task::Task
    stream::CUDA.CuStream
    position::Int
    capacity::Int
    executable::Union{Nothing,CUDA.CuGraphExec}
    close_epoch::UInt64
end

function _flint_graph_embed_kernel!(x, table, inputs)
    @inbounds token = inputs[1]
    _flint_embed_token_kernel!(x,table,token)
    return
end

function _flint_graph_rotary_kernel!(head, weight, epsilon, warps, cosine, sine, inputs, base)
    @inbounds column = inputs[2] - base + Int32(1)
    _flint_bf16_rotary_kernel!(head,head,weight,epsilon,warps,nothing,cosine,sine,0,column)
    return
end

function _flint_graph_write_kernel!(dk,dv,k,v,inputs,window)
    @inbounds position = inputs[2]
    slot = window == 0 ? position + Int32(1) : position % window + Int32(1)
    _flint_kv_write_kernel!(dk,dv,k,v,slot,Int32(size(dk,3) ÷ (window == 0 ? 1 : 2)),window > 0)
    return
end

# The launch bound depends only on capacity. Each replay uses exactly the
# same partition count and width as the split-K planner at its live position.
@inline function _flint_graph_partition(inputs, window)
    @inbounds total = inputs[2] + Int32(1)
    n = window > 0 ? min(window,total) : total
    offset = window > 0 && total > window ? total % window : Int32(0)
    tile = max(Int32(128),cld(n,Int32(_FLINT_LONG_ATTN_MAX_SPLITS)))
    return n,offset,tile,cld(n,tile)
end

function _flint_graph_partials_kernel!(partials,q,k,v,inputs,window,scale)
    n,offset,tile,splits = _flint_graph_partition(inputs,window)
    CUDA.blockIdx().z > splits && return
    _flint_long_attention_partials_kernel!(partials,q,k,v,Int32(0),n-Int32(1),
        Int32(0),Int32(0),tile,scale,offset)
    return
end

function _flint_graph_single_partials_kernel!(partials,q,k,v,inputs,window,scale)
    n,offset,tile,splits = _flint_graph_partition(inputs,window)
    CUDA.blockIdx().z > splits && return
    _flint_single_partials_kernel!(partials,q,k,v,Int32(1),n,offset,tile,scale)
    return
end

function _flint_graph_merge_kernel!(q,partials,sinks,inputs,window)
    _,_,_,splits = _flint_graph_partition(inputs,window)
    _flint_long_attention_merge_kernel!(q,partials,sinks,Int32(0),splits)
    return
end

function _flint_graph_silu_kernel!(gate,up)
    i = (CUDA.blockIdx().x-1)*CUDA.blockDim().x+CUDA.threadIdx().x
    if i <= length(gate)
        @inbounds x = gate[i]
        @inbounds gate[i] = (x/(1f0+exp(-x)))*up[i]
    end
    return
end

function _flint_graph_storage(past, model, index, position, capacity)
    d, heads = model.head_dim, model.num_key_value_heads
    window = model.layer_types[index] == "sliding_attention" ? model.sliding_window : 0
    keep = window > 0 ? min(position,window-1) : position
    past !== nothing && size(past.key) == size(past.value) == (d,heads,keep) &&
        past.first_position == position-keep || throw(DimensionMismatch("invalid Flint graph prefill history"))
    _flint_long_array_context(past.key) == _flint_long_array_context(past.value) == CUDA.context() ||
        throw(ArgumentError("Flint graph history belongs to another CUDA context"))
    if window == 0 && hasproperty(past,:storage) && past.storage isa _FlintCUDAKVStorage &&
            past.storage.window == 0 && past.storage.capacity >= capacity && past.end_slot == position &&
            size(past.storage.key) == size(past.storage.value) == (d,heads,past.storage.capacity) &&
            pointer(past.key) == pointer(past.storage.key) && pointer(past.value) == pointer(past.storage.value)
        # The generator owns this prefill cache. Appends only touch future
        # slots in the existing reservation, avoiding a full history copy.
        return past.storage
    end
    slots = window > 0 ? 2window : capacity
    key = CUDA.CuArray{Float32}(undef,d,heads,slots)
    storage = _FlintCUDAKVStorage(key,similar(key),window > 0 ? window : capacity,window)
    # Align the ring with absolute positions even when prefill ended with a
    # partial chunk. The next slot is outside the visible W-1 token history.
    first = window > 0 ? mod(position-keep,window)+1 : 1
    return _flint_kv_write!(storage,past.key,past.value,first)
end

function _flint_graph_table(model, first, capacity)
    half = model.head_dim ÷ 2
    frequency = Float32(model.rope_theta) .^ (-Float32.(0:half-1) .* (2f0 / model.head_dim))
    angles = reshape(frequency,half,1) .* reshape(Float32.(first:capacity-1),1,:)
    return CUDA.CuArray(cos.(angles)), CUDA.CuArray(sin.(angles))
end

# Check every layout and context before recording kernels with unchecked
# indexing. Only the fixed BF16 normalization paths support graph replay.
function _flint_graph_weights(model,p)
    d,heads,kvheads = model.head_dim,model.num_attention_heads,model.num_key_value_heads
    d == 128 && heads in (4,32) && kvheads == 4 && model.hidden_size == 2048 &&
        model.intermediate_size % 4 == 0 && model.vocab_size % 4 == 0 &&
        !model.tie_word_embeddings && 0 < model.sliding_window <= typemax(Int32) ÷ 2 ||
        throw(ArgumentError("unsupported Flint graph dimensions"))
    ordinary = CUDANVFP4Weight[]
    function check_array(name, T, shape)
        a = p[name]
        a isa CUDA.CuArray{T} && size(a) == shape && CUDA.context(a) == p.context ||
            throw(ArgumentError("Flint CUDA graph requires $name to be a CUDA $T array of shape $shape"))
        return a
    end
    function projection(name,m,k)
        w = p[name]
        w isa CUDANVFP4Weight && !w.closed &&
            w.context == CUDA.context(w.packed) == CUDA.context(w.scales) == p.context &&
            size(w) == (m,k) && w.padded_m == m && w.padded_k == cld(k,32)*32 &&
            size(w.packed) == (w.padded_k÷2,m) &&
            length(w.scales) == cld(m,128)*128*cld(k,64)*4 ||
            throw(ArgumentError("invalid Flint graph projection $name"))
        push!(ordinary,w)
        return w
    end
    table = check_array("model.embed_tokens.weight",BFloat16,(model.vocab_size,2048))
    norms = [check_array("model.layers.$(i-1).input_layernorm.weight",BFloat16,(2048,))
        for i in 1:model.num_hidden_layers]
    push!(norms,check_array("model.norm.weight",BFloat16,(2048,)))
    layers = map(1:model.num_hidden_layers) do i
        base = "model.layers.$(i-1)."
        prefix = base*"self_attn."
        qkv = (projection(prefix*"q_proj.weight",heads*d,2048),
            projection(prefix*"k_proj.weight",kvheads*d,2048),
            projection(prefix*"v_proj.weight",kvheads*d,2048))
        o = projection(prefix*"o_proj.weight",2048,d*heads)
        qnorm = check_array(prefix*"q_norm.weight",BFloat16,(d,))
        knorm = check_array(prefix*"k_norm.weight",BFloat16,(d,))
        sinks = check_array(prefix*"softmax_offset",Float32,(heads,))
        post = check_array(base*"post_attention_layernorm.weight",BFloat16,(2048,))
        prefix = base*"mlp."
        slot = p.slots[i]
        (slot > 0) == LifeAI.flint_is_sparse(model,i) ||
            throw(ArgumentError("Flint sparse layer configuration changed"))
        if slot == 0
            width = model.intermediate_size
            dense = (projection(prefix*"gate_proj.weight",width,2048),
                projection(prefix*"up_proj.weight",width,2048),
                projection(prefix*"down_proj.weight",2048,width))
            gate = nothing
        else
            dense = nothing
            gate = check_array(prefix*"gate.weight",Float32,(256,2048))
        end
        (; qkv, o, qnorm, knorm, sinks, post, slot, dense, gate)
    end
    head = projection("lm_head.weight",model.vocab_size,2048)
    return (; table, norms, layers, head, ordinary)
end

function LifeAI._flint_validate_graph(model,p::_FlintDeviceParameters)
    p.model === model && CUDA.context() == p.context ||
        throw(ArgumentError("Flint graph belongs to another model or CUDA context"))
    _flint_graph_weights(model,p)
    lock(_FP4_GLOBAL_LOCK) do
        _flint_check_owners!(p,_native_fp4_context())
    end
    return nothing
end

function LifeAI._flint_decode_graph(model, p::_FlintDeviceParameters, cache, capacity)
    position = cache.tokens
    model === cache.model === p.model && 0 < position < capacity <= model.max_position_embeddings &&
        capacity <= typemax(Int32) && model.vocab_size <= typemax(Int32) ||
        throw(ArgumentError("Flint CUDA graph requires a matching, nonempty prefill and bounded capacity"))
    p.context == CUDA.context() || throw(ArgumentError("Flint graph context mismatch"))
    weights = _flint_graph_weights(model,p)
    x = CUDA.CuArray{Float32}(undef,2048,1)
    workspace = LifeAI._flint_decode_workspace(model,p,x,capacity-1)
    workspace === nothing && throw(ArgumentError("Flint graph requires native decode storage"))
    d, heads, kvheads = model.head_dim,model.num_attention_heads,model.num_key_value_heads
    q,k,v = map((a,h) -> reshape(a,d,h,1),workspace.qkv,(heads,kvheads,kvheads))
    warps = (_flint_norm_warps(x,1),_flint_norm_warps(q,heads),_flint_norm_warps(k,kvheads))
    all(>(0),warps) || throw(ArgumentError("unsupported CUDA reduction plan for Flint graph"))
    history = [_flint_graph_storage(cache.layers[i],model,i,position,capacity)
        for i in 1:model.num_hidden_layers]
    cosine,sine = _flint_graph_table(model,position,capacity)
    inputs = CUDA.CuArray{Int32}(undef,2)
    dense = ntuple(_ -> similar(x, (model.intermediate_size,1)),2)
    logits = similar(x,(model.vocab_size,1))
    step = _flint_device_step(model,p,workspace)
    group = first(p.groups)
    experts = _flint_expert_workspace(2048,(512,512,512,512,512,512,1024),
        (ntuple(i -> group[i],6)...,last(group)))
    stream = CUDA.stream()
    context,epoch = lock(_FP4_GLOBAL_LOCK) do
        global_ctx = _native_fp4_context()
        _flint_check_owners!(p,global_ctx)
        # Graph pointers must survive unrelated evictions in the ordinary
        # eight-shape decode buffer cache. Each session owns a separate map.
        private = _NativeFP4Context(global_ctx.handle,similar(global_ctx.workspace),stream,
            Dict{Int,Any}(),experts,UInt64(0))
        private,global_ctx.close_epoch
    end
    data = (; model,p,weights,x,workspace,q,k,v,warps,history,cosine,sine,inputs,dense,logits,
        step,experts,context,base=Int32(position))
    return _FlintGraphSession(data,current_task(),stream,position,capacity,nothing,epoch)
end

function _flint_graph_project!(outputs,weights,x,c)
    _native_fp4_decode_multi!(outputs,weights,x,c,c.stream;check_finite=false,record=false)
    return nothing
end

function _flint_graph_attention!(s,layer,kv)
    ws, c, m = s.workspace,s.context,s.model
    _flint_graph_project!(ws.qkv,layer.qkv,ws.output,c)
    epsilon = Float32(m.rms_norm_eps)
    for (head,norm,warps) in ((s.q,layer.qnorm,s.warps[2]),(s.k,layer.knorm,s.warps[3]))
        if kv.window > 0
            CUDA.@cuda threads=128 blocks=size(head,2) _flint_graph_rotary_kernel!(
                head,norm,epsilon,warps,s.cosine,s.sine,s.inputs,s.base)
        else
            CUDA.@cuda threads=128 blocks=size(head,2) _flint_bf16_norm_kernel!(
                head,head,norm,epsilon,warps,Val(128))
        end
    end
    window = Int32(kv.window)
    CUDA.@cuda threads=256 blocks=cld(length(s.k),256) _flint_graph_write_kernel!(
        kv.key,kv.value,s.k,s.v,s.inputs,window)
    splits = min(size(ws.partials,4),cld(kv.capacity,128))
    partial_bytes = (2*m.head_dim + 67)*sizeof(Float32)
    merge_bytes = (splits+1)*sizeof(Float32)
    if _flint_parallel_attention(s.q,kv.key)
        CUDA.@cuda threads=512 blocks=(m.num_attention_heads,1,splits) _flint_graph_single_partials_kernel!(
            ws.partials,s.q,kv.key,kv.value,s.inputs,window,inv(sqrt(Float32(m.head_dim))))
    else
        CUDA.@cuda threads=256 blocks=(m.num_attention_heads,1,splits) shmem=partial_bytes _flint_graph_partials_kernel!(
            ws.partials,s.q,kv.key,kv.value,s.inputs,window,inv(sqrt(Float32(m.head_dim))))
    end
    CUDA.@cuda threads=256 blocks=(m.num_attention_heads,1) shmem=merge_bytes _flint_graph_merge_kernel!(
        s.q,ws.partials,layer.sinks,s.inputs,window)
    _flint_graph_project!((ws.output,),(layer.o,),ws.qkv[1],c)
    return nothing
end

function _flint_graph_body!(s)
    x,n,c,weights = s.x,s.workspace.output,s.context,s.weights
    epsilon = Float32(s.model.rms_norm_eps)
    warps = s.warps[1]
    CUDA.@cuda threads=256 blocks=8 _flint_graph_embed_kernel!(x,weights.table,s.inputs)
    CUDA.@cuda threads=256 blocks=1 _flint_bf16_norm_kernel!(n,x,weights.norms[1],epsilon,warps,Val(2048))
    for (i,layer) in enumerate(weights.layers)
        _flint_graph_attention!(s,layer,s.history[i])
        CUDA.@cuda threads=256 blocks=1 _flint_residual_norm_kernel!(n,x,n,layer.post,epsilon,warps)
        branch = s.step.gate.branch
        if layer.slot == 0
            _flint_graph_project!(s.dense,Base.front(layer.dense),n,c)
            CUDA.@cuda threads=256 blocks=cld(length(first(s.dense)),256) _flint_graph_silu_kernel!(
                first(s.dense),last(s.dense))
            _flint_graph_project!((branch,),(last(layer.dense),),first(s.dense),c)
        else
            scores = LifeAI._flint_gate_logits(s.step.gate,layer.gate,n)
            scores === s.step.gate.logits || throw(ArgumentError("Flint graph requires the in-place CUDA gate"))
            _flint_launch_device_experts!(s.experts,s.p.table,s.step,layer.slot,n,scores,
                s.model.norm_topk_prob,_native_fp4_decode_buffers(c,2048))
        end
        CUDA.@cuda threads=256 blocks=1 _flint_residual_norm_kernel!(n,x,branch,weights.norms[i+1],epsilon,warps)
    end
    _flint_graph_project!((s.logits,),(weights.head,),n,c)
    return nothing
end

# The first token compiles every kernel and creates all cuBLASLt plans outside
# capture. Recording enqueues no work. Later tokens replay a single executable.
# The result is borrowed private storage, sampled before the next replay.
function LifeAI._flint_graph_step!(session::_FlintGraphSession, token::Integer)
    s = session.data
    current_task() === session.task && CUDA.stream() == session.stream && CUDA.context() == s.p.context ||
        throw(ArgumentError("Flint graph belongs to another task, CUDA context or stream"))
    1 <= token <= s.model.vocab_size && !(token isa Bool) || throw(ArgumentError("invalid Flint graph token"))
    session.position < session.capacity || throw(ArgumentError("Flint graph capacity exhausted"))
    GC.@preserve session begin
        try
            lock(_FP4_GLOBAL_LOCK) do
                shared = _native_fp4_context()
                _flint_check_owners!(s.p,shared)
                if shared.close_epoch != session.close_epoch
                    any(w -> w.closed,s.weights.ordinary) &&
                        throw(ArgumentError("a prepared Flint graph projection was closed"))
                    session.close_epoch = shared.close_epoch
                end
                copyto!(s.inputs,Int32[token,session.position])
                if session.executable === nothing
                    _native_fp4_acquire_stream!(shared)
                    _flint_graph_body!(s)
                    CUDA.synchronize(session.stream)
                    graph = CUDA.capture(; flags=CUDA.STREAM_CAPTURE_MODE_THREAD_LOCAL) do
                        _flint_graph_body!(s)
                    end
                    session.executable = CUDA.instantiate(graph)
                else
                    CUDA.launch(session.executable,session.stream)
                end
            end
            _flint_check_device_routes!(s.p,s.step)
            lock(_FP4_GLOBAL_LOCK) do
                for w in s.weights.ordinary
                    w.native_calls += 1
                    w.last_n = 1
                end
            end
            session.position += 1
            return s.logits
        catch
            CUDA.synchronize(session.stream)
            rethrow()
        end
    end
end
