using ColorTypes: TransparentColor, alpha

function _inkling2_load_vision(take, c, text_width)
    p = "model.visual"
    h, m = c.hidden, c.intermediate
    embed = "$p.backbone.embeddings"
    linear(name, output, input) = (
        w=take("$name.weight", (output, input)), b=take("$name.bias", (output,)),
    )
    norm(name) = (w=take("$name.weight", (h,)), b=take("$name.bias", (h,)))
    layers = map(0:c.layers-1) do i
        l = "$p.backbone.layers.$i"
        a = "$l.self_attn"
        (q=linear("$a.q_proj", h, h), k=linear("$a.k_proj", h, h),
            v=linear("$a.v_proj", h, h), o=linear("$a.out_proj", h, h),
            up=linear("$l.mlp.c_fc", m, h), down=linear("$l.mlp.c_proj", h, m),
            n1=norm("$l.ln_1"), n2=norm("$l.ln_2"),
            scale1=take("$l.ls_1.gamma", (h,)), scale2=take("$l.ls_2.gamma", (h,)))
    end
    return (
        layers=layers, norm=norm("$p.backbone.ln_pre"),
        patch=take("$embed.patch_embedding.weight", (h, 3c.patch^2)),
        position=permutedims(take("$embed.position_embedding", (c.position_grid^2, h))),
        cls=take("$embed.class_embedding", (h,)) .+ take("$embed.cls_position_embedding", (h,)),
        project_in=take("$p.proj_in.weight", (c.projection, c.merge^2*h)),
        project_out=take("$p.proj_out.weight", (text_width, c.projection)),
    )
end

function _inkling2_decode_image(path::AbstractString)
    image = FileIO.load(path)
    ndims(image) == 2 || throw(ArgumentError("Inkling 2 requires a two-dimensional image"))
    height, width = size(image)
    rgb = Array{UInt8}(undef, height, width, 3)
    for col in 1:width, row in 1:height
        pixel = image[row,col]
        channels = _qwen3_vl_decoded_rgb_channels(pixel)
        opacity = pixel isa TransparentColor ? round(Int, 255f0 * Float32(alpha(pixel))) : 255
        background = iseven((row-1) ÷ 8 + (col-1) ÷ 8) ? 204 : 153
        for ch in 1:3
            value = round(Int, 255f0 * channels[ch])
            rgb[row,col,ch] = (value * opacity + background * (255-opacity) + 127) ÷ 255
        end
    end
    return rgb
end

function _inkling2_patches(image::AbstractArray{UInt8,3}, c)
    height, width, channels = size(image)
    height > 0 && width > 0 && channels == 3 ||
        throw(DimensionMismatch("Inkling 2 expects a nonempty H×W×3 UInt8 RGB image"))
    patch, merge = c.patch, c.merge
    rows, cols = cld(height, patch*merge), cld(width, patch*merge)
    count = rows * cols * merge^2
    patches = Matrix{Float32}(undef, 3patch^2, count)
    positions = Tuple{Int,Int}[(0,0)]
    col = 0
    # Tile order is raster-major, then raster-major within each merge block.
    for r in 0:rows-1, s in 0:cols-1, ir in 0:merge-1, ic in 0:merge-1
        grid_r, grid_c = r*merge+ir+1, s*merge+ic+1
        push!(positions, (grid_r, grid_c))
        col += 1
        idx = 0
        for y in 1:patch, x in 1:patch, ch in 1:3
            row, pixel = (grid_r-1)*patch+y, (grid_c-1)*patch+x
            value = row <= height && pixel <= width ? Float32(image[row,pixel,ch]) : -1f0
            idx += 1
            patches[idx,col] = value * (2f0/255f0) - 1f0
        end
    end
    return patches, positions, (rows*merge, cols*merge)
end

function _inkling2_position_embedding(table, positions, grid, side, device)
    height, width = grid
    count = length(positions)
    indices = Matrix{Int}(undef, 4, count)
    weights = Matrix{Float32}(undef, 4, count)
    for (column, (r,s)) in enumerate(positions)
        row = (Float32(r) - 0.5f0)*side/height - 0.5f0
        col = (Float32(s) - 0.5f0)*side/width - 0.5f0
        r0, c0 = floor(Int, row), floor(Int, col)
        for y in 0:1, x in 0:1
            tap = 2y+x+1
            indices[tap,column] = clamp(r0+y, 0, side-1)*side + clamp(c0+x, 0, side-1)+1
            weights[tap,column] = (1f0-abs(row-r0-y)) * (1f0-abs(col-c0-x))
        end
    end
    values = table[:,device(vec(indices))]
    combined = sum(reshape(values, size(table,1), 4, count) .* reshape(device(weights), 1, 4, count); dims=2)
    return reshape(combined, size(table,1), count)
end

function _inkling2_vision_angles(positions, d, theta, device)
    inv_freq = [theta^(-Float32(i) / (d÷4)) for i in 0:d÷4-1]
    angles = Matrix{Float32}(undef, d÷2, length(positions))
    for (i,(h,w)) in enumerate(positions)
        angles[1:d÷4,i] = inv_freq .* w
        angles[d÷4+1:end,i] = inv_freq .* h
    end
    return reshape(device(cos.(angles)), d÷2, :, 1), reshape(device(sin.(angles)), d÷2, :, 1)
end

function _inkling2_vision_rotate(x, cosines, sines)
    _, tokens, heads = size(x)
    pairs = reshape(x, 2, :, tokens, heads)
    odd, even = selectdim(pairs, 1, 1), selectdim(pairs, 1, 2)
    rotated = similar(pairs)
    selectdim(rotated, 1, 1) .= odd .* cosines .- even .* sines
    selectdim(rotated, 1, 2) .= even .* cosines .+ odd .* sines
    return reshape(rotated, size(x))
end

_inkling2_vision_linear(layer, x) = layer.w * x .+ layer.b
_inkling2_vision_norm(layer, x, eps) = _qwen3_vl_layernorm(x, layer.w, layer.b; epsilon=eps)

function _inkling2_vision_layer(layer, x, c, cosines, sines)
    d, tokens = c.hidden ÷ c.heads, size(x,2)
    normalized = _inkling2_vision_norm(layer.n1, x, c.eps)
    project(w) = permutedims(reshape(_inkling2_vision_linear(w, normalized), d, c.heads, tokens), (1,3,2))
    q = _inkling2_vision_rotate(project(layer.q), cosines, sines)
    k = _inkling2_vision_rotate(project(layer.k), cosines, sines)
    weights = softmax(batched_mul(NNlib.batched_transpose(k), q) .* inv(sqrt(Float32(d))); dims=1)
    attn = reshape(permutedims(batched_mul(project(layer.v), weights), (1,3,2)), c.hidden, tokens)
    x = x .+ layer.scale1 .* _inkling2_vision_linear(layer.o, attn)
    hidden = _inkling2_vision_linear(layer.up, _inkling2_vision_norm(layer.n2, x, c.eps))
    return x .+ layer.scale2 .* _inkling2_vision_linear(layer.down, _qwen3_vl_gelu_exact(hidden))
end

"""
    inkling2_image_features(model, image)

Encode one H×W×3 UInt8 RGB array or local image file. Returns language-model
features with one column per merged image patch in raster order.
"""
function inkling2_image_features(model::Inkling2MiniModel, image)
    weights = model.vision
    weights === nothing && throw(ArgumentError("Inkling 2 vision weights were not loaded"))
    image = image isa AbstractString ? _inkling2_decode_image(image) : image
    c, to = model.config.vision, model.device
    patches, positions, grid = _inkling2_patches(image, c)
    x = weights.patch * to(patches) .+
        _inkling2_position_embedding(weights.position, view(positions, 2:length(positions)), grid, c.position_grid, to)
    x = _inkling2_vision_norm(weights.norm, hcat(weights.cls, x), c.eps)
    angles = _inkling2_vision_angles(positions, c.hidden÷c.heads, c.theta, to)
    for layer in weights.layers
        x = _inkling2_vision_layer(layer, x, c, angles...)
    end
    merged = reshape(x[:,2:end], c.hidden*c.merge^2, :)
    return weights.project_out * _qwen3_vl_gelu_exact(weights.project_in * merged)
end

"""
    generate_inkling2(model, tokenizer, prompt; images=(), raw=false, reasoning_effort="high", kwargs...)

Generate a chat response from a user prompt or a list of turns. For a string
prompt, images appear before the text. For a list of turns, image parts
consume `images` in encounter order. Returns the response text and token IDs.
"""
function generate_inkling2(model::Inkling2MiniModel, tokenizer::HFInkling2Tokenizer, prompt;
        images=(), raw::Bool=false, reasoning_effort="high", kwargs...)
    features = [inkling2_image_features(model, image) for image in images]
    image_tokens = [size(x, 2) for x in features]
    if raw
        prompt isa AbstractString && isempty(features) ||
            throw(ArgumentError("raw Inkling 2 generation expects a text string"))
        rendered = prompt
    else
        messages = if !(prompt isa AbstractString)
            prompt
        elseif isempty(features)
            [(role="user", content=prompt)]
        else
            [(role="user", content=([(type="image",) for _ in features]..., (type="text", text=prompt)))]
        end
        rendered = apply_inkling2_chat_template(tokenizer, messages; image_tokens, reasoning_effort)
    end
    ids = encode(tokenizer, rendered)
    Base.count(==(model.config.image_id), ids) == sum(image_tokens; init=0) ||
        throw(ArgumentError("unexpected Inkling 2 image placeholders in prompt"))
    generated = _inkling2_generate(model, ids; features=isempty(features) ? nothing : hcat(features...), kwargs...)
    output = decode(tokenizer, generated; errors=:replace)
    values = join(m.captures[1] for m in eachmatch(r"(?s)<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", output))
    text = isempty(values) && !occursin("<|content_thinking|>", output) ?
        decode(tokenizer, generated; skip_special_tokens=true, errors=:replace) : values
    return (text=text, token_ids=generated, raw_text=output)
end
