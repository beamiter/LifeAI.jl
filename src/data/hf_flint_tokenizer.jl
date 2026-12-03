"""Native byte-level BPE tokenizer for the released Flint tokenizer.json (one-based LifeAI IDs)."""
struct HFFlintTokenizer <: AbstractTokenizer
    vocabulary::Dict{String,Int}
    id_to_token::Vector{String}
    token_bytes::Vector{Vector{UInt8}}
    merge_ranks::Dict{Tuple{String,String},Int}
    added_tokens::Vector{HFAddedToken}
    special_ids::Set{Int}
    patterns::Vector{Regex}
    bos_id::Int
    eos_ids::Vector{Int}
    pad_id::Int
    chat_template::String
end

vocab_size(tokenizer::HFFlintTokenizer) = length(tokenizer.id_to_token)

# Oniguruma accepts \uXXXX in regexes; translate those escapes to literal
# characters for PCRE while preserving all other escapes exactly as published.
_flint_regex(pattern) = Regex(replace(String(pattern), r"(?<!\\)\\u([0-9A-Fa-f]{4})" =>
    text -> string(Char(parse(UInt32, text[3:end]; base=16)))))

load_hf_flint_tokenizer(path::AbstractString) = _load_hf_byte_bpe_tokenizer(path)

function _load_hf_byte_bpe_tokenizer(path::AbstractString; ignore_merges::Bool=false, bos_token=nothing)
    object = _hf_json(read(joinpath(path, "tokenizer.json"), String), "Flint tokenizer.json")
    get(object, "normalizer", nothing) === nothing || throw(ArgumentError("Flint tokenizer normalizer is unsupported"))
    post = get(object, "post_processor", nothing)
    (post === nothing || (ignore_merges && get(post, "type", nothing) == "ByteLevel")) ||
        throw(ArgumentError("unsupported byte BPE tokenizer post_processor"))
    get(object, "padding", nothing) === nothing || throw(ArgumentError("Flint tokenizer padding is unsupported"))
    get(object, "truncation", nothing) === nothing || throw(ArgumentError("Flint tokenizer truncation is unsupported"))
    model = object["model"]
    get(model, "type", nothing) == "BPE" || throw(ArgumentError("Flint requires a BPE tokenizer"))
    for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix")
        get(model, key, nothing) in (nothing, "") || throw(ArgumentError("unsupported Flint BPE $key"))
    end
    for key in ("fuse_unk", "byte_fallback")
        get(model, key, false) === false || throw(ArgumentError("unsupported Flint BPE $key"))
    end
    get(model, "ignore_merges", false) === ignore_merges || throw(ArgumentError("unexpected byte BPE ignore_merges setting"))
    alphabet = hf_byte_unicode_alphabet().char_to_byte
    vocabulary = Dict{String,Int}()
    for (token, raw_id) in pairs(model["vocab"])
        id = _hf_one_based_token_id(raw_id, "BPE token id")
        vocabulary[String(token)] = id
    end
    count = length(vocabulary)
    Set(values(vocabulary)) == Set(1:count) || throw(ArgumentError("Flint BPE vocabulary must be contiguous and unique"))
    all(ch -> haskey(vocabulary, string(ch)), keys(alphabet)) || throw(ArgumentError("Flint vocabulary must cover all bytes"))
    merges = Dict{Tuple{String,String},Int}()
    for (rank, pair) in enumerate(model["merges"])
        pair isa AbstractVector && length(pair) == 2 || throw(ArgumentError("Flint merge must contain two strings"))
        key = (String(pair[1]), String(pair[2]))
        haskey(merges, key) && throw(ArgumentError("duplicate Flint BPE merge"))
        all(t -> haskey(vocabulary, t), (key..., key[1] * key[2])) || throw(ArgumentError("Flint BPE merge token absent from vocabulary"))
        merges[key] = rank
    end
    added = HFAddedToken[]
    specials = Set{Int}()
    for entry in object["added_tokens"]
        token = HFAddedToken(_hf_one_based_token_id(entry["id"], "added token ID"),
            entry["content"], entry["single_word"], entry["lstrip"], entry["rstrip"], entry["normalized"], entry["special"])
        haskey(vocabulary, token.content) && throw(ArgumentError("Flint added token overlaps BPE vocabulary"))
        token.id in values(vocabulary) && throw(ArgumentError("duplicate Flint added token ID"))
        vocabulary[token.content] = token.id
        push!(added, token)
        token.special && push!(specials, token.id)
    end
    total = length(vocabulary)
    Set(values(vocabulary)) == Set(1:total) || throw(ArgumentError("Flint added token IDs must be contiguous"))
    tokens = Vector{String}(undef, total)
    bytes = Vector{Vector{UInt8}}(undef, total)
    added_ids = Set(t.id for t in added)
    for (token, id) in vocabulary
        tokens[id] = token
        bytes[id] = id in added_ids ? collect(codeunits(token)) : UInt8[alphabet[ch] for ch in token]
    end
    pretokenizer = object["pre_tokenizer"]
    pretokenizer["type"] == "Sequence" || throw(ArgumentError("Flint requires a sequence pre-tokenizer"))
    components = pretokenizer["pretokenizers"]
    !isempty(components) || throw(ArgumentError("empty Flint pre-tokenizer"))
    patterns = Regex[]
    for component in components[1:end-1]
        component["type"] == "Split" && component["behavior"] == "Isolated" && component["invert"] === false ||
            throw(ArgumentError("unsupported Flint Split pre-tokenizer"))
        push!(patterns, _flint_regex(component["pattern"]["Regex"]))
    end
    bytelevel = components[end]
    bytelevel["type"] == "ByteLevel" && bytelevel["add_prefix_space"] === false && bytelevel["use_regex"] === false ||
        throw(ArgumentError("unsupported Flint ByteLevel pre-tokenizer"))
    object["decoder"]["type"] == "ByteLevel" || throw(ArgumentError("unsupported Flint tokenizer decoder"))
    config = _hf_json(read(joinpath(path, "tokenizer_config.json"), String), "Flint tokenizer_config.json")
    get(config, "add_bos_token", false) === false && get(config, "add_eos_token", false) === false ||
        throw(ArgumentError("Flint tokenizer must not automatically add BOS/EOS"))
    bos = vocabulary[bos_token === nothing ? String(config["bos_token"]) : bos_token]
    eos = vocabulary[String(config["eos_token"])]
    generation_file = joinpath(path, "generation_config.json")
    generation = isfile(generation_file) ? _hf_json(read(generation_file, String), "Flint generation config") : nothing
    eos_ids = if generation !== nothing && haskey(generation, "eos_token_id")
        ids = generation["eos_token_id"]
        [_hf_one_based_token_id(i, "eos_token_id") for i in (ids isa Integer ? [ids] : ids)]
    else
        [eos]
    end
    pad = generation !== nothing && haskey(generation, "pad_token_id") ?
        _hf_one_based_token_id(generation["pad_token_id"], "pad_token_id") : eos
    all(i -> 1 <= i <= total, [bos; pad; eos_ids]) || throw(ArgumentError("Flint tokenizer special IDs out of range"))
    template_file = joinpath(path, "chat_template.jinja")
    template = isfile(template_file) ? read(template_file, String) : String(get(config, "chat_template", ""))
    return HFFlintTokenizer(vocabulary, tokens, bytes, merges, added, specials, patterns, bos, eos_ids, pad, template)
end

function _flint_split(pattern::Regex, text::String)
    isempty(text) && return String[]
    pieces = String[]
    cursor = firstindex(text)
    for match in eachmatch(pattern, text)
        isempty(match.match) && throw(ArgumentError("Flint split regex must not match empty text"))
        match.offset > cursor && push!(pieces, String(SubString(text, cursor, prevind(text, match.offset))))
        push!(pieces, String(match.match))
        cursor = match.offset + ncodeunits(match.match)
    end
    cursor <= ncodeunits(text) && push!(pieces, String(SubString(text, cursor)))
    return pieces
end

function _flint_bpe(tokenizer::HFFlintTokenizer, piece::String; ignore_merges::Bool=false)
    encoded = _hf_byte_symbols(piece)
    ignore_merges && haskey(tokenizer.vocabulary, encoded) && return [encoded]
    symbols = string.(collect(encoded))
    while length(symbols) > 1
        best_rank = typemax(Int)
        best = nothing
        for index in 1:length(symbols)-1
            pair = (symbols[index], symbols[index+1])
            rank = get(tokenizer.merge_ranks, pair, typemax(Int))
            if rank < best_rank
                best, best_rank = pair, rank
            end
        end
        best === nothing && break
        merged = String[]
        i = 1
        while i <= length(symbols)
            if i < length(symbols) && (symbols[i], symbols[i+1]) == best
                push!(merged, symbols[i] * symbols[i+1])
                i += 2
            else
                push!(merged, symbols[i])
                i += 1
            end
        end
        symbols = merged
    end
    return symbols
end

function _flint_encode_text!(ids, tokenizer, text; ignore_merges::Bool=false)
    pieces = [String(text)]
    for pattern in tokenizer.patterns
        pieces = reduce(vcat, (_flint_split(pattern, piece) for piece in pieces); init=String[])
    end
    for piece in pieces, token in _flint_bpe(tokenizer, piece; ignore_merges)
        push!(ids, tokenizer.vocabulary[token])
    end
    return ids
end

encode(tokenizer::HFFlintTokenizer, input::AbstractString; add_special_tokens::Bool=false) =
    _encode_hf_byte_bpe(tokenizer, input)

function _encode_hf_byte_bpe(tokenizer::HFFlintTokenizer, input::AbstractString; ignore_merges::Bool=false)
    text = String(input)
    ids = Int[]
    cursor = firstindex(text)
    while cursor <= ncodeunits(text)
        token, range = _hf_next_added_match(text, cursor, tokenizer.added_tokens)
        if range === nothing
            _flint_encode_text!(ids, tokenizer, SubString(text, cursor); ignore_merges)
            break
        end
        first(range) > cursor && _flint_encode_text!(ids, tokenizer, SubString(text, cursor, prevind(text, first(range))); ignore_merges)
        push!(ids, token.id)
        cursor = nextind(text, last(range))
    end
    return ids
end

function decode_bytes(tokenizer::HFFlintTokenizer, ids; skip_special_tokens::Bool=false)
    bytes = UInt8[]
    for raw_id in ids
        id = _hf_strict_host_int(raw_id, "Flint token ID")
        1 <= id <= vocab_size(tokenizer) || throw(ArgumentError("Flint token ID out of range"))
        skip_special_tokens && id in tokenizer.special_ids && continue
        append!(bytes, tokenizer.token_bytes[id])
    end
    return bytes
end

decode(tokenizer::HFFlintTokenizer, ids; errors::Symbol=:strict, skip_special_tokens::Bool=false) =
    _decode_utf8(decode_bytes(tokenizer, ids; skip_special_tokens); errors)

function special_token_id(tokenizer::HFFlintTokenizer, name)
    name === :bos && return tokenizer.bos_id
    name === :eos && return first(tokenizer.eos_ids)
    name === :pad && return tokenizer.pad_id
    return get(tokenizer.vocabulary, String(name), nothing)
end

function _flint_chat_text(text)
    text isa AbstractString || throw(ArgumentError("Flint chat content must be a string"))
    result = replace(String(text), "\0" => "", "<think>" => "", "</think>" => "")
    for token in ("<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>")
        result = replace(result, token => replace(token, "<" => "&lt;", ">" => "&gt;"))
    end
    return result
end

function _flint_write_tool_preamble(io, tools)
    print(io, "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
    for tool in tools
        fn = _hf_message_value(tool, :function; default=tool)
        _python_json(io, fn)
    end
    print(io, "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n",
        "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n")
end

function _flint_write_tool_call(io, call)
    name, raw_arguments = _qwen3_tool_call_fields(call)
    arguments = raw_arguments isa AbstractString && isempty(strip(raw_arguments)) ?
        NamedTuple() : _qwen3_tool_call_arguments(raw_arguments)
    arguments isa NamedTuple || arguments isa AbstractDict ||
        throw(ArgumentError("Flint tool call arguments must be a JSON object"))
    print(io, "<tool_call>", name)
    for (key, value) in pairs(arguments)
        key isa Union{AbstractString,Symbol} || throw(ArgumentError("Flint argument names must be strings"))
        print(io, "<arg_key>", key, "</arg_key><arg_value>")
        value isa AbstractString ? print(io, value) : _python_json(io, value)
        print(io, "</arg_value>")
    end
    print(io, "</tool_call>")
end

"""
Render the official Flint and Flint 1.1 chat template with reasoning history,
tool declarations, assistant tool calls, and tool responses. Use NamedTuples or
`OrderedJSONObject` for JSON objects to preserve member order. OpenAI-style
`function.arguments` may also be supplied as JSON object text.
"""
function apply_flint_chat_template(tokenizer::HFFlintTokenizer, messages;
    add_generation_prompt::Bool=true, tokenize::Bool=false, tools=nothing)
    tools === nothing && (tools = ())
    tools isa Union{AbstractVector,Tuple} || throw(ArgumentError("Flint tools must be a list of declarations"))
    io = IOBuffer()
    tools_pending = !isempty(tools)
    for message in messages
        role = String(_hf_message_value(message, :role; required=true))
        role in ("system", "developer", "user", "assistant", "tool") || throw(ArgumentError("unsupported Flint chat role $role"))
        if tools_pending && role != "system"
            _flint_write_tool_preamble(io, tools)
            tools_pending = false
        end
        calls = _hf_message_value(message, :tool_calls; default=nothing)
        calls === nothing && (calls = ())
        calls isa Union{AbstractVector,Tuple} || throw(ArgumentError("Flint tool_calls must be a list"))
        (isempty(calls) || role == "assistant") || throw(ArgumentError("Flint tool_calls require an assistant message"))
        content = _hf_message_value(message, :content; default="")
        content === nothing && (content = "")
        if role == "assistant"
            print(io, "<|assistant|>")
            reasoning = _hf_message_value(message, :reasoning_content; default="")
            reasoning === nothing && (reasoning = "")
            reasoning isa AbstractString || throw(ArgumentError("Flint reasoning_content must be a string"))
            isempty(reasoning) || print(io, "<think>", reasoning, "</think>")
            content isa AbstractString || throw(ArgumentError("Flint assistant content must be a string"))
            print(io, content)
            for call in calls
                _flint_write_tool_call(io, call)
            end
        elseif role == "tool"
            print(io, "<|observation|><tool_response>", _flint_chat_text(content), "</tool_response>")
        else
            print(io, "<|", role, "|>", _flint_chat_text(content))
        end
    end
    tools_pending && _flint_write_tool_preamble(io, tools)
    add_generation_prompt && print(io, "<|assistant|>")
    text = String(take!(io))
    return tokenize ? encode(tokenizer, text) : text
end

function _flint_response_schemas(tools)
    tools === nothing && return nothing
    tools isa Union{AbstractVector,Tuple} || throw(ArgumentError("Flint tools must be a list of declarations"))
    schemas = Dict{String,Any}()
    for tool in tools
        fn = _hf_message_value(tool, :function; default=tool)
        name = _hf_message_value(fn, :name; required=true)
        name isa AbstractString && !isempty(name) || throw(ArgumentError("Flint tool name must be a nonempty string"))
        haskey(schemas, name) && throw(ArgumentError("duplicate Flint tool name $name"))
        schema = _hf_message_value(fn, :parameters; default=NamedTuple())
        schema === nothing && (schema = NamedTuple())
        properties = _hf_message_value(schema, :properties; default=NamedTuple())
        properties isa Union{NamedTuple,AbstractDict} || throw(ArgumentError("Flint tool properties must be an object"))
        required = _hf_message_value(schema, :required; default=())
        required isa Union{AbstractVector,Tuple} && all(key -> key isa AbstractString, required) ||
            throw(ArgumentError("Flint tool required fields must be a list of strings"))
        fields = Dict(String(key) => value for (key, value) in pairs(properties))
        schemas[name] = (; fields, required)
    end
    return schemas
end

function _flint_argument_type_matches(value, expected)
    expected == "string" && return value isa AbstractString
    expected == "boolean" && return value isa Bool
    expected == "null" && return value === nothing
    expected == "array" && return value isa AbstractVector
    expected == "object" && return value isa OrderedJSONObject
    expected == "number" && return value isa Real && !(value isa Bool) && isfinite(value)
    expected == "integer" && return value isa Real && !(value isa Bool) && isfinite(value) && isinteger(value)
    throw(ArgumentError("unsupported Flint tool argument type $expected"))
end

function _flint_schema_accepts(field, kind)
    field isa Union{NamedTuple,AbstractDict} || return false
    types = _hf_message_value(field, :type)
    (types == kind || (types isa Union{AbstractVector,Tuple} && kind in types)) && return true
    if kind == "string"
        choices = _hf_message_value(field, :enum; default=())
        choices isa Union{AbstractVector,Tuple} && any(value -> value isa AbstractString, choices) && return true
    end
    for key in (:anyOf, :oneOf)
        alternatives = _hf_message_value(field, key; default=())
        alternatives isa Union{AbstractVector,Tuple} &&
            any(option -> _flint_schema_accepts(option, kind), alternatives) && return true
    end
    return false
end

function _flint_response_argument(raw, field)
    field === false && throw(ArgumentError("Flint tool argument is forbidden by its schema"))
    expected = field === nothing || field === true ? nothing : _hf_message_value(field, :type; default=nothing)
    value = if raw == "null" && _flint_schema_accepts(field, "null")
        nothing
    elseif _flint_schema_accepts(field, "string")
        String(raw)
    else
        try
            parse_qwen3_json(raw)
        catch error
            error isa Union{ArgumentError,StringIndexError} || rethrow()
            String(raw)
        end
    end
    expected === nothing && return value
    types = expected isa Union{AbstractVector,Tuple} ? expected : (expected,)
    any(type -> _flint_argument_type_matches(value, type), types) ||
        throw(ArgumentError("Flint tool argument has an unexpected type"))
    return value
end

const _FLINT_TOOL_ARGUMENT = r"\G<arg_key>([^<>]+)</arg_key>\s*<arg_value>(.*?)</arg_value>\s*"s

function _flint_parse_tool_block(body, schemas)
    name_match = match(r"\A\s*([^\s<>]+)\s*", body)
    name_match === nothing && throw(ArgumentError("missing Flint tool name"))
    name = String(only(name_match.captures))
    schema = schemas === nothing ? nothing : get(schemas, name, nothing)
    schemas !== nothing && schema === nothing && throw(ArgumentError("unknown Flint tool $name"))
    keys = Set{String}()
    entries = Pair{String,Any}[]
    cursor = 1 + ncodeunits(name_match.match)
    while cursor <= ncodeunits(body)
        pair = match(_FLINT_TOOL_ARGUMENT, body, cursor)
        pair === nothing && throw(ArgumentError("malformed Flint tool argument tags"))
        key, raw = pair.captures
        key = strip(key)
        isempty(key) && throw(ArgumentError("missing Flint argument name"))
        key in keys && throw(ArgumentError("duplicate Flint argument $key"))
        occursin(r"</?(?:arg_key|arg_value|tool_call)>", raw) &&
            throw(ArgumentError("nested Flint tool argument tags"))
        field = if schema === nothing
            nothing
        else
            haskey(schema.fields, key) || throw(ArgumentError("unknown Flint argument $key"))
            schema.fields[key]
        end
        push!(entries, String(key) => _flint_response_argument(raw, field))
        push!(keys, key)
        cursor += ncodeunits(pair.match)
    end
    if schema !== nothing && any(key -> !(key in keys), schema.required)
        throw(ArgumentError("missing required Flint tool argument"))
    end
    arguments = OrderedJSONObject(entries)
    arguments_json = _python_json_text(arguments)
    isvalid(arguments_json) || throw(ArgumentError("Flint tool arguments contain invalid Unicode"))
    return (; name, arguments, arguments_json)
end

"""
    parse_flint_response(text; tools=nothing)

Separate visible text, explicit reasoning and completed Flint tool calls. Tool
markers inside reasoning stay in `reasoning_content`. Given declarations, check
names, declared top-level fields and their types, and keep string values verbatim.
Return malformed call blocks in `invalid_blocks` without producing a call.
"""
function parse_flint_response(text::AbstractString; tools=nothing)
    source = String(text)
    schemas = _flint_response_schemas(tools)
    content, reasoning = IOBuffer(), IOBuffer()
    calls, invalid_blocks = NamedTuple[], String[]
    cursor = firstindex(source)
    while cursor <= ncodeunits(source)
        opening = match(r"<(?:think|tool_call)>", source, cursor)
        if opening === nothing
            print(content, SubString(source, cursor))
            break
        end
        print(content, SubString(source, cursor, prevind(source, opening.offset)))
        thinking = opening.match == "<think>"
        start = opening.offset + ncodeunits(opening.match)
        closing = findnext(thinking ? "</think>" : "</tool_call>", source, start)
        if closing === nothing
            if thinking
                print(reasoning, SubString(source, start))
            else
                push!(invalid_blocks, String(SubString(source, opening.offset)))
            end
            break
        end
        body = SubString(source, start, prevind(source, first(closing)))
        if thinking
            print(reasoning, body)
        else
            try
                push!(calls, _flint_parse_tool_block(body, schemas))
            catch error
                error isa Union{ArgumentError,StringIndexError} || rethrow()
                push!(invalid_blocks, String(SubString(source, opening.offset, last(closing))))
            end
        end
        cursor = nextind(source, last(closing))
    end
    return (; content=String(take!(content)), reasoning_content=String(take!(reasoning)), calls, invalid_blocks)
end
