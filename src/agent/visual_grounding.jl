"""
    parse_qwen3_vl_grounding_box(response) -> NTuple{4,Int}

Read one Qwen3-VL bounding box (x1, y1, x2, y2) in image-edge coordinates
normalized to 0–1000. Accept a JSON object with bbox_2d and an optional string
label, directly or in a one-item array. The entire payload may be wrapped in
a JSON fence. Throw ArgumentError for ambiguous or malformed output.
"""
function parse_qwen3_vl_grounding_box(response::AbstractString)
    ncodeunits(response) <= 2048 || throw(ArgumentError("grounding response exceeds 2048 bytes"))
    payload = strip(response)
    fence = match(r"\A\x60\x60\x60(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60\x60\x60\z"is, payload)
    fence === nothing || (payload = only(fence.captures))
    parsed = parse_qwen3_json(payload; strict=true)
    entry = parsed isa AbstractVector && length(parsed) == 1 ? only(parsed) : parsed
    entry isa OrderedJSONObject ||
        throw(ArgumentError("grounding response must contain exactly one object"))
    all(key -> key in ("bbox_2d", "label"), keys(entry)) ||
        throw(ArgumentError("grounding object contains unexpected fields"))
    if haskey(entry, "label")
        label = entry["label"]
        label isa AbstractString && !isempty(strip(label)) ||
            throw(ArgumentError("grounding label must be a nonempty string"))
    end
    values = get(entry, "bbox_2d", nothing)
    values isa AbstractVector && length(values) == 4 ||
        throw(ArgumentError("bbox_2d must contain four coordinates"))
    x1, y1, x2, y2 = map(value -> _strict_host_int(value, "bbox_2d coordinate"), values)
    0 <= x1 < x2 <= 1000 && 0 <= y1 < y2 <= 1000 ||
        throw(ArgumentError("bbox_2d corners must be ordered and within [0, 1000]"))
    return (x1, y1, x2, y2)
end
