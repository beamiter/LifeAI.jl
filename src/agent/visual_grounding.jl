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
    return _qwen3_vl_grounding_box_entry(entry)
end

function _qwen3_vl_grounding_box_entry(entry)
    entry isa OrderedJSONObject || throw(ArgumentError("grounding entries must be objects"))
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

"""
    parse_qwen3_vl_grounding_boxes(response; expected_count=nothing)

Read one JSON object or an array of up to 64 distinct grounding objects using
normalized image-edge coordinates in 0–1000. An optional JSON fence wraps the
entire payload. Return boxes in response order and reject malformed entries,
duplicate boxes, empty results, and a mismatched positive expected count.
"""
function parse_qwen3_vl_grounding_boxes(response::AbstractString; expected_count=nothing)
    ncodeunits(response) <= 32768 || throw(ArgumentError("grounding response exceeds 32768 bytes"))
    count = if expected_count === nothing
        nothing
    else
        value = _strict_host_int(expected_count, "expected_count")
        1 <= value <= 64 || throw(ArgumentError("expected_count must be within 1:64"))
        value
    end
    payload = strip(response)
    fence = match(r"\A\x60\x60\x60(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60\x60\x60\z"is, payload)
    fence === nothing || (payload = only(fence.captures))
    parsed = parse_qwen3_json(payload; strict=true)
    entries = parsed isa AbstractVector ? parsed : [parsed]
    1 <= length(entries) <= 64 || throw(ArgumentError("grounding response must contain 1 to 64 objects"))
    count === nothing || length(entries) == count || throw(ArgumentError("grounding object count differs from expected_count"))
    boxes = NTuple{4,Int}[_qwen3_vl_grounding_box_entry(entry) for entry in entries]
    length(unique(boxes)) == length(boxes) || throw(ArgumentError("grounding response contains duplicate boxes"))
    return boxes
end
