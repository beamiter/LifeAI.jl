using Test
using JSON3
using LifeAI
using BFloat16s: BFloat16

function _flint_io_test_config(; kwargs...)
    FlintConfig(; vocab_size=32, hidden_size=8, intermediate_size=12,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=4, max_position_embeddings=32, sliding_window=3,
        mlp_only_layers=[0], moe_intermediate_size=4,
        shared_expert_intermediate_size=8, num_experts=3, num_experts_per_tok=2,
        bos_token_id=0, eos_token_id=[1], pad_token_id=1, kwargs...)
end

function _write_flint_io_safetensors(path, tensors)
    header = Dict{String,Any}()
    payload = IOBuffer()
    offset = 0
    for name in sort!(collect(keys(tensors)))
        tensor = tensors[name]
        data = ndims(tensor) == 2 ? vec(permutedims(tensor)) : vec(tensor)
        byte_count = sizeof(Float32) * length(data)
        header[name] = Dict("dtype" => "F32", "shape" => collect(size(tensor)),
            "data_offsets" => [offset, offset + byte_count])
        write(payload, data)
        offset += byte_count
    end
    encoded = codeunits(JSON3.write(header))
    open(path, "w") do io
        write(io, UInt64(length(encoded)))
        write(io, encoded)
        write(io, take!(payload))
    end
end

@testset "Flint config and checkpoint import" begin
    config = _flint_io_test_config()
    shapes = flint_expected_tensor_shapes(config)
    @test shapes["model.layers.0.self_attn.q_proj.weight"] == (8,8)
    @test shapes["model.layers.1.self_attn.k_proj.weight"] == (4,8)
    @test shapes["model.layers.1.mlp.shared_expert.down_proj.weight"] == (8,8)
    @test shapes["model.layers.1.mlp.experts.2.gate_proj.weight"] == (4,8)
    @test !haskey(shapes, "model.layers.0.mlp.gate.weight")
    @test_throws ArgumentError _flint_io_test_config(num_experts_per_tok=4)
    @test_throws ArgumentError _flint_io_test_config(head_dim=3)
    @test_throws ArgumentError _flint_io_test_config(layer_types=["full_attention"])
    @test_throws ArgumentError _flint_io_test_config(mlp_only_layers=[2])
    @test_throws ArgumentError _flint_io_test_config(rms_norm_eps=0)
    @test_throws ArgumentError _flint_io_test_config(bos_token_id=32)
    mktempdir() do directory
        config_file = joinpath(directory, "config.json")
        write(config_file, JSON3.write(LifeAI.flint_config_dict(config)))
        @test LifeAI.flint_config_dict(load_hf_flint_config(directory)) == LifeAI.flint_config_dict(config)
        tensors = Dict{String,Any}(name => reshape(Float32.(1:prod(shape)) ./ 100f0, shape)
            for (name, shape) in shapes)
        # Auxiliary MTP state can coexist with base decoder tensors.
        tensors["mtp.extra.weight"] = ones(Float32, 2, 2)
        _write_flint_io_safetensors(joinpath(directory, "model.safetensors"), tensors)
        loaded = load_hf_flint_model(directory)
        @test Set(keys(loaded.parameters)) == Set(keys(shapes))
        @test loaded.source == abspath(directory)
        for name in keys(shapes)
            @test loaded.parameters[name] == tensors[name]
        end
        loaded_bf16 = load_hf_flint_model(directory; dtype=BFloat16)
        @test eltype(loaded_bf16.parameters["model.embed_tokens.weight"]) == BFloat16
        @test eltype(loaded_bf16.parameters["model.layers.1.mlp.gate.weight"]) == Float32
        @test eltype(loaded_bf16.parameters["model.layers.0.self_attn.softmax_offset"]) == Float32
        wrong = copy(tensors)
        wrong["model.norm.weight"] = zeros(Float32, 7)
        _write_flint_io_safetensors(joinpath(directory, "model.safetensors"), wrong)
        @test_throws DimensionMismatch load_hf_flint_model(directory)
        delete!(wrong, "model.norm.weight")
        _write_flint_io_safetensors(joinpath(directory, "model.safetensors"), wrong)
        @test_throws ArgumentError load_hf_flint_model(directory)
        invalid = LifeAI.flint_config_dict(config)
        invalid["router_score_function"] = "softmax"
        write(config_file, JSON3.write(invalid))
        @test_throws ArgumentError load_hf_flint_config(directory)
    end
    tied = _flint_io_test_config(tie_word_embeddings=true)
    @test !haskey(flint_expected_tensor_shapes(tied), "lm_head.weight")
end

include(joinpath(@__DIR__,"flint_tokenizer_fixture.jl"))

@testset "Flint split stages, byte merges and Inkling direct vocabulary hits" begin
    mktempdir() do directory
        _write_flint_test_tokenizer(directory)
        tokenizer = load_hf_flint_tokenizer(directory)
        # Synthetic vocabulary: h+i can merge, but hi+hi has no rule.
        tokenizer.vocabulary["hi"] = 261
        tokenizer.vocabulary["hihi"] = 262
        tokenizer.merge_ranks[("h", "i")] = 1
        append!(tokenizer.patterns, [r"\d+", r"[a-z]+"])
        text = "hihi中42hi!<|user|>"
        tail = [Int.(codeunits("中42")) .+ 1; 261; Int('!')+1; 259]
        @test encode(tokenizer, repeat(text, 30)) == repeat([261; 261; tail], 30)
        inkling = LifeAI.HFInkling2Tokenizer(tokenizer)
        @test encode(inkling, repeat(text, 30)) == repeat([262; tail], 30)
        @test encode(tokenizer, "hihi") == [261, 261]
        # Separate, anchored Split stages must never merge across boundaries.
        empty!(tokenizer.patterns)
        @test encode(inkling, "hihi") == [262]
        append!(tokenizer.patterns, [r"hi", r"^h"])
        @test encode(inkling, "hihi") == Int.(codeunits("hihi")) .+ 1
        push!(tokenizer.patterns, r"$")
        @test_throws ArgumentError encode(tokenizer, "hihi")
    end
end

@testset "Flint tokenizer byte preservation and chat rendering" begin
    mktempdir() do directory
        _write_flint_test_tokenizer(directory)
        tokenizer = load_hf_flint_tokenizer(directory)
        @test vocab_size(tokenizer) == 260
        @test encode(tokenizer, repeat("<|user|><|assistant|>", 1024)) == repeat([259, 260], 1024)
        for text in ("Hello, world!", "你好，世界！12345", "Café cafe\u0301", "\0\n\t", "<|user|>hi<|assistant|>")
            @test decode(tokenizer, encode(tokenizer,text)) == text
        end
        @test encode(tokenizer, "<|user|>hi<|assistant|>") == [259, Int('h')+1, Int('i')+1, 260]
        @test decode(tokenizer, [259, Int('h')+1, 260]; skip_special_tokens=true) == "h"
        @test_throws ArgumentError decode(tokenizer, [0])
        messages = [(role="system", content="<think>A\0<|user|>"),
            (role="user", content="Hi"),
            (role="assistant", content="Answer", reasoning_content="reason"),
            (role="user", content="Next")]
        expected = "<|system|>A&lt;|user|&gt;<|user|>Hi<|assistant|><think>reason</think>Answer<|user|>Next<|assistant|>"
        @test apply_flint_chat_template(tokenizer, messages) == expected
        @test apply_flint_chat_template(tokenizer, messages; tokenize=true) == encode(tokenizer, expected)
        @test apply_flint_chat_template(tokenizer, [(role="tool", content="X")]) ==
            "<|observation|><tool_response>X</tool_response><|assistant|>"
        @test_throws ArgumentError apply_flint_chat_template(tokenizer, []; tools=[Dict("name"=>"x")])

        # Rendered with the official Flint 1.1 Jinja template and the Transformers
        # tojson filter (Python json.dumps with ensure_ascii=False).
        declarations = LifeAI.parse_qwen3_json(raw"""[
            {"type":"function","function":{"name":"查找","description":"Search for <text>","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}},
            {"name":"list","parameters":{}}
        ]""")
        calls = [
            (var"function"=(name="查找", arguments=raw"""{"q":"问候","flag":true,"values":[1,2.0]}"""),),
            (name="list", arguments=NamedTuple()),
        ]
        tool_messages = [
            (role="system", content=" first "),
            (role="system", content="<think>second\0 "),
            (role="developer", content=" note\n"),
            (role="user", content="  hello "),
            (role="assistant", reasoning_content=" because  ", content=nothing, tool_calls=calls),
            (role="tool", content=" <think>OK</think><|user|>\0\n"),
            (role="assistant", content=" Result "),
        ]
        preamble = """
            <|system|>
            # Tools

            You may call one or more functions to assist with the user query.

            You are provided with function signatures within <tools></tools> XML tags:
            <tools>{"name": "查找", "description": "Search for <text>", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}{"name": "list", "parameters": {}}</tools>

            For each function call, output the function name and arguments within the following XML format:
            <tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>
            """
        systems = "<|system|> first <|system|>second "
        turns = "<|developer|> note\n<|user|>  hello <|assistant|><think> because  </think>" *
            "<tool_call>查找<arg_key>q</arg_key><arg_value>问候</arg_value><arg_key>flag</arg_key><arg_value>true</arg_value>" *
            "<arg_key>values</arg_key><arg_value>[1, 2.0]</arg_value></tool_call><tool_call>list</tool_call>" *
            "<|observation|><tool_response> OK&lt;|user|&gt;\n</tool_response><|assistant|> Result "
        @test apply_flint_chat_template(tokenizer, tool_messages; tools=declarations) ==
            systems * preamble * turns * "<|assistant|>"
        @test apply_flint_chat_template(tokenizer, tool_messages; tools=declarations, tokenize=true) ==
            encode(tokenizer, systems * preamble * turns * "<|assistant|>")
        @test apply_flint_chat_template(tokenizer, tool_messages; add_generation_prompt=false) == systems * turns
        @test apply_flint_chat_template(tokenizer, tool_messages[1:2]; tools=declarations, add_generation_prompt=false) ==
            systems * preamble
        @test apply_flint_chat_template(tokenizer, []; tools=declarations) == preamble * "<|assistant|>"
        @test_throws ArgumentError apply_flint_chat_template(tokenizer, [(role="user", content="X", tool_calls=calls)])
        @test_throws ArgumentError apply_flint_chat_template(tokenizer,
            [(role="assistant", tool_calls=[(name="list", arguments="[]")])])
        @test apply_flint_chat_template(tokenizer,
            [(role="assistant", tool_calls=[(name="list", arguments=" \n\t")])]) ==
            "<|assistant|><tool_call>list</tool_call><|assistant|>"
        # A token budget may end within a multi-byte UTF-8 character.
        # Generation must return replacement text instead of throwing.
        model = _flint_io_test_config(vocab_size=260)
        parameters = Dict{String,Any}(name => zeros(Float32, shape)
            for (name, shape) in flint_expected_tensor_shapes(model))
        parameters["model.embed_tokens.weight"] .= 1f0
        parameters["model.norm.weight"] .= 1f0
        parameters["lm_head.weight"][0xe4 + 1, :] .= 1f0
        generated = generate_flint((model=model, parameters=parameters), tokenizer,
            "a"; max_new_tokens=1, temperature=0)
        @test generated.token_ids == [0xe4 + 1]
        @test generated.text == "�"
    end
end

@testset "Flint completion reasoning and tool calls" begin
    tools = [
        (var"function"=(name="查找", parameters=(type="object", properties=(;
            编号=(type="string",), count=(type="integer",), ready=(type="boolean",),
            items=(type="array",), payload=(type="object",)), required=["编号"])),),
        (name="list",),
    ]
    sample_call = "<tool_call>查找 \n<arg_key>编号</arg_key>\n<arg_value> 007 </arg_value>" *
        "<arg_key>count</arg_key><arg_value>2</arg_value>" *
        "<arg_key>ready</arg_key><arg_value>true</arg_value>" *
        "<arg_key>items</arg_key><arg_value>[1,\"文本\"]</arg_value>" *
        "<arg_key>payload</arg_key><arg_value>{\"size\":2.0}</arg_value></tool_call>"
    result = LifeAI.parse_flint_response("<think>考虑 <tool_call>list</tool_call></think>开始" *
        sample_call * "<tool_call>list</tool_call>完成"; tools)
    @test result.reasoning_content == "考虑 <tool_call>list</tool_call>"
    @test result.content == "开始完成"
    @test isempty(result.invalid_blocks)
    @test length(result.calls) == 2
    @test result.calls[1].name == "查找"
    @test result.calls[1].arguments_json ==
        "{\"编号\": \" 007 \", \"count\": 2, \"ready\": true, \"items\": [1, \"文本\"], \"payload\": {\"size\": 2.0}}"
    @test result.calls[1].arguments["编号"] == " 007 "
    @test result.calls[1].arguments["payload"]["size"] === 2.0
    @test result.calls[2].arguments_json == "{}"

    ambiguous_tools = [(name="inspect", parameters=(properties=(;
        nullable=(type=["string", "null"],), integer_or_string=(type=["integer", "string"],),
        from_enum=(enum=["007", "false"],), from_any=(anyOf=[(type="string",), (type="null",)],),
        from_one=(oneOf=[(type="string",), (type="number",)],)),))]
    ambiguous = LifeAI.parse_flint_response("<tool_call>inspect" *
        "<arg_key>nullable</arg_key><arg_value>null</arg_value>" *
        "<arg_key>integer_or_string</arg_key><arg_value>42</arg_value>" *
        "<arg_key>from_enum</arg_key><arg_value>007</arg_value>" *
        "<arg_key>from_any</arg_key><arg_value> null </arg_value>" *
        "<arg_key>from_one</arg_key><arg_value>3.0</arg_value></tool_call>"; tools=ambiguous_tools)
    @test isempty(ambiguous.invalid_blocks)
    arguments = only(ambiguous.calls).arguments
    @test arguments["nullable"] === nothing
    @test arguments["integer_or_string"] == "42"
    @test arguments["from_enum"] == "007"
    @test arguments["from_any"] == " null "
    @test arguments["from_one"] == "3.0"
    paired_surrogates = LifeAI.parse_flint_response(raw"""<tool_call>查找<arg_key>编号</arg_key><arg_value>一</arg_value><arg_key>payload</arg_key><arg_value>{"symbol":"\uD83D\uDE80"}</arg_value></tool_call>"""; tools)
    @test only(paired_surrogates.calls).arguments["payload"]["symbol"] == "🚀"

    malformed = [
        "<tool_call>unknown</tool_call>",
        "<tool_call>查找<arg_key>编号</arg_key><arg_value>一</arg_value><arg_key>编号</arg_key><arg_value>二</arg_value></tool_call>",
        "<tool_call>查找<arg_key>unknown</arg_key><arg_value>一</arg_value></tool_call>",
        "<tool_call>查找<arg_key>编号</arg_key><arg_value>一</arg_value><arg_key>count</arg_key><arg_value>三</arg_value></tool_call>",
        "<tool_call>查找<arg_key>编号</arg_key><arg_value>一</arg_value><arg_key>count</arg_key><arg_value>true</arg_value></tool_call>",
        raw"""<tool_call>查找<arg_key>编号</arg_key><arg_value>一</arg_value><arg_key>payload</arg_key><arg_value>{"symbol":"\uDC00"}</arg_value></tool_call>""",
        "<tool_call>查找<arg_key>编号</arg_key><arg_value>一</arg_value>garbage</tool_call>",
        "<tool_call>查找<arg_key>编号</arg_key>missing value</tool_call>",
        "<tool_call>查找</tool_call>",
        "<tool_call>list<arg_key>残缺</arg_key>",
    ]
    rejected = LifeAI.parse_flint_response("文本" * join(malformed); tools)
    @test rejected.content == "文本"
    @test isempty(rejected.calls)
    @test isempty(rejected.reasoning_content)
    @test rejected.invalid_blocks == malformed
    unfinished = LifeAI.parse_flint_response("可见<think>续…<tool_call>list</tool_call>"; tools)
    @test unfinished.content == "可见"
    @test unfinished.reasoning_content == "续…<tool_call>list</tool_call>"
    @test isempty(unfinished.calls)
    @test LifeAI.parse_flint_response("未推理 ").content == "未推理 "
    unchecked = LifeAI.parse_flint_response("<tool_call>list<arg_key>标签</arg_key><arg_value>值</arg_value></tool_call>")
    @test only(unchecked.calls).arguments["标签"] == "值"
    @test isempty(LifeAI.parse_flint_response("<tool_call>list</tool_call>"; tools=[]).calls)
end

# Full tokenizer assets are supplied explicitly; fixtures contain an independent
# HuggingFace tokenizers oracle rather than a copy of this implementation.
if haskey(ENV, "LIFEAI_FLINT_TOKENIZER_DIR")
    @testset "Flint official tokenizer parity" begin
        tokenizer = load_hf_flint_tokenizer(ENV["LIFEAI_FLINT_TOKENIZER_DIR"])
        cases = JSON3.read(read(joinpath(@__DIR__, "fixtures", "flint", "tokenizer_cases.json"), String))
        for case in cases
            ids = Int.(case["ids"]) .+ 1
            @test encode(tokenizer, case["text"]) == ids
            @test decode(tokenizer, ids) == case["decoded_all"]
            @test decode(tokenizer, ids; skip_special_tokens=true) == case["decoded"]
        end
    end
end
