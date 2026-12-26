using Test
using Random: Xoshiro
using Lux
using JSON3
using LifeAI:
    GPTModel,
    HFAddedToken,
    HFQwen3Tokenizer,
    TrainerGPT,
    apply_qwen3_chat_template,
    decode,
    decode_bytes,
    encode,
    generate_hf_text,
    hf_byte_unicode_alphabet,
    hf_qwen3_pretokenize,
    init_train_state,
    load_checkpoint,
    load_hf_qwen3_bundle,
    load_hf_qwen3_tokenizer,
    load_safetensors,
    load_tokenizer,
    save_checkpoint,
    save_tokenizer,
    special_token_id,
    token_byte_length,
    tokenizer_config,
    tokenizer_fingerprint,
    vocab_size

isdefined(@__MODULE__, :qwen3_tokenizer_fixture_payloads) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))

@testset "Qwen3 added token construction is strict" begin
    source = "token"
    token = HFAddedToken(
        Int32(259),
        SubString(source, 1, 5),
        false,
        false,
        false,
        false,
        true,
    )
    @test token.id === 259
    @test token.content == "token"
    @test token.content isa String
    @test token.special

    oversized = big(typemax(Int)) + 1
    base = (1, "x", false, false, false, false, false)
    invalid_values = (
        (Base.setindex(base, true, 1), "added token id must be an integer"),
        (Base.setindex(base, 1.0, 1), "added token id must be an integer"),
        (
            Base.setindex(base, oversized, 1),
            "added token id is outside the host integer range",
        ),
        (Base.setindex(base, 0, 1), "added token id must be positive"),
        (
            Base.setindex(base, 42, 2),
            "added token content must be a string",
        ),
        (
            Base.setindex(base, "", 2),
            "added token content must not be empty",
        ),
    )
    for (arguments, message) in invalid_values
        failure = try
            HFAddedToken(arguments...)
            nothing
        catch caught
            caught
        end
        @test failure isa ArgumentError
        @test sprint(showerror, failure) == "ArgumentError: $message"
    end

    flag_names = ("single_word", "lstrip", "rstrip", "normalized", "special")
    for (offset, flag_name) in enumerate(flag_names)
        arguments = Base.setindex(base, 1, offset + 2)
        failure = try
            HFAddedToken(arguments...)
            nothing
        catch caught
            caught
        end
        @test failure isa ArgumentError
        @test sprint(showerror, failure) ==
            "ArgumentError: added token $flag_name must be Bool"
    end
    for position in 3:6
        arguments = Base.setindex(base, true, position)
        @test_throws ArgumentError HFAddedToken(arguments...)
    end
end

@testset "Qwen3 byte alphabet and imported BPE" begin
    alphabet = hf_byte_unicode_alphabet()
    @test length(alphabet.byte_to_char) == 256
    @test length(alphabet.char_to_byte) == 256
    @test all(alphabet.char_to_byte[alphabet.byte_to_char[UInt8(byte)]] == byte for byte in 0:255)

    mktempdir() do directory
        payloads = qwen3_tokenizer_fixture_payloads()
        vocabulary = payloads.tokenizer["model"]["vocab"]
        missing_id = pop!(vocabulary, "A")
        vocabulary["AA"] = missing_id
        write_qwen3_tokenizer_fixture(directory; payloads)
        failure = try
            load_hf_qwen3_tokenizer(directory)
            nothing
        catch caught
            caught
        end
        @test failure isa ArgumentError
        @test sprint(showerror, failure) ==
            "ArgumentError: BPE vocabulary must contain all 256 " *
            "byte-alphabet tokens when byte_fallback=false"
    end

    mktempdir() do directory
        write_qwen3_tokenizer_fixture(directory)
        tokenizer = load_hf_qwen3_tokenizer(directory; revision="qwen3_tokenizer-test")
        @test tokenizer isa HFQwen3Tokenizer
        @test vocab_size(tokenizer) == 263
        @test tokenizer.model_vocabulary_size == 258
        @test tokenizer_config(tokenizer).merge_count == 2
        @test tokenizer_config(tokenizer).revision == "qwen3_tokenizer-test"
        @test special_token_id(tokenizer, :bos) == 259
        @test special_token_id(tokenizer, :eos) == 261
        @test special_token_id(tokenizer, :pad) == 259
        @test special_token_id(tokenizer, :unk) === nothing
        @test tokenizer.eos_ids == [261, 259]

        fields = ntuple(
            index -> getfield(tokenizer, index),
            fieldcount(HFQwen3Tokenizer),
        )
        @test_throws MethodError HFQwen3Tokenizer(fields...)
        malformed_fields = Base.setindex(fields, true, 4)
        @test_throws MethodError HFQwen3Tokenizer(malformed_fields...)

        @test getfield(tokenizer, :eos_ids) == (261, 259)
        vocabulary_snapshot = tokenizer.vocabulary
        vocabulary_snapshot["hi"] = 1
        empty!(tokenizer.id_to_token)
        empty!(tokenizer.token_bytes[258])
        empty!(tokenizer.merge_ranks)
        empty!(tokenizer.added_tokens)
        empty!(tokenizer.added_by_content)
        empty!(tokenizer.special_ids)
        empty!(tokenizer.eos_ids)
        @test tokenizer.vocabulary["hi"] == 257
        @test length(tokenizer.id_to_token) == 263
        @test tokenizer.token_bytes[258] == codeunits("hi!")
        @test length(tokenizer.merge_ranks) == 2
        @test length(tokenizer.added_tokens) == 5
        @test haskey(tokenizer.added_by_content, "<|im_start|>")
        @test tokenizer.special_ids == Set([259, 260, 261])
        @test tokenizer.eos_ids == [261, 259]

        @test encode(tokenizer, "hi!") == [257, 34]
        @test encode(tokenizer, "hi"; add_special_tokens=true) == [257]
        @test encode(tokenizer, "hi"; add_special_tokens=false) == [257]
        @test decode(tokenizer, [258]) == "hi!"
        @test encode(tokenizer, "e\u0301") == [196, 170]
        @test decode(tokenizer, encode(tokenizer, "e\u0301")) == "é"
        pretokenized = hf_qwen3_pretokenize(tokenizer, "e\u0301 hi!")
        @test pretokenized.normalized == "é hi!"
        @test [piece.text for piece in pretokenized.pieces] == ["é", " hi", "!"]
        @test [(piece.character_start, piece.character_stop) for piece in pretokenized.pieces] ==
              [(0, 1), (1, 4), (4, 5)]
        @test [(piece.byte_start, piece.byte_stop) for piece in pretokenized.pieces] ==
              [(0, 2), (2, 5), (5, 6)]

        added = encode(tokenizer, "<|im_start|>hi<|im_end|><think>x</think>")
        @test added == [260, 257, 261, 262, 121, 263]
        @test decode(tokenizer, added) == "<|im_start|>hi<|im_end|><think>x</think>"
        @test decode(tokenizer, added; skip_special_tokens=true) == "hi<think>x</think>"
        @test decode_bytes(tokenizer, added; skip_special_tokens=true) ==
              Vector{UInt8}(codeunits("hi<think>x</think>"))
        @test decode_bytes(tokenizer, Int32[258]) ==
              Vector{UInt8}(codeunits("hi!"))
        @test token_byte_length(tokenizer, big(258)) == 3
        too_large = big(typemax(Int)) + 1
        for (raw_id, message) in (
            (true, "token id true is not an integer"),
            (1.5, "token id 1.5 is not an integer"),
            (too_large, "token id is outside the host integer range"),
        )
            for call in (
                () -> decode_bytes(tokenizer, [raw_id]),
                () -> token_byte_length(tokenizer, raw_id),
            )
                failure = try
                    call()
                    nothing
                catch caught
                    caught
                end
                @test failure isa ArgumentError
                @test sprint(showerror, failure) == "ArgumentError: $message"
            end
        end
        @test_throws ArgumentError decode(tokenizer, [0])
        @test_throws ArgumentError decode(tokenizer, [264])
        @test_throws ArgumentError decode(tokenizer, [1.5])
    end
end

@testset "Qwen3 repeated pieces preserve byte, merge and added-token boundaries" begin
    mktempdir() do directory
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
        # This fixture maps bytes to byte+1. Its "hi!" merge cannot cross
        # the regex split between the word and punctuation.
        byte_ids(text) = Int.(codeunits(text)) .+ 1
        chunks = [
            ("<|im_start|>", [260]),
            ("hi! hi hi", [257, 34, 33, 257, 33, 257]),
            (" 北京 🐈 e\u0301 é\r\n", byte_ids(" 北京 🐈 é é\r\n")),
            ("<think>", [262]),
            (repeat("hi", 65), fill(257, 65)),
            ("</think>", [263]),
            ("hi!", [257, 34]),
            ("<|im_end|>", [261]),
        ]
        text = repeat(join(first.(chunks)), 32)
        expected = repeat(reduce(vcat, last.(chunks)), 32)
        @test encode(tokenizer, SubString(text)) == expected
        @test encode(tokenizer, text; add_special_tokens=true) == expected
        @test isempty(encode(tokenizer, ""))

        # Exercise more unique pieces than fit in the cache, then revisit
        # both ends of the input after the output vector has grown.
        unique_words = join(Char.(0x4e00:0x52ff), " ")
        expanded = repeat(unique_words * "\n", 2)
        @test encode(tokenizer, expanded) == byte_ids(expanded)

        payloads = qwen3_tokenizer_fixture_payloads()
        empty!(payloads.tokenizer["model"]["merges"])
        other = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory; payloads))
        @test encode(other, "hi hi hi") == byte_ids("hi hi hi")
        @test encode(tokenizer, "hi hi hi") == [257, 33, 257, 33, 257]

        # The longest match at the same offset wins. A token that overlapped
        # that match must still be found at its next valid occurrence.
        for (entry, content) in zip(payloads.tokenizer["added_tokens"][4:5],
                                    ("<|im_start|>甲", "甲<|im_end|>"))
            entry["content"] = content
            payloads.tokenizer_config["added_tokens_decoder"][string(entry["id"])]["content"] = content
        end
        overlapping = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory; payloads))
        @test encode(overlapping, "<|im_start|>甲<|im_end|>甲<|im_end|><|im_start|>") ==
              [262, 261, 263, 260]
    end
end

@testset "Qwen3 basic chat template" begin
    mktempdir() do directory
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
        user_prompt = apply_qwen3_chat_template(
            tokenizer,
            [(role="user", content="Hi")];
            enable_thinking=false,
        )
        @test user_prompt ==
              "<|im_start|>user\nHi<|im_end|>\n" *
              "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        @test apply_qwen3_chat_template(
            tokenizer,
            [(role="system", content="S"), (role="user", content="U")];
            add_generation_prompt=false,
        ) == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
        history = [
            (role="user", content="U"),
            (role="assistant", content="A"),
            (role="user", content="V"),
        ]
        @test apply_qwen3_chat_template(tokenizer, history; enable_thinking=true) ==
              "<|im_start|>user\nU<|im_end|>\n" *
              "<|im_start|>assistant\nA<|im_end|>\n" *
              "<|im_start|>user\nV<|im_end|>\n" *
              "<|im_start|>assistant\n"
        reasoning = [
            (role="user", content="U"),
            (role="assistant", content="<think>\nR\n</think>\nA"),
        ]
        @test occursin("<think>\nR\n</think>\n\nA<|im_end|>",
            apply_qwen3_chat_template(tokenizer, reasoning; enable_thinking=false))
        @test_throws ArgumentError apply_qwen3_chat_template(tokenizer, [])
        @test_throws ArgumentError apply_qwen3_chat_template(
            tokenizer,
            [(role="tool", content="result")],
        )
        @test_throws ArgumentError apply_qwen3_chat_template(
            tokenizer,
            [(role="assistant", content="A", tool_calls=[(; name="x")])],
        )
    end
end

@testset "Qwen3 tokenizer fail-closed config parsing" begin
    mktempdir() do directory
        @test_throws ArgumentError load_hf_qwen3_tokenizer(directory)
    end

    duplicate_error = directory -> begin
        failure = try
            load_hf_qwen3_tokenizer(directory)
            nothing
        catch caught
            caught
        end
        @test failure isa ArgumentError
        return sprint(showerror, failure)
    end
    duplicate_root_cases = (
        (
            :tokenizer,
            "version",
            "shadow-version",
            "duplicate tokenizer.json field(s): version",
        ),
        (
            :tokenizer_config,
            "tokenizer_class",
            "ShadowTokenizer",
            "duplicate tokenizer_config.json field(s): tokenizer_class",
        ),
        (
            :generation_config,
            "do_sample",
            false,
            "duplicate generation_config.json field(s): do_sample",
        ),
    )
    for (document, field, value, message) in duplicate_root_cases
        mktempdir() do directory
            write_qwen3_tokenizer_fixture(directory)
            shadow_qwen3_tokenizer_fixture_root_field(
                directory,
                document,
                field,
                value,
            )
            @test duplicate_error(directory) == "ArgumentError: $message"
        end
    end

    mktempdir() do directory
        payloads = qwen3_tokenizer_fixture_payloads()
        payloads.tokenizer["z_future"] = true
        payloads.tokenizer["a_future"] = true
        write_qwen3_tokenizer_fixture(directory; payloads)
        shadow_qwen3_tokenizer_fixture_root_field(
            directory,
            :tokenizer,
            "z_future",
            false,
        )
        shadow_qwen3_tokenizer_fixture_root_field(
            directory,
            :tokenizer,
            "a_future",
            false,
        )
        @test duplicate_error(directory) ==
            "ArgumentError: duplicate tokenizer.json field(s): a_future, z_future"
    end

    mktempdir() do directory
        write_qwen3_tokenizer_fixture(directory)
        shadow_qwen3_tokenizer_fixture_root_field(
            directory,
            :generation_config,
            "do_sample",
            false,
        )
        shadow_qwen3_tokenizer_fixture_root_field(
            directory,
            :tokenizer_config,
            "tokenizer_class",
            "ShadowTokenizer",
        )
        @test duplicate_error(directory) ==
            "ArgumentError: duplicate tokenizer_config.json field(s): tokenizer_class"
        shadow_qwen3_tokenizer_fixture_root_field(
            directory,
            :tokenizer,
            "version",
            "shadow-version",
        )
        @test duplicate_error(directory) ==
            "ArgumentError: duplicate tokenizer.json field(s): version"
    end

    nested_duplicate_cases = (
        (
            :tokenizer,
            "type",
            "NFC",
            "NFKC",
            1,
            "duplicate tokenizer.json normalizer field(s): type",
        ),
        (
            :tokenizer,
            "type",
            "Sequence",
            "FutureSequence",
            1,
            "duplicate tokenizer.json pre_tokenizer field(s): type",
        ),
        (
            :tokenizer,
            "behavior",
            "Isolated",
            "Removed",
            1,
            "duplicate tokenizer.json Split field(s): behavior",
        ),
        (
            :tokenizer,
            "Regex",
            QWEN3_TOKENIZER_FIXTURE_REGEX,
            "bad-pattern",
            1,
            "duplicate tokenizer.json Split pattern field(s): Regex",
        ),
        (
            :tokenizer,
            "use_regex",
            false,
            true,
            1,
            "duplicate tokenizer.json ByteLevel pre-tokenizer field(s): use_regex",
        ),
        (
            :tokenizer,
            "trim_offsets",
            false,
            true,
            2,
            "duplicate tokenizer.json post_processor field(s): trim_offsets",
        ),
        (
            :tokenizer,
            "add_prefix_space",
            false,
            true,
            3,
            "duplicate tokenizer.json decoder field(s): add_prefix_space",
        ),
        (
            :tokenizer,
            "type",
            "BPE",
            "FutureModel",
            1,
            "duplicate tokenizer.json model field(s): type",
        ),
        (
            :tokenizer,
            "content",
            "<|endoftext|>",
            "shadow-token",
            1,
            "duplicate tokenizer.json added token field(s): content",
        ),
        (
            :tokenizer_config,
            "content",
            "<|endoftext|>",
            "shadow-token",
            1,
            "duplicate added_tokens_decoder[258] field(s): content",
        ),
    )
    for (document, field, original, shadow, occurrence, message) in
        nested_duplicate_cases
        mktempdir() do directory
            write_qwen3_tokenizer_fixture(directory)
            shadow_qwen3_tokenizer_fixture_nested_field(
                directory,
                document,
                field,
                original,
                shadow;
                occurrence,
            )
            @test duplicate_error(directory) == "ArgumentError: $message"
        end
    end

    mktempdir() do directory
        payloads = qwen3_tokenizer_fixture_payloads()
        payloads.tokenizer["model"]["type"] = "FutureModel"
        write_qwen3_tokenizer_fixture(directory; payloads)
        shadow_qwen3_tokenizer_fixture_nested_field(
            directory,
            :tokenizer,
            "type",
            "FutureModel",
            "BPE",
        )
        @test duplicate_error(directory) ==
            "ArgumentError: duplicate tokenizer.json model field(s): type"
    end

    mktempdir() do directory
        payloads = qwen3_tokenizer_fixture_payloads()
        write_qwen3_tokenizer_fixture(directory; payloads)
        shadow_qwen3_tokenizer_fixture_nested_field(
            directory,
            :tokenizer,
            "!",
            33,
            999,
        )
        @test duplicate_error(directory) ==
            "ArgumentError: duplicate BPE token id 33"

        write_qwen3_tokenizer_fixture(directory; payloads)
        decoder_entry = payloads.tokenizer_config["added_tokens_decoder"]["258"]
        shadow_qwen3_tokenizer_fixture_nested_field(
            directory,
            :tokenizer_config,
            "258",
            decoder_entry,
            decoder_entry,
        )
        @test duplicate_error(directory) ==
            "ArgumentError: added_tokens_decoder does not cover every tokenizer added token"
    end

    mutations = [
        payloads -> (payloads.tokenizer["normalizer"]["type"] = "NFKC"),
        payloads -> (payloads.tokenizer["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] = "\\w+"),
        payloads -> (payloads.tokenizer["added_tokens"][1]["lstrip"] = true),
        payloads -> (payloads.tokenizer["model"]["vocab"]["!"] = 1),
        payloads -> (payloads.tokenizer_config["added_tokens_decoder"]["258"]["content"] = "bad"),
        payloads -> push!(payloads.tokenizer_config["additional_special_tokens"], "bad"),
        payloads -> (payloads.tokenizer_config["chat_template"] = "changed-template"),
        payloads -> (payloads.generation_config["pad_token_id"] = 999),
    ]
    for mutate! in mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            @test_throws ArgumentError load_hf_qwen3_tokenizer(directory)
        end
    end

    tokenizer_root_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer["future_pipeline_stage"] =
                    Dict("type" => "Danger")
            ),
            "unsupported tokenizer.json fields: future_pipeline_stage",
        ),
        (
            payloads -> begin
                payloads.tokenizer["z_future"] = true
                payloads.tokenizer["a_future"] = true
            end,
            "unsupported tokenizer.json fields: a_future, z_future",
        ),
        (
            payloads -> (
                payloads.tokenizer["added_tokens_decoder"] = Dict{String,Any}()
            ),
            "unsupported tokenizer.json fields: added_tokens_decoder",
        ),
        (
            payloads -> delete!(payloads.tokenizer, "decoder"),
            "missing `decoder` in tokenizer.json",
        ),
    )
    for (mutate!, message) in tokenizer_root_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    tokenizer_config_root_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer_config["future_behavior"] = true
            ),
            "unsupported tokenizer_config.json fields: future_behavior",
        ),
        (
            payloads -> begin
                payloads.tokenizer_config["z_future"] = true
                payloads.tokenizer_config["a_future"] = true
            end,
            "unsupported tokenizer_config.json fields: a_future, z_future",
        ),
        (
            payloads -> (
                payloads.tokenizer_config["model"] = Dict{String,Any}()
            ),
            "unsupported tokenizer_config.json fields: model",
        ),
        (
            payloads -> delete!(payloads.tokenizer_config, "errors"),
            "missing `errors` in tokenizer_config.json",
        ),
    )
    for (mutate!, message) in tokenizer_config_root_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    pipeline_object_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer["normalizer"]["future_behavior"] = "enabled"
            ),
            "unsupported tokenizer.json normalizer fields: future_behavior",
        ),
        (
            payloads -> delete!(payloads.tokenizer["normalizer"], "type"),
            "missing `type` in tokenizer.json normalizer",
        ),
    )
    for (mutate!, message) in pipeline_object_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    pretokenizer_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer["pre_tokenizer"]["future_behavior"] = true
            ),
            "unsupported tokenizer.json pre_tokenizer fields: future_behavior",
        ),
        (
            payloads -> (
                payloads.tokenizer["pre_tokenizer"]["pretokenizers"][1][
                    "future_behavior"
                ] = true
            ),
            "unsupported tokenizer.json Split fields: future_behavior",
        ),
        (
            payloads -> (
                payloads.tokenizer["pre_tokenizer"]["pretokenizers"][1][
                    "pattern"
                ]["future_behavior"] = "enabled"
            ),
            "unsupported tokenizer.json Split pattern fields: future_behavior",
        ),
        (
            payloads -> delete!(
                payloads.tokenizer["pre_tokenizer"],
                "pretokenizers",
            ),
            "missing `pretokenizers` in tokenizer.json pre_tokenizer",
        ),
        (
            payloads -> delete!(
                payloads.tokenizer["pre_tokenizer"]["pretokenizers"][1],
                "behavior",
            ),
            "missing `behavior` in tokenizer.json Split",
        ),
        (
            payloads -> delete!(
                payloads.tokenizer["pre_tokenizer"]["pretokenizers"][1][
                    "pattern"
                ],
                "Regex",
            ),
            "missing `Regex` in tokenizer.json Split pattern",
        ),
    )
    for (mutate!, message) in pretokenizer_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    model_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer["model"]["future_behavior"] = true
            ),
            "unsupported tokenizer.json model fields: future_behavior",
        ),
        (
            payloads -> (
                payloads.tokenizer["model"]["added_tokens_decoder"] =
                    Dict{String,Any}()
            ),
            "unsupported tokenizer.json model fields: added_tokens_decoder",
        ),
        (
            payloads -> delete!(payloads.tokenizer["model"], "merges"),
            "missing `merges` in tokenizer.json model",
        ),
    )
    for (mutate!, message) in model_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    byte_level_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer["pre_tokenizer"]["pretokenizers"][2][
                    "future_behavior"
                ] = true
            ),
            "unsupported tokenizer.json ByteLevel pre-tokenizer fields: future_behavior",
        ),
        (
            payloads -> (
                payloads.tokenizer["post_processor"]["future_behavior"] = true
            ),
            "unsupported tokenizer.json post_processor fields: future_behavior",
        ),
        (
            payloads -> (
                payloads.tokenizer["decoder"]["future_behavior"] = true
            ),
            "unsupported tokenizer.json decoder fields: future_behavior",
        ),
        (
            payloads -> delete!(
                payloads.tokenizer["pre_tokenizer"]["pretokenizers"][2],
                "use_regex",
            ),
            "missing `use_regex` in tokenizer.json ByteLevel pre-tokenizer",
        ),
    )
    for (mutate!, message) in byte_level_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    added_token_field_mutations = (
        (
            payloads -> (
                payloads.tokenizer["added_tokens"][1]["future_behavior"] = true
            ),
            "unsupported tokenizer.json added token fields: future_behavior",
        ),
        (
            payloads -> begin
                entry = payloads.tokenizer["added_tokens"][1]
                entry["z_future"] = true
                entry["a_future"] = true
            end,
            "unsupported tokenizer.json added token fields: a_future, z_future",
        ),
        (
            payloads -> (
                payloads.tokenizer_config["added_tokens_decoder"]["258"][
                    "future_behavior"
                ] = true
            ),
            "unsupported added_tokens_decoder[258] fields: future_behavior",
        ),
        (
            payloads -> (
                payloads.tokenizer_config["added_tokens_decoder"]["258"]["id"] =
                    258
            ),
            "unsupported added_tokens_decoder[258] fields: id",
        ),
        (
            payloads -> delete!(
                payloads.tokenizer["added_tokens"][1],
                "content",
            ),
            "missing `content` in tokenizer.json added token",
        ),
        (
            payloads -> delete!(
                payloads.tokenizer_config["added_tokens_decoder"]["258"],
                "content",
            ),
            "missing `content` in added_tokens_decoder[258]",
        ),
    )
    for (mutate!, message) in added_token_field_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    set_bpe_token_id! = function(payloads, value)
        vocabulary = payloads.tokenizer["model"]["vocab"]
        widened = Dict{String,Any}(
            String(token) => id for (token, id) in pairs(vocabulary)
        )
        widened["!"] = value
        payloads.tokenizer["model"]["vocab"] = widened
        return payloads
    end
    token_id_mutations = (
        (
            payloads -> set_bpe_token_id!(payloads, true),
            "BPE token id must be an integer",
        ),
        (
            payloads -> set_bpe_token_id!(payloads, big(typemax(Int)) + 1),
            "BPE token id must be an integer",
        ),
        (
            payloads -> set_bpe_token_id!(payloads, typemax(Int)),
            "BPE token id is outside the one-based token id range",
        ),
        (
            payloads -> (payloads.tokenizer["added_tokens"][1]["id"] = true),
            "added token id must be an integer",
        ),
        (
            payloads -> (
                payloads.tokenizer["added_tokens"][1]["id"] = typemax(Int)
            ),
            "added token id is outside the one-based token id range",
        ),
        (
            payloads -> (
                payloads.tokenizer["added_tokens"][1]["id"] =
                    big(typemax(Int)) + 1
            ),
            "added token id must be an integer",
        ),
        (
            payloads -> (payloads.tokenizer["added_tokens"][1]["id"] = -1),
            "added token id must be non-negative",
        ),
    )
    for (mutate!, message) in token_id_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    generation_mutations = (
        (
            payloads -> (payloads.tokenizer_config["model_max_length"] = true),
            "model_max_length must be an integer",
        ),
        (
            payloads -> (payloads.tokenizer_config["model_max_length"] = 0),
            "model_max_length must be a positive integer",
        ),
        (
            payloads -> (payloads.generation_config["bos_token_id"] = true),
            "`bos_token_id` must be an integer",
        ),
        (
            payloads -> (payloads.generation_config["eos_token_id"] = true),
            "`eos_token_id` must be an integer",
        ),
        (
            payloads -> (payloads.generation_config["top_k"] = true),
            "top_k must be an integer",
        ),
        (
            payloads -> (payloads.generation_config["top_k"] = 0),
            "top_k must be a positive integer",
        ),
        (
            payloads -> (payloads.generation_config["temperature"] = true),
            "temperature must be a finite positive number",
        ),
        (
            payloads -> (payloads.generation_config["temperature"] = 1.0e100),
            "temperature must be a finite positive number",
        ),
        (
            payloads -> (payloads.generation_config["top_p"] = true),
            "top_p must be in (0, 1]",
        ),
        (
            payloads -> (payloads.generation_config["top_p"] = 1.0e-100),
            "top_p must be in (0, 1]",
        ),
    )
    for (mutate!, message) in generation_mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            failure = try
                load_hf_qwen3_tokenizer(directory)
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end
end

@testset "Qwen3 tokenizer artifact and checkpoint round-trip" begin
    mktempdir() do directory
        tokenizer_dir = joinpath(directory, "tokenizer")
        tokenizer = load_hf_qwen3_tokenizer(
            write_qwen3_tokenizer_fixture(tokenizer_dir);
            revision="artifact-revision",
        )
        artifact_path = joinpath(directory, "tokenizer.toml")
        save_tokenizer(artifact_path, tokenizer)
        restored = load_tokenizer(artifact_path)
        @test restored isa HFQwen3Tokenizer
        @test tokenizer_fingerprint(restored) == tokenizer_fingerprint(tokenizer)
        @test encode(restored, "hi! <think>x</think>") ==
              encode(tokenizer, "hi! <think>x</think>")

        model = GPTModel(vocab_size(tokenizer) + 3, 8, 2, 1; max_seq_len=8)
        trainer = TrainerGPT(learning_rate=1.0f-3, return_gradients=false)
        state = init_train_state(Xoshiro(808), model, trainer)
        checkpoint_path = joinpath(directory, "qwen3_tokenizer.checkpoint")
        save_checkpoint(checkpoint_path, model, tokenizer, trainer, state)
        checkpoint = load_checkpoint(checkpoint_path; backend=:zygote)
        @test checkpoint.tokenizer isa HFQwen3Tokenizer
        @test checkpoint.model.vocab_size == vocab_size(tokenizer) + 3
        @test tokenizer_fingerprint(checkpoint.tokenizer) == tokenizer_fingerprint(tokenizer)
    end
end

@testset "Qwen3 host text generation cache matrix" begin
    mktempdir() do directory
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
        model = GPTModel(
            vocab_size(tokenizer),
            8,
            2,
            1;
            max_seq_len=8,
            use_rope=true,
            norm_type=:rmsnorm,
            mlp_type=:swiglu,
            tie_embeddings=true,
        )
        parameters, states = Lux.setup(Xoshiro(809), model)
        bundle = (; model, parameters, states, tokenizer)
        results = Dict(
            mode => generate_hf_text(
                bundle,
                "hi";
                cache=mode,
                max_new_tokens=2,
                stop_token_ids=Int[],
            ) for mode in (:full, :dynamic, :static)
        )
        @test results[:full].prompt_ids == [257]
        @test results[:full].token_ids == results[:dynamic].token_ids == results[:static].token_ids
        @test results[:full].generated_ids == results[:dynamic].generated_ids == results[:static].generated_ids
        @test length(results[:dynamic].trace) == 2
        @test results[:dynamic].stop_reason == :length
        @test results[:dynamic].completion == decode(tokenizer, results[:dynamic].generated_ids; errors=:replace)
        for mode in (:full, :dynamic, :static)
            common = (; cache=mode, max_new_tokens=4, capture_logits=true,
                stop_token_ids=Int[], repetition_window=2)
            plain = generate_hf_text(bundle, "hi"; common...)
            adjusted = generate_hf_text(bundle, "hi"; common..., repetition_penalty=1.5)
            scored = generate_hf_text(bundle, "hi"; common..., repetition_penalty=1.5,
                capture_logits=false, top_logprobs=Int32(3))
            @test scored.generated_ids == adjusted.generated_ids
            @test !hasproperty(plain.trace[1], :model_logprob)
            for (step, ref) in zip(scored.trace, adjusted.trace)
                logits = Float64.(ref.logits)
                @test step.logits === nothing
                @test step.model_logprob ≈ logits[step.token_id] - log(sum(exp, logits))
                @test [t.token_id for t in step.top_logprobs] == sortperm(logits; rev=true)[1:3]
            end
            @test plain.trace[1].logits == adjusted.trace[1].logits
            @test !hasproperty(plain.trace[1], :penalized_count)
            history = copy(adjusted.prompt_ids)
            for step in adjusted.trace
                expected = copy(step.logits)
                prior = unique(last(history, 2))
                for id in prior
                    x = expected[id]
                    expected[id] = x < 0 ? x * 1.5f0 : x / 1.5f0
                end
                @test step.penalized_count == length(prior)
                @test step.token_id == argmax(expected)
                @test step.top_logit == maximum(expected)
                push!(history, step.token_id)
            end
            sampled = generate_hf_text(bundle, "hi"; common..., strategy=:sample,
                repetition_penalty=1.5, penalize_prompt=false, top_k=1,
                sample_uniforms=fill(0.5, 4), top_logprobs=0)
            @test all(t -> t.model_logprob < 0 && isempty(t.top_logprobs), sampled.trace)
            @test all(t -> t.sampled_probability == 1, sampled.trace)
            @test sampled.trace[1].penalized_count == 0
            @test sampled.trace[2].penalized_count == 1
            @test sampled.generated_ids[1] == plain.generated_ids[1]
        end
        for bad in ((; repetition_penalty=true), (; repetition_penalty=0),
                    (; repetition_penalty=1e-100), (; repetition_penalty=1e100),
                    (; repetition_penalty=Inf), (; repetition_penalty=NaN),
                    (; repetition_window=0), (; repetition_window=false),
                    (; repetition_window=1.5), (; repetition_window=big(typemax(Int)) + 1),
                    (; penalize_prompt=1), (; top_logprobs=true), (; top_logprobs=1.0),
                    (; top_logprobs=-1), (; top_logprobs=model.vocab_size + 1),
                    (; top_logprobs=big(typemax(Int)) + 1))
            @test_throws ArgumentError generate_hf_text(bundle, "hi"; max_new_tokens=0, bad...)
        end
        @test_throws ArgumentError generate_hf_text(bundle, ""; max_new_tokens=1)
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; strategy=:unknown)
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; cache=:xla)
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; on_text=42, max_new_tokens=1)
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; decode_errors=:unknown,
            max_new_tokens=1, on_token=id -> error("unexpected token"))

        # Tie every logit so explicit draws choose predictable vocabulary IDs.
        fill!(parameters.token_embedding.weight, 0)
        @testset "prefix-constrained labels with shared branches" begin
            # Zero logits make each choice uniform over outgoing IDs. The
            # repeated path must not give its first branch extra weight.
            path(s) = encode(tokenizer, s; add_special_tokens=false)
            paths = path.(["adz", "ab", "ace", "ab", "xy"])
            a, b, c, d, e = path("abcde")
            x, y = path("xy")
            eos = first(tokenizer.eos_ids)
            budget = 5
            for mode in (:full, :dynamic, :static)
                mutable_paths = deepcopy(paths)
                pieces = String[]
                seen = Int[]
                function change_inputs(id)
                    push!(seen, id)
                    foreach(empty!, mutable_paths)
                    empty!(mutable_paths)
                end
                output = generate_hf_text(bundle, "hi"; cache=mode, strategy=:sample,
                    temperature=1, top_k=10, top_p=1, sample_uniforms=[0.1, 0.5, 0.2, 0.2, 0.2],
                    max_new_tokens=budget, allowed_token_sequences=mutable_paths,
                    capture_distribution=true, top_logprobs=1, on_token=change_inputs,
                    on_text=s -> push!(pieces, s), stop_strings="ce!")
                @test output.generated_ids == seen == [a, c, e]
                @test output.stop_reason === :sequence
                @test output.completion == join(pieces) == "ace"
                @test [t.distribution.token_ids for t in output.trace] == [[a, x], [b, c, d], [e]]
                @test [t.sampled_probability for t in output.trace] ≈ [1/2, 1/3, 1]
                @test all(t -> t.model_logprob ≈ -log(vocab_size(tokenizer)), output.trace)
                @test all(t -> only(t.top_logprobs).token_id == 1, output.trace)
                greedy = generate_hf_text(bundle, "hi"; cache=mode, strategy=:greedy,
                    max_new_tokens=3, allowed_token_sequences=paths, logit_bias=Dict(d => 1))
                @test greedy.completion == "adz"
                @test greedy.stop_reason === :sequence
                shorter = generate_hf_text(bundle, "hi"; cache=mode, strategy=:greedy,
                    max_new_tokens=budget, allowed_token_sequences=paths, logit_bias=Dict(x => 2))
                @test shorter.generated_ids == [x, y]
                @test shorter.stop_reason === :sequence
            end
            force(ids; kw...) = generate_hf_text(bundle, "hi"; max_new_tokens=budget,
                allowed_token_sequences=(ids,), strategy=:greedy, kw...)
            @test force((a, eos)).stop_reason === :eos
            @test force((a, b); on_text=s -> s == "b" ? :stop : nothing).stop_reason === :callback
            stopped = force((a, b); stop_strings="b")
            @test stopped.stop_reason === :stop_string
            @test stopped.completion == "a"
            @test stopped.generated_ids == [a, b]
            @test force((a, b, c); on_text=s -> :stop).generated_ids == [a]
            @test force(path("你!"); decode_errors=:strict).completion == "你!"
            @test force((x,); max_new_tokens=0).stop_reason === :length
            @test_throws ArgumentError force((a, eos, c))
            @test_throws ArgumentError force((a, b); max_new_tokens=1)
            @test_throws ArgumentError force((a,); allowed_token_ids=[a])
            rng = Xoshiro(198)
            for bad in ([], (), [a, b], [[a], [a, b]], [[a, b], [a]], [Int[]],
                        [(true,)], [(1.0,)], [[0]], [[model.vocab_size + 1]], [(big(2)^88,)])
                @test_throws ArgumentError generate_hf_text(bundle, "hi"; rng,
                    max_new_tokens=0, allowed_token_sequences=bad, strategy=:sample)
            end
            @test rand(rng) == rand(Xoshiro(198))
        end

        ids = encode(tokenizer, "你!"; add_special_tokens=false)
        uniforms = (ids .- 0.5) ./ vocab_size(tokenizer)
        for mode in (:full, :dynamic, :static)
            seen = Int[]
            pieces = String[]
            stopped = generate_hf_text(bundle, "hi"; cache=mode, max_new_tokens=4,
                strategy=:sample, top_k=vocab_size(tokenizer), top_p=1f0,
                sample_uniforms=uniforms, on_token=id -> push!(seen, id),
                on_text=piece -> (push!(pieces, piece); :stop))
            @test stopped.generated_ids == seen == ids[1:3]
            @test only(pieces) == stopped.completion == "你"
            @test stopped.text == "hi你"
            @test stopped.stop_reason === :callback

            # Stop strings are also active without an on_text callback. The
            # prompt "hi" must not trigger the first delimiter.
            delimited = generate_hf_text(bundle, "hi"; cache=mode, max_new_tokens=4,
                strategy=:sample, top_k=vocab_size(tokenizer), top_p=1f0,
                sample_uniforms=uniforms, stop_strings=["hi", "你"])
            @test delimited.generated_ids == ids[1:3]
            @test delimited.trace == stopped.trace
            @test delimited.stop_reason === :stop_string
            @test delimited.text == "hi"
            @test isempty(delimited.completion)
        end

        # One BPE token contains both "A" and the start of the next character.
        # A text stop must still finish decoding the entire selected token.
        payloads = qwen3_tokenizer_fixture_payloads()
        bpe = payloads.tokenizer["model"]
        lead = string(hf_byte_unicode_alphabet().byte_to_char[0xe4])
        bpe["vocab"]["A" * lead] = pop!(bpe["vocab"], "hi!")
        bpe["merges"][2] = Any["A", lead]
        merged = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory; payloads))
        first_id = first(encode(merged, "A你"; add_special_tokens=false))
        @test decode_bytes(merged, [first_id]) == UInt8[0x41, 0xe4]
        fragments = String[]
        partial = generate_hf_text(merge(bundle, (; tokenizer=merged)), "hi";
            max_new_tokens=2, strategy=:sample, top_k=vocab_size(merged), top_p=1f0,
            sample_uniforms=[(first_id - 0.5) / vocab_size(merged), 0.5],
            on_text=s -> (push!(fragments, s); :stop))
        @test fragments == ["A", "�"]
        @test partial.completion == join(fragments)
        @test partial.generated_ids == [first_id]
        @test partial.stop_reason === :callback

        # Even strict mode may discard the unfinished character after a match.
        strict = generate_hf_text(merge(bundle, (; tokenizer=merged)), "hi";
            max_new_tokens=1, strategy=:sample, top_k=vocab_size(merged), top_p=1f0,
            sample_uniforms=[(first_id - 0.5) / vocab_size(merged)],
            stop_strings="A", decode_errors=:strict, on_text=s -> error("leaked delimiter"))
        @test strict.stop_reason === :stop_string
        @test strict.text == "hi" && isempty(strict.completion)

        # A text callback can stop with a possible prefix still buffered.
        merged_id = 258  # The fixture can generate this merge across a pre-token boundary.
        @test decode(tokenizer, [merged_id]) == "hi!"
        empty!(fragments)
        interrupted = generate_hf_text(bundle, "hi"; max_new_tokens=2, strategy=:sample,
            top_k=vocab_size(tokenizer), top_p=1f0,
            sample_uniforms=[(merged_id - 0.5) / vocab_size(tokenizer), 0.1],
            stop_strings="i!X", on_text=s -> (push!(fragments, s); :stop))
        @test interrupted.stop_reason === :callback
        @test fragments == ["h", "i!"]
        @test interrupted.completion == join(fragments) == "hi!"

        invalid_stops = (
            Bool[true],
            Float64[1.0],
            BigInt[big(typemax(Int)) + 1],
        )
        for mode in (:full, :dynamic, :static), stop_ids in invalid_stops
            failure = try
                generate_hf_text(
                    bundle,
                    "hi";
                    cache=mode,
                    max_new_tokens=0,
                    stop_token_ids=stop_ids,
                )
                nothing
            catch caught
                caught
            end
            @test failure isa ArgumentError
            @test occursin(
                "Qwen3 stop token id",
                sprint(showerror, failure),
            )
        end
    end
end

const _QWEN3_TOKENIZER_MODEL_DIR = get(ENV, "LIFEAI_QWEN3_MODEL_DIR", "")
const _QWEN3_TOKENIZER_REFERENCE_DIR = get(ENV, "LIFEAI_QWEN3_TEXT_REFERENCE_DIR", "")

if !isempty(_QWEN3_TOKENIZER_MODEL_DIR) && !isempty(_QWEN3_TOKENIZER_REFERENCE_DIR)
    @testset "Qwen3-0.6B tokenizer and text generation integration" begin
        metadata_path = joinpath(_QWEN3_TOKENIZER_REFERENCE_DIR, "reference.json")
        @test isfile(metadata_path)
        reference = JSON3.read(read(metadata_path, String))
        revision = String(reference["revision"])
        tokenizer = load_hf_qwen3_tokenizer(_QWEN3_TOKENIZER_MODEL_DIR; revision)
        @test tokenizer.tokenizer_sha256 == String(reference["tokenizer_sha256"])
        @test tokenizer.tokenizer_config_sha256 == String(reference["tokenizer_config_sha256"])
        @test tokenizer.generation_config_sha256 == String(reference["generation_config_sha256"])

        for case in reference["tokenizer_cases"]
            text = String(case["text"])
            expected = Int.(case["ids_0_based"])
            actual = encode(tokenizer, text) .- 1
            @test actual == expected
            @test decode(tokenizer, actual .+ 1; errors=:replace) == String(case["decoded"])
            pretokenized = hf_qwen3_pretokenize(tokenizer, text)
            @test pretokenized.normalized == String(case["normalized"])
            @test [piece.symbols for piece in pretokenized.pieces] ==
                  String.(getindex.(case["pretokenized"], "symbols"))
            @test [[piece.character_start, piece.character_stop] for piece in pretokenized.pieces] ==
                  [Int.(entry["character_offsets"]) for entry in case["pretokenized"]]
        end
        for case in reference["chat_cases"]
            messages = [
                (role=String(message["role"]), content=String(message["content"]))
                for message in case["messages"]
            ]
            prompt = apply_qwen3_chat_template(
                tokenizer,
                messages;
                add_generation_prompt=Bool(case["add_generation_prompt"]),
                enable_thinking=Bool(case["enable_thinking"]),
            )
            @test prompt == String(case["prompt"])
            @test encode(tokenizer, prompt) .- 1 == Int.(case["ids_0_based"])
        end

        bundle = load_hf_qwen3_bundle(
            _QWEN3_TOKENIZER_MODEL_DIR;
            max_seq_len=64,
            revision,
        )
        reference_logits = load_safetensors(joinpath(_QWEN3_TOKENIZER_REFERENCE_DIR, "reference.safetensors"))
        generation_cases = reference["generation_cases"]
        for case in generation_cases
            prompt = String(case["prompt"])
            expected_new = Int.(case["generated_ids_0_based"])
            dynamic = generate_hf_text(
                bundle,
                prompt;
                cache=:dynamic,
                max_new_tokens=length(expected_new),
                capture_logits=true,
            )
            @test dynamic.prompt_ids .- 1 == Int.(case["prompt_ids_0_based"])
            @test dynamic.generated_ids .- 1 == expected_new
            @test dynamic.completion == String(case["completion"])
            @test String(dynamic.stop_reason) == String(case["stop_reason"])
            for (actual_step, expected_step) in zip(dynamic.trace, case["steps"])
                expected_logits = reference_logits[String(expected_step["logits_key"])]
                @test actual_step.hf_token_id == Int(expected_step["token_id_0_based"])
                @test argmax(actual_step.logits) == argmax(expected_logits)
                @test isapprox(actual_step.logits, expected_logits; atol=5.0f-3, rtol=5.0f-4)
            end

            if String(case["name"]) == "chat_no_thinking"
                full = generate_hf_text(bundle, prompt; cache=:full, max_new_tokens=length(expected_new))
                static = generate_hf_text(bundle, prompt; cache=:static, max_new_tokens=length(expected_new))
                @test full.generated_ids == dynamic.generated_ids == static.generated_ids
                @test full.completion == dynamic.completion == static.completion
            end
        end
    end
else
    @info "Skipping Qwen3 tokenizer and text generation integration; set LIFEAI_QWEN3_MODEL_DIR and LIFEAI_QWEN3_TEXT_REFERENCE_DIR"
end
