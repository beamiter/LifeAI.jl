if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

# Make all four MMLU completions single ordinary tokens. The unmodified byte
# tokenizer splits each completion into a space and a letter.
function mmlu_tokenizer_fixture(directory)
    payloads = qwen3_tokenizer_fixture_payloads()
    tokens = payloads.tokenizer["added_tokens"]
    decoder = payloads.tokenizer_config["added_tokens_decoder"]
    for content in (" A", " B", " C", " D")
        id = length(payloads.tokenizer["model"]["vocab"]) + length(tokens)
        entry = Dict("content" => content, "single_word" => false, "lstrip" => false,
                     "rstrip" => false, "normalized" => false, "special" => false)
        push!(tokens, merge(entry, Dict("id" => id)))
        decoder[string(id)] = entry
    end
    return LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory; payloads))
end
