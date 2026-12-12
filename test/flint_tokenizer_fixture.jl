function _write_flint_test_tokenizer(directory)
    alphabet = hf_byte_unicode_alphabet().byte_to_char
    vocabulary = Dict(string(alphabet[UInt8(byte)]) => byte for byte in 0:255)
    added = [Dict("id" => 255+i, "content" => token, "single_word" => false,
        "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true)
        for (i,token) in enumerate(["<|begin_of_text|>", "<|end_of_text|>", "<|user|>", "<|assistant|>"])]
    tokenizer_json = Dict("normalizer" => nothing, "post_processor" => nothing,
        "model" => Dict("type" => "BPE", "vocab" => vocabulary, "merges" => []),
        "added_tokens" => added, "pre_tokenizer" => Dict("type" => "Sequence", "pretokenizers" => [
            Dict("type" => "Split", "pattern" => Dict("Regex" => "[一-龥]+"), "behavior" => "Isolated", "invert" => false),
            Dict("type" => "ByteLevel", "add_prefix_space" => false, "use_regex" => false)]),
        "decoder" => Dict("type" => "ByteLevel"))
    write(joinpath(directory, "tokenizer.json"), JSON3.write(tokenizer_json))
    write(joinpath(directory, "tokenizer_config.json"), JSON3.write(Dict("bos_token"=>"<|begin_of_text|>", "eos_token"=>"<|end_of_text|>")))
end
