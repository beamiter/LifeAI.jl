using JSON3
import LifeAI

function _gpt2_byte_fixture()
    alphabet = LifeAI.hf_byte_unicode_alphabet().byte_to_char
    vocab = Dict(string(symbol) => Int(byte) for (byte, symbol) in alphabet)
    vocab["hi"] = 256
    vocab["hi!"] = 257
    vocab["Ġhi"] = 258
    vocab["<|endoftext|>"] = 259
    byte_level(prefix, trim) = (
        type="ByteLevel", add_prefix_space=prefix, trim_offsets=trim,
    )
    tokenizer = (;
        version="1.0", truncation=nothing, padding=nothing, normalizer=nothing,
        added_tokens=[(id=259, special=true, content="<|endoftext|>",
                       single_word=false, lstrip=false, rstrip=false, normalized=true)],
        pre_tokenizer=byte_level(false, true),
        post_processor=byte_level(true, false),
        decoder=byte_level(true, true),
        model=(; dropout=nothing, unk_token=nothing, continuing_subword_prefix="",
               end_of_word_suffix="", fuse_unk=false, vocab, merges=["h i", "hi !", "Ġ hi"]),
    )
    generation = (bos_token_id=259, eos_token_id=259, transformers_version="4.51.0",
                  _from_model_config=true)
    return LifeAI._gpt2_tokenizer_from_json(
        JSON3.write(tokenizer), JSON3.write((model_max_length=1024,)), JSON3.write(generation),
    )
end
