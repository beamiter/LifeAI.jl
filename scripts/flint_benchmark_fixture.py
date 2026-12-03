#!/usr/bin/env python3
"""Build deterministic Flint inputs from the publisher's tokenizer.json."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer


QUALITY_PROMPTS = {
    "raw_english": "The capital of France is",
    "raw_chinese": "中国的首都是",
    "raw_math": "The sum of 17 and 25 is",
    "raw_code": "def square(x: int) -> int:\n    return",
    "chat_english": "<|user|>Name the largest planet in the solar system in one word.<|assistant|>",
    "chat_chinese": "<|user|>翻译为英文，只输出译文。\n星星在夜空中闪烁。<|assistant|>",
    "chat_code": "<|user|>Write a Python function returning the sum of a list of integers. Just give the code.<|assistant|>",
}


def code_corpus(rows: int) -> str:
    blocks = [
        "A developer is reviewing a small Python package for indexing public library records.\n",
        "The notes below describe synthetic test cases and their expected behavior.\n\n",
    ]
    for case in range(rows):
        a, b, c = case * 11 + 2, case * 31 + 17, case * 71 + 104
        if case % 3 == 0:
            blocks.append(
                f"Case {case:04d}: merge the intervals [{a}, {b}] and [{b}, {c}]. "
                f"Adjacent ranges are merged, so the result is the interval [{a}, {c}].\n"
            )
        elif case % 3 == 1:
            blocks.append(
                f"Case {case:04d}: the library record with ID {a} was renamed. "
                f"The migration preserves its date field {b} and the set of references [{a}, {c}].\n"
            )
        else:
            blocks.append(
                f"Case {case:04d}: validate that total([ {a}, {b}, {c} ]) == {a + b + c}. "
                "Keep a separate report of any missing entries.\n"
            )
    return "".join(blocks)


def positive_int(arg: str) -> int:
    result = int(arg)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def build(tokenizer_path: Path, lengths: list[int], repeats: int, chunk_size: int,
          decode_steps: int, quality_tokens: int) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    target = max(lengths) + decode_steps
    rows = target // 32 + 1
    while True:
        corpus = tokenizer.encode(code_corpus(rows), add_special_tokens=False).ids
        if len(corpus) >= target:
            break
        rows *= 2
    return {
        "schema_version": 1,
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "repeats": repeats,
        "chunk_size": chunk_size,
        "decode_steps": decode_steps,
        "quality_tokens": quality_tokens,
        "cases": [
            {
                "name": f"p{length}",
                "prompt_ids": corpus[:length],
                "continuation_ids": corpus[length:length + decode_steps],
            }
            for length in lengths
        ],
        "quality_cases": [
            {
                "name": name,
                "prompt_ids": tokenizer.encode(prompt, add_special_tokens=False).ids,
                "prompt": prompt,
            }
            for name, prompt in QUALITY_PROMPTS.items()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lengths", type=positive_int, nargs="+", default=[128, 1024, 4096, 8192])
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--chunk-size", type=positive_int, default=4096)
    parser.add_argument("--decode-steps", type=positive_int, default=32)
    parser.add_argument("--quality-tokens", type=positive_int, default=32)
    args = parser.parse_args()
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("prompt lengths must be unique")
    data = build(args.tokenizer, sorted(args.lengths), args.repeats, args.chunk_size,
                 args.decode_steps, args.quality_tokens)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
