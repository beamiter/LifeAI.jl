#!/usr/bin/env python3
"""Prepare fixed token IDs or benchmark the upstream Transformers eager implementation."""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def make_fixtures(model_dir, output, lengths, steps, repeats):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    paragraph = (
        "During a long walk beside the river, the engineer listed the parts of a sensor "
        "network and drew the data flow. Each sensor reports a timestamp and a reading. "
        "If two readings arrive out of order, the service stores them briefly and "
        "reconstructs their original sequence. The team tests each change with fixed "
        "inputs and records its latency, memory use, and expected output.\n"
    )
    ids = tokenizer.encode(paragraph * (max(lengths) + steps)).ids
    cases = [
        {"prompt": ids[:length], "continuation": ids[length : length + steps]}
        for length in lengths
    ]
    write_json(output, {"decode_steps": steps, "repeats": repeats, "cases": cases})


def process_vram_mib():
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    for row in subprocess.check_output(command, text=True).splitlines():
        pid, used = (field.strip() for field in row.split(","))
        if pid == str(os.getpid()) and used.isdecimal():
            return int(used)
    return None


def benchmark_transformers(model_dir, fixtures_path, output):
    import torch
    import transformers
    from transformers import AutoConfig, Inkling2LoopForConditionalGeneration

    fixtures = json.loads(fixtures_path.read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.init()
    steps = fixtures["decode_steps"]

    def measure(case, decode_steps):
        prompt, continuation = (
            torch.tensor([case[key]], dtype=torch.long, device="cuda")
            for key in ("prompt", "continuation")
        )
        continuation = continuation.split(1, dim=1)
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - started
        first_id = int(result.logits[0, -1].argmax())
        cache = result.cache
        started = time.perf_counter()
        for token in continuation[:decode_steps]:
            result = model(input_ids=token, cache=cache, use_cache=True, logits_to_keep=1)
            cache = result.cache
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - started
        last_id = int(result.logits[0, -1].argmax())
        return {"prefill_s": prefill_s, "decode_s": decode_s, "first_id": first_id, "last_id": last_id}

    config = AutoConfig.from_pretrained(model_dir)
    # The upstream weight converter expands the packed experts into BF16.
    # ModelOpt's generic quantizer cannot load the released mixed expert format.
    del config.quantization_config
    started = time.perf_counter()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    torch.cuda.empty_cache()
    loaded_vram_mib = process_vram_mib()
    text_config = model.config.get_text_config()
    experts_implementation = getattr(text_config, "_experts_implementation", None)
    print(f"Expert implementation: {experts_implementation}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    cases = []
    with torch.inference_mode():
        for case in fixtures["cases"]:
            size = len(case["prompt"])
            print(f"Transformers warmup: {size} prompt tokens", flush=True)
            measure(case, min(4, steps))
            full = []
            for i in range(fixtures["repeats"]):
                sample = measure(case, steps)
                full.append(sample)
                print(f"Transformers {size} run {i + 1}: {sample}", flush=True)
            prefill = statistics.median(row["prefill_s"] for row in full)
            decode = statistics.median(row["decode_s"] for row in full)
            cases.append({
                "prompt_tokens": size, "decode_steps": steps, "full": full,
                "median_prefill_s": prefill, "median_decode_s": decode,
                "prefill_tokens_s": size / prefill, "decode_tokens_s": steps / decode,
            })
    write_json(output, {
        "backend": "Transformers BF16 eager", "transformers": transformers.__version__,
        "torch": torch.__version__, "load_s": load_s, "loaded_vram_mib": loaded_vram_mib,
        "experts_implementation": experts_implementation,
        "attention_implementation": "eager",
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, "cases": cases,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("fixtures")
    prepare.add_argument("model_dir", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--lengths", nargs="+", type=int, default=(32, 128, 512))
    prepare.add_argument("--steps", type=int, default=32)
    prepare.add_argument("--repeats", type=int, default=3)
    benchmark = commands.add_parser("transformers")
    benchmark.add_argument("model_dir", type=Path)
    benchmark.add_argument("fixtures", type=Path)
    benchmark.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "fixtures":
        if min(*args.lengths, args.steps, args.repeats) < 1:
            parser.error("Lengths, steps and repeats must be positive")
        make_fixtures(args.model_dir, args.output, args.lengths, args.steps, args.repeats)
    else:
        benchmark_transformers(args.model_dir, args.fixtures, args.output)


if __name__ == "__main__":
    main()
