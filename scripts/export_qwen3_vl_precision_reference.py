#!/usr/bin/env python3
"""Float32 control for the two-image BF16 split, on the same fixed prefix."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from export_qwen3_vl_batch_reference import moving_square
from export_qwen3_vl_bf16_long import file_sha256, ForceTokens
from PIL import Image
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("ch161_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    source = args.ch161_dir / "cuda/summary.json"
    teacher = json.loads(source.read_text())
    case = next(r for r in teacher["results"] if r["name"] == "two_images")
    weights = file_sha256(args.model_dir / "model.safetensors")
    if (teacher["model_sha256"] != weights or teacher["token_id_base"] != 0 or
            teacher["dtype"] != "bfloat16" or transformers.__version__ != "4.57.0"):
        raise ValueError("unexpected checkpoint, prefix or Transformers version")
    ids = case["generated_ids"]
    if len(ids) != 128 or any(type(t) is not int or not 0 <= t < 151936 for t in ids):
        raise ValueError("invalid conditioning sequence")
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "image"},
        {"type": "text", "text": "Compare the objects, their locations and the backgrounds in detail."}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[Image.fromarray(moving_square(t)) for t in (12, 76)],
                       return_tensors="pt")
    if inputs["input_ids"][0].tolist() != case["prompt_ids"]:
        raise ValueError("different processor input")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to("cpu").eval()
    n = len(case["prompt_ids"])
    with torch.inference_mode():
        generation = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True,
            eos_token_id=None, forced_eos_token_id=None, return_dict_in_generate=True, output_logits=True,
            logits_processor=[ForceTokens(n, ids)])
    if generation.sequences[0, n:].tolist() != ids or len(generation.logits) != len(ids):
        raise ValueError("incomplete forced prefix")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logits = args.output_dir / "float32.f32"
    with logits.open("wb") as f:
        for row in generation.logits:
            values = row.detach().cpu().numpy().astype("<f4", copy=False)
            if values.shape != (1, 151936) or not np.isfinite(values).all():
                raise ValueError("invalid scores")
            values.tofile(f)
    meta = dict(device="cpu", dtype="float32", torch=torch.__version__, transformers=transformers.__version__,
                teacher_summary_sha256=file_sha256(source), model_sha256=weights,
                logits_sha256=file_sha256(logits), script_sha256=file_sha256(Path(__file__)),
                conditioning_ids=ids, threads=args.threads)
    (args.output_dir / "float32.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta["logits_sha256"])


if __name__ == "__main__":
    main()
