#!/usr/bin/env python3
"""Export CPU BF16 independent and teacher-conditioned long Qwen3-VL traces."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from export_qwen3_vl_batch_reference import moving_square, torchvision
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ForceTokens(transformers.LogitsProcessor):
    def __init__(self, prompt_length, tokens):
        self.prompt_length, self.tokens = prompt_length, tokens

    def __call__(self, input_ids, scores):
        selected = torch.full_like(scores, -float("inf"))
        selected[:, self.tokens[input_ids.shape[1] - self.prompt_length]] = 0
        return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("julia_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if transformers.__version__ != "4.57.0":
        raise ValueError("Expected Transformers 4.57.0")
    source_path = args.julia_dir / "summary.json"
    teacher = json.loads(source_path.read_text())
    model_digest = file_sha256(args.model_dir / "model.safetensors")
    if (teacher["dtype"], teacher["token_id_base"], teacher["model_sha256"]) != (
            "bfloat16", 0, model_digest):
        raise ValueError("Teacher dtype, token base or checkpoint hash differs")
    if [row["name"] for row in teacher["results"]] != ["two_images", "video128"]:
        raise ValueError("Expected two_images then video128")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True,
    ).to("cpu").eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = dict(
        dtype="bfloat16", device="cpu", token_id_base=0,
        model_sha256=model_digest, teacher_summary_sha256=file_sha256(source_path),
        script_sha256=file_sha256(Path(__file__)),
        transformers_version=transformers.__version__, torch_version=torch.__version__,
        torchvision_version=torchvision.__version__, python_version=platform.python_version(),
        numpy_version=np.__version__, threads=args.threads, eos_disabled=True,
        logits_format="little-endian float32, step-major vocabulary-contiguous",
        results=[],
    )
    for row in teacher["results"]:
        name, forced_ids = row["name"], row["generated_ids"]
        if len(forced_ids) != 128 or any(type(t) is not int or not
                0 <= t < model.config.text_config.vocab_size for t in forced_ids):
            raise ValueError("Expected 128 valid teacher token IDs")
        if name == "two_images":
            content = [{"type": "image"}, {"type": "image"}, {"type": "text",
                "text": "Compare the objects, their locations and the backgrounds in detail."}]
            media = dict(images=[Image.fromarray(moving_square(t)) for t in (12, 76)])
        else:
            rgb_path = args.julia_dir / "video128.rgb"
            if file_sha256(rgb_path) != row["rgb_sha256"]:
                raise ValueError("Video RGB digest differs")
            rgb = np.fromfile(rgb_path, dtype=np.uint8).reshape(128, 96, 128, 3)
            if len(row["frame_indices"]) != 128:
                raise ValueError("Expected 128 source frame indices")
            content = [{"type": "video"}, {"type": "text",
                       "text": "Describe the motion of the square in detail."}]
            media = dict(videos=[rgb], do_sample_frames=False, video_metadata=[dict(
                fps=row["source_fps"], frames_indices=row["frame_indices"],
                total_num_frames=row["total_frames"],
            )])
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], return_tensors="pt", **media)
        prompt_ids = inputs["input_ids"][0].tolist()
        if prompt_ids != row["prompt_ids"]:
            raise ValueError(f"HF prompt IDs differ for {name}")
        options = dict(max_new_tokens=128, do_sample=False, use_cache=True,
                       eos_token_id=None, forced_eos_token_id=None,
                       return_dict_in_generate=True)
        with torch.inference_mode():
            independent = model.generate(**inputs, **options)
        free_ids = independent.sequences[0, len(prompt_ids):].tolist()
        del independent
        with torch.inference_mode():
            forced = model.generate(**inputs, **options, output_logits=True,
                                    logits_processor=[ForceTokens(len(prompt_ids), forced_ids)])
        conditioning = forced.sequences[0, len(prompt_ids):].tolist()
        if conditioning != forced_ids or len(forced.logits) != 128 or len(free_ids) != 128:
            raise ValueError("Incomplete generation or incorrect forced prefix")
        logits_path = args.output_dir / f"{name}.f32"
        argmax_ids = []
        with logits_path.open("wb") as output:
            for logits in forced.logits:
                values = logits[0].float().cpu().numpy().astype("<f4", copy=False)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite logits")
                argmax_ids.append(int(values.argmax()))
                values.tofile(output)
        result = dict(name=name, prompt_ids=prompt_ids, prompt_length=len(prompt_ids),
                      independent_greedy_ids=free_ids, conditioning_ids=conditioning,
                      model_argmax_ids=argmax_ids, teacher_forced=True,
                      logits_file=logits_path.name, logits_shape=[128, model.config.text_config.vocab_size],
                      logits_sha256=file_sha256(logits_path), logits_bytes=logits_path.stat().st_size)
        reference["results"].append(result)
        destination = args.output_dir / "reference.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(reference, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps(result), flush=True)
        del forced, inputs


if __name__ == "__main__":
    main()
