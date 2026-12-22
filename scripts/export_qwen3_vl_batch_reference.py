#!/usr/bin/env python3
"""Export CPU Float32 greedy or paired free and teacher-forced BF16 references."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

# Chapter 44 handles the optional torchvision NMS extension on CPU.
from export_qwen3_vl_prefill_reference import torchvision

import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def moving_square(t):
    rgb = np.empty((96, 128, 3), dtype=np.uint8)
    rgb[:] = [32, 48, 96]
    # Julia ranges start at one and include both endpoints.
    x, y = 4 + abs(t % 200 - 100), 4 + abs((2 * t) % 136 - 68)
    rgb[y - 1:y + 19, x - 1:x + 19] = [255, 210, 40]
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--teacher-forced-summary", type=Path)
    args = parser.parse_args()
    if (args.dtype == "bfloat16") != (args.teacher_forced_summary is not None):
        parser.error("supply --teacher-forced-summary only and always with --dtype bfloat16")
    teacher = None
    if args.teacher_forced_summary:
        teacher = json.loads(args.teacher_forced_summary.read_text())
        if teacher.get("token_id_base") != 0 or teacher.get("dtype") != args.dtype:
            raise ValueError("teacher dtype or token base differs")
        if len(teacher["results"]) != 3:
            raise ValueError("expected three teacher requests")

    def file_sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    weights = {p.name: file_sha256(p)
               for p in sorted(Path(args.model_dir).glob("*.safetensors"))}
    if not weights:
        raise ValueError("missing checkpoint weights")
    if teacher is not None:
        recorded = teacher.get("model_sha256")
        if recorded is None or recorded != weights.get("model.safetensors"):
            raise ValueError("teacher checkpoint weight hashes missing or different")
    if args.threads < 1:
        parser.error("threads must be positive")
    if transformers.__version__ != "4.57.0":
        raise RuntimeError(f"Expected Transformers 4.57.0, got {transformers.__version__}")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=getattr(torch, args.dtype), attn_implementation="eager",
        local_files_only=True,
    ).to("cpu").eval()
    frames = np.stack([moving_square(t) for t in (0, 24, 48, 72)])
    cases = [
        ([{"type": "image"}, {"type": "text", "text": "What color is the square?"}],
         [Image.fromarray(moving_square(12))], None),
        ([{"type": "video"}, {"type": "text", "text": "Describe this video."}], None, [frames]),
        ([{"type": "image"}, {"type": "video"},
          {"type": "text", "text": "What shape appears in both?"}],
         [Image.fromarray(moving_square(76))], [frames]),
    ]
    results = []
    for index, (content, images, videos) in enumerate(cases, 1):
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
        )
        media = {}
        if images is not None:
            media["images"] = images
        if videos is not None:
            media["videos"] = videos
            media["video_metadata"] = [{"fps": 2.0, "frames_indices": [0, 1, 2, 3],
                                         "total_num_frames": 4}]
        inputs = processor(text=[prompt], return_tensors="pt", **media)
        with torch.inference_mode():
            generation = model.generate(
                **inputs, max_new_tokens=8, do_sample=False, use_cache=True,
                eos_token_id=None, forced_eos_token_id=None,
                return_dict_in_generate=True, output_logits=True,
            )
        n = inputs["input_ids"].shape[1]
        free_ids = generation.sequences[0, n:].tolist()
        if len(free_ids) != 8 or free_ids != [int(t[0].argmax()) for t in generation.logits]:
            raise ValueError("expected eight independent greedy decisions")
        if teacher is not None:
            row = teacher["results"][index - 1]
            if row["prompt_ids"] != inputs["input_ids"][0].tolist():
                raise ValueError(f"teacher prompt differs in row {index}")
            forced_ids = row["generated_ids"]
            if len(forced_ids) != 8 or any(not isinstance(t, int) or t < 0 or
                    t >= model.config.text_config.vocab_size for t in forced_ids):
                raise ValueError("invalid teacher IDs")

            class ForceTokens(transformers.LogitsProcessor):
                def __call__(self, input_ids, scores):
                    step = input_ids.shape[1] - n
                    selected = torch.full_like(scores, -float("inf"))
                    selected[:, forced_ids[step]] = 0
                    return selected

            with torch.inference_mode():
                generation = model.generate(
                    **inputs, max_new_tokens=8, do_sample=False, use_cache=True,
                    eos_token_id=None, forced_eos_token_id=None,
                    return_dict_in_generate=True, output_logits=True,
                    logits_processor=[ForceTokens()],
                )
            if generation.sequences[0, n:].tolist() != forced_ids:
                raise ValueError("forced generation did not follow teacher")
        logits = np.stack([value[0].float().cpu().numpy() for value in generation.logits])
        if logits.shape[0] != 8:
            raise RuntimeError("Expected eight steps with EOS disabled")
        path = out / f"{index}.f32"
        logits.astype("<f4").tofile(path)
        result = dict(
            index=index, prompt=prompt, prompt_ids=inputs["input_ids"][0].tolist(),
            prompt_length=n, generated_ids=generation.sequences[0, n:].tolist(),
            logits_file=path.name, logits_shape=list(logits.shape),
            logits_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            logits_bytes=path.stat().st_size,
            independent_greedy_ids=free_ids,
            teacher_forced=teacher is not None,
            conditioning_ids=generation.sequences[0, n:].tolist(),
            model_argmax_ids=logits.argmax(axis=1).tolist(),
        )
        for key in ("image_grid_thw", "video_grid_thw"):
            result[key] = inputs[key].tolist() if key in inputs else None
        results.append(result)
        print(json.dumps(result), flush=True)
    reference = dict(
        model_dir=str(Path(args.model_dir).resolve()), dtype=args.dtype, device="cpu",
        transformers_version=transformers.__version__, torch_version=torch.__version__,
        torchvision_version=torchvision.__version__, python_version=platform.python_version(),
        model_sha256=weights.get("model.safetensors"),
        teacher_summary_sha256=(hashlib.sha256(args.teacher_forced_summary.read_bytes()).hexdigest()
                               if teacher is not None else None),
        numpy_version=np.__version__, threads=args.threads, eos_disabled=True,
        logits_format="little-endian float32, step-major vocabulary-contiguous",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), results=results,
    )
    (out / "reference.json").write_text(json.dumps(reference, indent=2) + "\n")


if __name__ == "__main__":
    main()
