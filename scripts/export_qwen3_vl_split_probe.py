#!/usr/bin/env python3
"""Capture BF16 Qwen3-VL intermediate nodes along the Chapter 161 prefix."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from export_qwen3_vl_bf16_long import file_sha256, ForceTokens
from export_qwen3_vl_batch_reference import moving_square, torchvision
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("ch161_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1 or transformers.__version__ != "4.57.0":
        raise ValueError("Requires positive threads and Transformers 4.57.0")
    cuda_path = args.ch161_dir / "cuda/summary.json"
    ref_path = args.ch161_dir / "reference/reference.json"
    logits_path = args.ch161_dir / "reference/two_images.f32"
    cuda, reference = [json.loads(p.read_text()) for p in (cuda_path, ref_path)]
    teacher = next(r for r in cuda["results"] if r["name"] == "two_images")
    old = next(r for r in reference["results"] if r["name"] == "two_images")
    digest = file_sha256(args.model_dir / "model.safetensors")
    if (cuda["dtype"], cuda["token_id_base"], cuda["model_sha256"]) != ("bfloat16", 0, digest):
        raise ValueError("CUDA checkpoint contract differs")
    if (reference["dtype"] != "bfloat16" or reference["model_sha256"] != digest or
            reference["teacher_summary_sha256"] != file_sha256(cuda_path) or
            old["logits_sha256"] != file_sha256(logits_path) or
            old["conditioning_ids"] != teacher["generated_ids"] or
            old["prompt_ids"] != teacher["prompt_ids"]):
        raise ValueError("Chapter 161 provenance differs")
    if len(teacher["generated_ids"]) != 128:
        raise ValueError("Expected 128 forced decisions")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True).to("cpu").eval()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "image"},
        {"type": "text", "text": "Compare the objects, their locations and the backgrounds in detail."}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[Image.fromarray(moving_square(t)) for t in (12,76)],
                       return_tensors="pt")
    if inputs["input_ids"][0].tolist() != teacher["prompt_ids"]:
        raise ValueError("HF prompt differs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files, finals, hooks = {}, [], []
    state = {"step": 0}

    def save(name, tensor):
        if isinstance(tensor, (tuple, list)):
            tensor = tensor[0]
        # Clone before subsequent DeepStack in-place writes can change storage.
        values = tensor.detach().clone().float().cpu().numpy().astype("<f4", copy=False)
        path = args.output_dir / f"{name}.f32"
        values.tofile(path)
        files[name] = dict(file=path.name, shape=list(values.shape), sha256=file_sha256(path),
                           bytes=path.stat().st_size, source_dtype=str(tensor.dtype))

    def capture(name):
        def hook(module, args, output):
            save(name, output)
        return hook

    visual = model.model.visual
    hooks.append(visual.patch_embed.register_forward_hook(capture("patch")))
    def first_block(module, args, kwargs):
        save("vision_input", args[0])
        c, s = kwargs["position_embeddings"]
        save("vision_cos", c)
        save("vision_sin", s)

    hooks.append(visual.patch_embed.register_forward_pre_hook(lambda m, a: save("pixels", a[0])))
    hooks.append(visual.blocks[0].register_forward_pre_hook(first_block, with_kwargs=True))
    hooks.append(visual.blocks[0].norm1.register_forward_hook(capture("norm1")))
    hooks.append(visual.blocks[0].attn.qkv.register_forward_hook(capture("qkv")))
    hooks.append(visual.blocks[0].attn.register_forward_hook(capture("attention")))
    for layer in (0,23):
        hooks.append(visual.blocks[layer].register_forward_hook(capture(f"vision_{layer}")))
    hooks.append(visual.merger.register_forward_hook(capture("visual")))
    for index, merger in enumerate(visual.deepstack_merger_list):
        hooks.append(merger.register_forward_hook(capture(f"deep_{index}")))

    def head_input(module, args):
        finals.append(args[0][:, -1, :].detach().clone())
        state["step"] += 1
    hooks.append(model.lm_head.register_forward_pre_hook(head_input))
    for index, layer in enumerate(model.model.language_model.layers):
        def entry(module, args, kwargs, index=index):
            # Before LM-head step 38, the counter contains 37 completed decisions.
            if state["step"] == 37:
                hidden = args[0] if args else kwargs["hidden_states"]
                save(f"text_{index}", hidden[0, -1, :])
        hooks.append(layer.register_forward_pre_hook(entry, with_kwargs=True))
    try:
        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                use_cache=True, eos_token_id=None, forced_eos_token_id=None,
                return_dict_in_generate=True, output_logits=True,
                logits_processor=[ForceTokens(len(teacher["prompt_ids"]), teacher["generated_ids"])])
    finally:
        for hook in hooks:
            hook.remove()
    expected = np.fromfile(logits_path, dtype="<f4").reshape(128,-1)
    if len(generation.logits) != 128 or len(finals) != 128:
        raise ValueError("Expected 128 captured decisions")
    for step, logits in enumerate(generation.logits):
        actual = logits[0].float().cpu().numpy()
        if not np.array_equal(actual.view(np.uint32), expected[step].view(np.uint32)):
            raise ValueError(f"Chapter 161 logits differ at step {step+1}")
    if generation.sequences[0, len(teacher["prompt_ids"]):].tolist() != teacher["generated_ids"]:
        raise ValueError("Forced token sequence differs")
    save("final", torch.cat(finals, dim=0))
    required = {"pixels", "patch", "vision_input", "vision_cos", "vision_sin",
                "norm1", "qkv", "attention", "vision_0", "vision_23", "visual", "final"}
    required.update(f"deep_{i}" for i in range(3))
    required.update(f"text_{i}" for i in range(28))
    if set(files) != required:
        raise ValueError("Intermediate node captures are incomplete")
    metadata = dict(files=files, model_sha256=digest, teacher_summary_sha256=file_sha256(cuda_path),
        reference_sha256=file_sha256(ref_path), reference_logits_sha256=file_sha256(logits_path),
        script_sha256=file_sha256(Path(__file__)), transformers_version=transformers.__version__,
        torch_version=torch.__version__, threads=args.threads, dtype="bfloat16", device="cpu",
        decisions=128, decoder_input_decision=38, source_logits_bitwise_exact=True,
        file_layout="little-endian float32 C order, original PyTorch tensor dimensions",
        prompt_ids=teacher["prompt_ids"], conditioning_ids=teacher["generated_ids"])
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
