"""Local SD 1.5 Diffusers backend for LifeAI's resident inference worker."""

import math
import re
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from safetensors.torch import load_file
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer


def resolve_device(device, dtype):
    """Only auto may fall back to CPU. CUDA indices refer to visible devices."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        if dtype not in ("auto", "float32"):
            raise ValueError("SD 1.5 on CPU requires float32")
        return torch.device("cpu"), torch.float32
    if not isinstance(device, str) or not re.fullmatch(r"cuda(:[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch environment")
    index = torch.cuda.current_device() if device == "cuda" else int(device[5:])
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is not visible")
    gpu = torch.device("cuda", index)
    precision = {"auto": torch.float16, "float16": torch.float16,
                 "float32": torch.float32, "bfloat16": torch.bfloat16}
    if dtype not in precision:
        raise ValueError("dtype must be auto, float32, float16 or bfloat16")
    if dtype == "bfloat16":
        with torch.cuda.device(gpu):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"{gpu} lacks native bfloat16 support")
    return gpu, precision[dtype]


def load_pipeline(model_dir, device, dtype):
    """Load a verified FP16 snapshot with fixed classes, offline and without pickle."""
    root = Path(model_dir).resolve(strict=True)
    for component, basename in (("text_encoder", "model"), ("safety_checker", "model"),
                                ("unet", "diffusion_pytorch_model"), ("vae", "diffusion_pytorch_model")):
        weights = root / component / f"{basename}.fp16.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(weights)

    options = dict(local_files_only=True, variant="fp16", use_safetensors=True)
    pipe = StableDiffusionPipeline(
        tokenizer=CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True),
        text_encoder=CLIPTextModel.from_pretrained(root / "text_encoder", dtype=dtype, **options),
        unet=UNet2DConditionModel.from_pretrained(root / "unet", torch_dtype=dtype, **options),
        vae=AutoencoderKL.from_pretrained(root / "vae", torch_dtype=dtype, **options),
        # Start at the highest noise level even for short CPU smoke runs.
        scheduler=DDIMScheduler.from_pretrained(root / "scheduler", local_files_only=True,
                                                timestep_spacing="trailing"),
        feature_extractor=CLIPImageProcessor.from_pretrained(root / "feature_extractor", local_files_only=True),
        safety_checker=StableDiffusionSafetyChecker.from_pretrained(root / "safety_checker", dtype=dtype, **options),
    )
    for module in (pipe.unet, pipe.vae, pipe.text_encoder, pipe.safety_checker):
        module.eval().requires_grad_(False)
    for module in (pipe.unet, pipe.vae):
        module.set_attn_processor(AttnProcessor2_0())
        if device.type == "cuda":
            module.to(memory_format=torch.channels_last)
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _read_adapter(unet, adapter):
    """Accept the complete, uniform-rank U-Net attention adapter produced by LifeAI."""
    path = Path(adapter)
    if path.suffix != ".safetensors" or not path.is_file():
        raise ValueError("expected a local .safetensors LoRA file")
    state = load_file(str(path), device="cpu")
    expected = set()
    rank = None
    for name, layer in unet.named_modules():
        if not name.endswith((".to_q", ".to_k", ".to_v", ".to_out.0")):
            continue
        prefix = f"unet.{name}.lora"
        down, up = f"{prefix}.down.weight", f"{prefix}.up.weight"
        expected.update((down, up))
        if down not in state or up not in state or state[down].ndim != 2:
            raise ValueError(f"missing or malformed attention adapter for {name}")
        if rank is None:
            rank = state[down].shape[0]
        if (not 1 <= rank <= min(layer.in_features, layer.out_features)
                or state[down].shape != (rank, layer.in_features)
                or state[up].shape != (layer.out_features, rank)):
            raise ValueError(f"incompatible LoRA shape for {name}")
    if not expected or expected != set(state):
        raise ValueError("expected only U-Net attention LoRA tensors")
    for key, value in state.items():
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"expected finite floating point data in {key}")
    return state


def _prompts(value):
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(s, str) for s in value):
        raise ValueError("expected one or more prompt strings")
    return list(value)


def generate(pipe, prompts, *, negative_prompts, seed, steps, guidance_scale, height, width,
             adapter=None, adapter_scale=1.0):
    """Run deterministic DDIM with the same initial noise for each prompt."""
    if getattr(pipe.unet, "peft_config", None):
        raise ValueError("remove pre-existing U-Net adapters before generation")
    prompts = _prompts(prompts)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(steps) is not int or not 1 <= steps <= pipe.scheduler.config.num_train_timesteps:
        raise ValueError("steps outside the training schedule")
    if any(type(x) is not int or x <= 0 or x % 8 for x in (height, width)):
        raise ValueError("height and width must be positive multiples of eight")
    if not math.isfinite(guidance_scale) or guidance_scale < 0 or not math.isfinite(adapter_scale):
        raise ValueError("invalid guidance_scale or adapter_scale")
    if negative_prompts is not None:
        if guidance_scale <= 1:
            raise ValueError("negative prompts require guidance_scale > 1")
        if isinstance(negative_prompts, str):
            negative_prompts = [negative_prompts] * len(prompts)
        negative_prompts = _prompts(negative_prompts)
        if len(negative_prompts) != len(prompts):
            raise ValueError("negative prompt batch size must match prompt batch size")

    # Diffusers draws CPU noise before transferring it to the execution device.
    generators = [torch.Generator(device="cpu").manual_seed(seed) for _ in prompts]
    state = _read_adapter(pipe.unet, adapter) if adapter is not None else None
    try:
        if state is not None:
            pipe.unet.load_lora_adapter(state, prefix="unet", adapter_name="lifeai",
                                        low_cpu_mem_usage=True)
            pipe.unet.set_adapters("lifeai", weights=float(adapter_scale))
        with torch.inference_mode():
            result = pipe(prompt=prompts, negative_prompt=negative_prompts, generator=generators,
                          height=height, width=width, num_inference_steps=steps, eta=0.0,
                          guidance_scale=float(guidance_scale), output_type="pil")
        flags = result.nsfw_content_detected
        if flags is None or len(flags) != len(prompts):
            raise RuntimeError("the SD 1.5 safety checker did not return one flag per image")
        return result.images, [bool(flag) for flag in flags]
    finally:
        if state is not None:
            pipe.unet.unload_lora()
