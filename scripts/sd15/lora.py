"""Train an SD 1.5 U-Net attention adapter on an already loaded local pipeline."""

from contextlib import contextmanager
from functools import lru_cache
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from diffusers import DDPMScheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict


_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


def _validate(pipe, images, captions, path, seed, steps, lr, rank, batch_size, checkpointing):
    if not isinstance(images, np.ndarray) or images.dtype != np.float32:
        raise ValueError("images must be a float32 NumPy array")
    if images.ndim != 4 or images.shape[-1] != 3 or min(images.shape) <= 0:
        raise ValueError("expected nonempty NHWC RGB images")
    if any(d % pipe.vae_scale_factor for d in images.shape[1:3]):
        raise ValueError("height and width must be divisible by the VAE scale factor")
    if not isinstance(captions, (list, tuple)) or len(captions) != len(images) or not all(
        isinstance(c, str) and c.strip() for c in captions
    ):
        raise ValueError("expected one nonempty caption per image")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    if any(type(x) is not int or x <= 0 for x in (steps, rank, batch_size)):
        raise ValueError("steps, rank and batch_size must be positive integers")
    fp32 = np.finfo(np.float32)
    if type(lr) not in (int, float) or not fp32.smallest_subnormal <= lr <= fp32.max:
        raise ValueError("learning_rate must be positive and finite in float32")
    if type(checkpointing) is not bool:
        raise ValueError("gradient_checkpointing must be a boolean")
    if path.suffix != ".safetensors":
        raise ValueError("output must end in .safetensors")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if any(getattr(m, "peft_config", None) for m in (pipe.unet, pipe.text_encoder)):
        raise ValueError("unload existing adapters before training")
    widths = [min(m.in_features, m.out_features) for name, m in pipe.unet.named_modules()
              if name.endswith(_TARGETS) and isinstance(m, torch.nn.Linear)]
    if not widths or rank > min(widths):
        raise ValueError("rank must fit every attention projection")


@contextmanager
def _adapter(pipe, rank, checkpointing, seed):
    """Isolate adapter initialization, training and cleanup from subsequent requests."""
    unet = pipe.unet
    models = (unet, pipe.vae, pipe.text_encoder)
    modes = [(m, m.training) for model in models for m in model.modules()]
    flags = [(p, p.requires_grad) for model in models for p in model.parameters()]
    previous = unet.is_gradient_checkpointing
    device = unet.device
    cuda = device.type == "cuda"
    config = LoraConfig(r=rank, lora_alpha=rank, target_modules=list(_TARGETS),
                        init_lora_weights="gaussian", bias="none")
    with torch.random.fork_rng(devices=[device] if cuda else []):
        torch.random.default_generator.manual_seed(seed)
        if cuda:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        try:
            for model in models:
                model.requires_grad_(False).eval()
            unet.add_adapter(config)
            unet.train()
            if checkpointing != previous:
                if checkpointing:
                    unet.enable_gradient_checkpointing()
                else:
                    unet.disable_gradient_checkpointing()
            trainable = []
            for name, p in unet.named_parameters():
                if p.requires_grad:
                    if ".lora_A." not in name and ".lora_B." not in name:
                        raise RuntimeError(f"unexpected trainable base parameter {name}")
                    p.data = p.data.float()
                    trainable.append(p)
            yield trainable
        finally:
            unet.unload_lora()
            if unet.is_gradient_checkpointing != previous:
                if previous:
                    unet.enable_gradient_checkpointing()
                else:
                    unet.disable_gradient_checkpointing()
            for p, flag in flags:
                p.requires_grad_(flag)
            for module, training in modes:
                module.training = training


def _publish(pipe, path):
    # Stage on the same filesystem, then publish without replacing any existing file.
    weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(pipe.unet))
    weights = {name: p.detach().cpu().contiguous() for name, p in weights.items()}
    if not all(torch.isfinite(p).all() for p in weights.values()):
        raise FloatingPointError("non-finite LoRA weights")
    with TemporaryDirectory(dir=path.parent) as tmp:
        pipe.save_lora_weights(tmp, unet_lora_layers=weights, weight_name=path.name,
                               safe_serialization=True)
        os.link(Path(tmp) / path.name, path)


def train_lora(pipe, images, captions, *, output, seed, steps, learning_rate,
               rank, batch_size, gradient_checkpointing=True):
    """Fit a fresh adapter and leave the base pipeline ready for inference.

    Images are float32 NHWC RGB in [0, 1], optionally a memory map. Each update
    samples a fresh VAE posterior, timestep and noise for each selected image.
    """
    path = Path(output)
    _validate(pipe, images, captions, path, seed, steps, learning_rate, rank,
              batch_size, gradient_checkpointing)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    prediction = scheduler.config.prediction_type
    if prediction not in ("epsilon", "v_prediction"):
        raise ValueError(f"unsupported training prediction_type {prediction}")
    path.parent.mkdir(parents=True, exist_ok=True)
    unet, vae = pipe.unet, pipe.vae
    device, dtype = unet.device, unet.dtype
    order_rng = random.Random(seed)
    generator = torch.Generator(device=device).manual_seed(seed)

    @lru_cache(maxsize=128)
    @torch.no_grad()
    def encode(i):
        # Bound host memory and do not move the complete training set to CUDA.
        rgb = images[i]
        if not (rgb.min() >= 0 and rgb.max() <= 1):
            raise ValueError(f"expected finite pixels in [0, 1] for image {i + 1}")
        limit = pipe.tokenizer.model_max_length
        tokens = pipe.tokenizer(captions[i], padding="max_length", max_length=limit,
                                truncation=False, return_tensors="pt")
        if tokens.input_ids.shape[1] > limit:
            raise ValueError(f"caption {i + 1} exceeds the CLIP token limit of {limit}")
        mask = None
        if getattr(pipe.text_encoder.config, "use_attention_mask", False):
            mask = tokens.attention_mask.to(device)
        context = pipe.text_encoder(tokens.input_ids.to(device), attention_mask=mask)[0]
        pixels = torch.tensor(rgb, device=device).permute(2, 0, 1).unsqueeze(0)
        posterior = vae.encode((2 * pixels - 1).to(vae.dtype)).latent_dist
        return posterior.mean.cpu(), posterior.std.cpu(), context.cpu()

    losses = []
    order = []
    with _adapter(pipe, rank, gradient_checkpointing, seed) as params:
        optimizer = torch.optim.AdamW(params, lr=learning_rate)
        scaler = torch.amp.GradScaler("cuda", init_scale=128.0,
                                      enabled=device.type == "cuda" and dtype == torch.float16)
        for _ in pipe.progress_bar(range(steps)):
            if not order:
                order = list(range(len(images)))
                order_rng.shuffle(order)
            ids = [order.pop() for _ in range(min(batch_size, len(order)))]
            features = [encode(i) for i in ids]
            mean, std, context = (torch.cat(items).to(device, dtype) for items in zip(*features))
            eps = torch.randn(mean.shape, device=device, dtype=dtype, generator=generator)
            clean = (mean + std * eps) * vae.config.scaling_factor
            noise = torch.randn(clean.shape, device=device, dtype=dtype, generator=generator)
            t = torch.randint(scheduler.config.num_train_timesteps, (len(ids),),
                              device=device, generator=generator)
            noisy = scheduler.add_noise(clean, noise, t)
            target = noise if prediction == "epsilon" else scheduler.get_velocity(clean, noise, t)

            optimizer.zero_grad(set_to_none=True)
            predicted = unet(noisy, t, encoder_hidden_states=context).sample
            loss = torch.nn.functional.mse_loss(predicted.float(), target.float())
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite LoRA loss at step {len(losses) + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            losses.append(value)

        _publish(pipe, path)
        return {"steps": steps, "losses": losses, "rank": rank, "alpha": rank,
                "trainable_parameters": sum(p.numel() for p in params),
                "prediction_type": prediction, "encoded_samples": encode.cache_info().misses}
