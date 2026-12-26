"""Optional, fully offline SD 1.5 runtime tests with tiny real Diffusers modules."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from safetensors.torch import save_file
from transformers import (CLIPConfig, CLIPImageProcessor, CLIPTextConfig, CLIPTextModel,
                          CLIPTokenizer, CLIPVisionConfig)

if __package__:
    from .runtime import generate, load_pipeline, resolve_device
else:
    from runtime import generate, load_pipeline, resolve_device


def tiny_snapshot(root):
    """Construct the SD 1.5 subdirectory layout offline with random tiny weights."""
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "b</w>": 3}
    (root / "vocab.json").write_text(json.dumps(vocab))
    (root / "merges.txt").write_text("#version: 0.2\n")
    CLIPTokenizer(vocab_file=str(root / "vocab.json"), merges_file=str(root / "merges.txt"),
                  model_max_length=8).save_pretrained(root / "tokenizer")
    CLIPImageProcessor(size=16, crop_size=16).save_pretrained(root / "feature_extractor")
    DDIMScheduler(clip_sample=False, steps_offset=1).save_pretrained(root / "scheduler")
    text = CLIPTextConfig(vocab_size=4, hidden_size=8, intermediate_size=16,
                          num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8,
                          bos_token_id=0, eos_token_id=1, pad_token_id=1)
    vision = CLIPVisionConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                              num_attention_heads=2, image_size=16, patch_size=4)
    config = CLIPConfig(text_config=text.to_dict(), vision_config=vision.to_dict(), projection_dim=8)
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, block_out_channels=(8, 16),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        layers_per_block=1, norm_num_groups=4, cross_attention_dim=8, attention_head_dim=2,
    )
    vae = AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=4, sample_size=16,
        block_out_channels=(8, 16), norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
    )
    for name, model in (("unet", unet), ("vae", vae), ("text_encoder", CLIPTextModel(text)),
                        ("safety_checker", StableDiffusionSafetyChecker(config))):
        model.half().save_pretrained(root / name, safe_serialization=True, variant="fp16")


def tiny_adapter(unet):
    state = {}
    for name, layer in unet.named_modules():
        if name.endswith((".to_q", ".to_k", ".to_v", ".to_out.0")):
            prefix = f"unet.{name}.lora"
            state[f"{prefix}.down.weight"] = torch.randn(2, layer.in_features) * 0.1
            state[f"{prefix}.up.weight"] = torch.randn(layer.out_features, 2) * 0.1
    return state


OPTIONS = dict(negative_prompts="b", height=16, width=16, steps=3, seed=187, guidance_scale=3.0)


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(187)
        tiny_snapshot(cls.root)
        cls.pipe = load_pipeline(cls.root, *resolve_device("cpu", "auto"))

    def test_cpu_device(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(resolve_device("auto", "auto"), (torch.device("cpu"), torch.float32))
            with self.assertRaises(RuntimeError):
                resolve_device("cuda:0", "auto")
        for request in (("cuda:-1", "auto"), ("gpu", "auto"), ("cpu", "float16"),
                        ("cpu", "bfloat16"), ("cpu", "invalid")):
            with self.assertRaises(ValueError):
                resolve_device(*request)

    def test_cuda_device_selection(self):
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "device_count", return_value=2),
              patch.object(torch.cuda, "current_device", return_value=1)):
            self.assertEqual(resolve_device("auto", "auto"), (torch.device("cuda:1"), torch.float16))
            self.assertEqual(resolve_device("cuda:0", "float32"), (torch.device("cuda:0"), torch.float32))
            with self.assertRaises(ValueError):
                resolve_device("cuda:2", "auto")
            with (patch.object(torch.cuda, "device"),
                  patch.object(torch.cuda, "is_bf16_supported", return_value=False)):
                with self.assertRaises(RuntimeError):
                    resolve_device("cuda:0", "bfloat16")

    def test_offline_load_and_shared_noise(self):
        for module in (self.pipe.text_encoder, self.pipe.vae, self.pipe.unet, self.pipe.safety_checker):
            self.assertFalse(module.training)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))
            self.assertEqual(module.dtype, torch.float32)
        for module in (self.pipe.unet, self.pipe.vae):
            self.assertTrue(all(isinstance(a, AttnProcessor2_0) for a in module.attn_processors.values()))
        self.assertIsInstance(self.pipe.scheduler, DDIMScheduler)
        images, flags = generate(self.pipe, ["a", "a", "b"], **OPTIONS)
        self.assertEqual(flags, [False, False, False])
        self.assertEqual(images[0].size, (16, 16))
        self.assertEqual(images[0].tobytes(), images[1].tobytes())
        self.assertNotEqual(images[0].tobytes(), images[2].tobytes())
        self.assertEqual(self.pipe.scheduler.timesteps[0].item(), 999)
        with self.assertRaises(FileNotFoundError):
            load_pipeline(self.root / "missing", *resolve_device("cpu", "auto"))

    def test_adapter_is_scoped_to_one_call(self):
        path = self.root / "adapter.safetensors"
        save_file(tiny_adapter(self.pipe.unet), str(path))
        baseline = generate(self.pipe, "a", **OPTIONS)[0][0].tobytes()
        adapted = generate(self.pipe, "a", adapter=path, **OPTIONS)[0][0].tobytes()
        self.assertNotEqual(adapted, baseline)
        zero = generate(self.pipe, "a", adapter=path, adapter_scale=0, **OPTIONS)[0][0].tobytes()
        self.assertEqual(zero, baseline)
        with patch.object(self.pipe.unet, "forward", side_effect=RuntimeError("test")):
            with self.assertRaisesRegex(RuntimeError, "test"):
                generate(self.pipe, "a", adapter=path, **OPTIONS)
        self.assertFalse(getattr(self.pipe.unet, "peft_config", None))
        self.assertEqual(generate(self.pipe, "a", **OPTIONS)[0][0].tobytes(), baseline)

    def test_safety_checker_is_required(self):
        with patch.object(self.pipe, "run_safety_checker", side_effect=lambda images, *_: (images, None)):
            with self.assertRaisesRegex(RuntimeError, "safety checker"):
                generate(self.pipe, "a", **OPTIONS)

    def test_invalid_adapter_shapes_and_values(self):
        path = self.root / "corrupt.safetensors"
        state = tiny_adapter(self.pipe.unet)
        key = next(iter(state))
        for invalid in (torch.zeros(2, 3), torch.full_like(state[key], float("nan"))):
            save_file({**state, key: invalid}, str(path))
            with self.assertRaises(ValueError):
                generate(self.pipe, "a", adapter=path, **OPTIONS)
            self.assertFalse(getattr(self.pipe.unet, "peft_config", None))

    def test_invalid_inputs_and_unrelated_adapter(self):
        path = self.root / "invalid.safetensors"
        save_file({"unknown": torch.zeros(1)}, str(path))
        for change in (dict(seed=-1), dict(steps=0), dict(steps=1001), dict(height=15),
                       dict(guidance_scale=1), dict(negative_prompts=["a", "b"]), dict(adapter=path),
                       dict(adapter_scale=float("inf"))):
            with self.assertRaises(ValueError):
                generate(self.pipe, "a", **{**OPTIONS, **change})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_execution(self):
        pipe = load_pipeline(self.root, *resolve_device("cuda", "auto"))
        for module in (pipe.text_encoder, pipe.vae, pipe.unet, pipe.safety_checker):
            self.assertEqual(module.device.type, "cuda")
            self.assertEqual(module.dtype, torch.float16)
        path = self.root / "cuda.safetensors"
        save_file(tiny_adapter(pipe.unet), str(path))
        images, flags = generate(pipe, "a", adapter=path, **OPTIONS)
        self.assertEqual(images[0].size, (16, 16))
        self.assertEqual(flags, [False])


if __name__ == "__main__":
    unittest.main()
