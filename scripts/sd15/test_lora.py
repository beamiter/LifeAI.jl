"""Offline optional LoRA tests on a tiny local StableDiffusionPipeline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

if __package__:
    from .lora import train_lora
    from .runtime import generate, load_pipeline, resolve_device
    from .test_runtime import tiny_snapshot
else:
    from lora import train_lora
    from runtime import generate, load_pipeline, resolve_device
    from test_runtime import tiny_snapshot


OPTIONS = dict(steps=3, seed=188, rank=2, learning_rate=1e-2, batch_size=1)
SAMPLE = dict(negative_prompts="b", height=16, width=16, steps=3,
              seed=188, guidance_scale=3.0)


class LoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        torch.manual_seed(188)
        tiny_snapshot(cls.root)
        pixels = np.random.default_rng(188).random((2, 16, 16, 3), dtype=np.float32)
        pixels.tofile(cls.root / "rgb")
        cls.images = np.memmap(cls.root / "rgb", mode="c", dtype="<f4", shape=pixels.shape)

    def setUp(self):
        self.pipe = load_pipeline(self.root, *resolve_device("cpu", "auto"))
        self.opts = dict(pipe=self.pipe, images=self.images, captions=["a", "b"],
                         output=self.root / f"{self._testMethodName}.safetensors", **OPTIONS)

    def assert_frozen(self):
        self.assertFalse(self.pipe.unet.is_gradient_checkpointing)
        self.assertFalse(getattr(self.pipe.unet, "peft_config", None))
        for model in (self.pipe.unet, self.pipe.vae, self.pipe.text_encoder):
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad or p.grad is not None for p in model.parameters()))

    def test_adapter_updates_and_reloads(self):
        modules = (self.pipe.vae, self.pipe.text_encoder, self.pipe.unet)
        original = [{k: t.clone() for k, t in m.state_dict().items()} for m in modules]
        before = torch.random.get_rng_state()
        with patch.object(self.pipe.vae, "encode", wraps=self.pipe.vae.encode) as encode:
            result = train_lora(**self.opts)
        self.assertEqual(encode.call_count, 2)
        self.assertEqual(result["steps"], 3)
        self.assertEqual(len(result["losses"]), 3)
        self.assertTrue(all(loss > 0 for loss in result["losses"]))
        json.dumps(result, allow_nan=False)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assert_frozen()
        for snapshot, model in zip(original, modules):
            self.assertEqual(snapshot.keys(), model.state_dict().keys())
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(snapshot[key], value), key)

        path = self.opts["output"]
        state = load_file(path)
        self.assertEqual(result["trainable_parameters"], sum(t.numel() for t in state.values()))
        self.assertTrue(all(t.dtype == torch.float32 for t in state.values()))
        ups = [t for k, t in state.items() if k.endswith(".lora.up.weight")]
        self.assertTrue(ups and any(t.count_nonzero() for t in ups))
        # Load on a fresh pipeline with the same base weights, then remove it.
        pipe = load_pipeline(self.root, *resolve_device("cpu", "auto"))

        def sample(**kwargs):
            return generate(pipe, "a", **SAMPLE, **kwargs)[0][0].tobytes()

        original = sample()
        self.assertNotEqual(sample(adapter=path), original)
        self.assertEqual(sample(), original)

        second = self.root / "replay.safetensors"
        self.assertEqual(train_lora(**{**self.opts, "pipe": pipe, "output": second}), result)
        self.assertEqual(sample(), original)
        replay = load_file(second)
        self.assertEqual(state.keys(), replay.keys())
        self.assertTrue(all(torch.equal(t, replay[k]) for k, t in state.items()))

    def test_tail_batch_and_velocity(self):
        self.pipe.scheduler.register_to_config(prediction_type="v_prediction")
        images = np.concatenate((self.images, self.images[:1]))
        with patch.object(self.pipe.unet, "forward", wraps=self.pipe.unet.forward) as forward:
            result = train_lora(**{**self.opts, "images": images, "captions": ["a", "b", "a"],
                                   "batch_size": 2, "gradient_checkpointing": False})
        self.assertEqual(result["prediction_type"], "v_prediction")
        self.assertEqual([c.args[0].shape[0] for c in forward.call_args_list], [2, 1, 2])
        self.assertEqual(result["encoded_samples"], 3)
        self.assert_frozen()

    def test_validation_and_cleanup(self):
        for changes in (dict(rank=9), dict(seed=-1), dict(steps=True), dict(rank=0),
                        dict(batch_size=0), dict(learning_rate=0), dict(learning_rate=float("nan")),
                        dict(learning_rate=float("inf")), dict(gradient_checkpointing=1),
                        dict(images=self.images.astype(np.float64)), dict(images=self.images[..., 1:]),
                        dict(images=self.images[:, :-1]), dict(captions=["a"]), dict(captions=["a", " "]),
                        dict(output=self.root / "unsafe.bin"), dict(captions=["a " * 12] * 2),
                        dict(images=np.full_like(self.images, np.nan)), dict(images=self.images + 2)):
            with self.assertRaises(ValueError):
                train_lora(**{**self.opts, **changes})
            self.assertFalse(self.opts["output"].exists())
            self.assert_frozen()
        with patch.object(self.pipe, "save_lora_weights", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                train_lora(**self.opts)
        self.assertFalse(self.opts["output"].exists())
        self.assert_frozen()
        self.opts["output"].write_bytes(b"previous adapter")
        with self.assertRaises(FileExistsError):
            train_lora(**self.opts)
        self.assertEqual(self.opts["output"].read_bytes(), b"previous adapter")

    def test_nonfinite_loss_rolls_back(self):
        def poison(module, inputs, result):
            result.sample.fill_(float("nan"))

        with self.pipe.unet.register_forward_hook(poison):
            with self.assertRaisesRegex(FloatingPointError, "non-finite LoRA loss"):
                train_lora(**self.opts)
        self.assertFalse(self.opts["output"].exists())
        self.assert_frozen()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_mixed_precision(self):
        self.pipe = load_pipeline(self.root, *resolve_device("cuda", "float16"))
        result = train_lora(**{**self.opts, "pipe": self.pipe})
        self.assertTrue(np.isfinite(result["losses"]).all())
        self.assertEqual(self.pipe.unet.dtype, torch.float16)
        self.assert_frozen()
        self.assertTrue(all(t.dtype == torch.float32 for t in load_file(self.opts["output"]).values()))
        generate(self.pipe, "a", adapter=self.opts["output"], **SAMPLE)


if __name__ == "__main__":
    unittest.main()
