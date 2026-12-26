"""Exercise the same isolated process and pixel transport used by Julia."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

if __package__:
    from .test_runtime import tiny_snapshot
else:
    from test_runtime import tiny_snapshot


class SessionTest(unittest.TestCase):
    def test_train_and_generate_over_stdio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(189)
                tiny_snapshot(root)
            source = root / "images.f32"
            pixels = np.random.default_rng(189).random((2, 16, 16, 3), dtype=np.float32)
            pixels.astype("<f4").tofile(source)
            adapter = str(root / "adapter.safetensors")
            requests = [
                dict(dir=tmp, device="cpu", dtype="auto", threads=1),
                dict(action="train", pixels=str(source), width=16, height=16, captions=["a", "b"],
                     options=dict(output=adapter, seed=189, steps=2, learning_rate=1e-3,
                                  rank=2, batch_size=1, gradient_checkpointing=True)),
                dict(action="generate", pixels=str(root / "result.u8"),
                     options=dict(prompts=["a", "b"], seed=189, width=16, height=16, steps=2,
                                  guidance_scale=3.0, negative_prompts=None, adapter=adapter)),
                dict(action="unknown", options={}),
            ]
            worker = Path(__file__).resolve().with_name("worker.py")
            result = subprocess.run(
                [sys.executable, "-I", "-u", str(worker)], text=True, capture_output=True,
                input="".join(json.dumps(item) + "\n" for item in requests), timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            replies = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(replies), 4, replies)
            ready, fit, sample, error = replies
            self.assertEqual((ready["device"], ready["dtype"]), ("cpu", "float32"))
            self.assertEqual(len(fit["losses"]), 2)
            self.assertEqual(fit["encoded_samples"], 2)
            self.assertEqual(len(sample["nsfw"]), 2)
            self.assertEqual(sample["peak_gpu_bytes"], 0)
            self.assertEqual((root / "result.u8").stat().st_size, 2 * 16 * 16 * 3)
            self.assertFalse(error["ok"])
            self.assertIn("unknown SD15 action", error["error"])


if __name__ == "__main__":
    unittest.main()
