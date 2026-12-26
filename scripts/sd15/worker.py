"""Private local JSON-lines interface to the Julia SD15Pipeline session."""

import json
import os
import sys
import time
from pathlib import Path

# Keep stdout exclusively for control messages, even if a dependency prints.
_channel = sys.stdout
sys.stdout = sys.stderr
sys.stdin.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def reply(**fields):
    print(json.dumps(fields, allow_nan=False), file=_channel, flush=True)


def execute(pipe, request):
    import numpy as np

    action = request["action"]
    options = request["options"]
    if action == "generate":
        from runtime import generate

        images, nsfw = generate(pipe, **options)
        with open(request["pixels"], "xb") as output:
            for image in images:
                output.write(image.convert("RGB").tobytes())
        return dict(nsfw=nsfw)
    if action == "train":
        from lora import train_lora

        # Julia writes contiguous little-endian NHWC, one minibatch at a time.
        # Copy-on-write allows torch.from_numpy without modifying the input.
        shape = (len(request["captions"]), request["height"], request["width"], 3)
        images = np.memmap(request["pixels"], dtype="<f4", mode="c", shape=shape)
        return train_lora(pipe, images, request["captions"], **options)
    raise ValueError("unknown SD15 action")


def serve():
    import torch
    from runtime import load_pipeline, resolve_device

    config = json.loads(input())
    if config["threads"]:
        torch.set_num_threads(config["threads"])
    device, dtype = resolve_device(config["device"], config["dtype"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    start = time.monotonic()
    pipe = load_pipeline(config["dir"], device, dtype)
    # Long CPU runs should show progress in a terminal without mixing it with JSON.
    pipe.set_progress_bar_config(disable=not sys.stderr.isatty(), file=sys.stderr, mininterval=1.0)
    cuda = device.type == "cuda"
    reply(ok=True, device=str(device), dtype=str(dtype).removeprefix("torch."),
          gpu=torch.cuda.get_device_name(device) if cuda else None,
          torch=torch.__version__, threads=torch.get_num_threads(),
          seconds=time.monotonic() - start)
    for line in sys.stdin:
        try:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.monotonic()
            result = execute(pipe, json.loads(line))
            if cuda:
                torch.cuda.synchronize(device)
            reply(ok=True, seconds=time.monotonic() - start,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                  **result)
        except Exception as exc:
            # Do not reuse a session after an interrupted adapter update.
            reply(ok=False, error=f"{type(exc).__name__}: {exc}")
            return


if __name__ == "__main__":
    try:
        serve()
    except Exception as exc:
        reply(ok=False, error=f"{type(exc).__name__}: {exc}")
        sys.exit(1)
