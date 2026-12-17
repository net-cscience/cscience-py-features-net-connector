"""Exercise the connector on each requested GPU without SPOT, a database or user media."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
import subprocess
import sys

from .gpu_environment import describe


def select(devices, requested):
    ordinals = [int(item) for item in requested.split(",")]
    if any(i < 0 or i >= len(devices) for i in ordinals):
        raise ValueError(f"Choose visible ordinals in range(0, {len(devices)})")
    selected = [devices[i] for i in ordinals]
    if len(set(selected)) != len(selected):
        raise ValueError("Choose distinct physical GPUs")
    return selected


def _worker(uuid, feature, size):
    from importlib import import_module
    from PIL import Image
    from . import gpu_worker

    profile = json.dumps(dict(uuid=uuid, features={feature: size}))
    info = json.loads(gpu_worker.initialize(profile))
    connector = import_module(f"{__package__}.{gpu_worker._MODULES[feature][0]}")
    inputs = []
    for i in range(size):
        with io.BytesIO() as stream, Image.new("RGB", (384, 384), (i * 29 % 256, 100, i * 73 % 256)) as image:
            image.save(stream, format="JPEG")
            inputs.append(stream.getvalue())

    expected = [connector.embed_image(data) for data in inputs]
    gpu_worker.prepare(feature, inputs)
    try:
        actual = [connector.embed_image(data) for data in inputs]
    except BaseException:
        gpu_worker.finish(False)
        raise
    gpu_worker.finish(True)
    similarities = []
    for left, right in zip(expected, actual, strict=True):
        dot = math.sumprod(left, right)
        score = dot / math.sqrt(math.sumprod(left, left) * math.sumprod(right, right))
        if not math.isfinite(score) or score < 0.999:
            raise ValueError(f"{uuid} scalar/batch cosine similarity {score} at position {len(similarities)}")
        similarities.append(score)
    print(json.dumps({**info, "min_cosine": min(similarities)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--feature", choices=["clip", "clip-siglip"], default="clip")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.batch <= 64:
        parser.error("--batch must be between 1 and 64")
    if args.worker:
        return _worker(args.worker, args.feature, args.batch)
    try:
        selected = select(describe()["Devices"], args.gpus)
    except ValueError as exc:
        parser.error(str(exc))

    def launch(uuid):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
        env.pop("OPENAI_API_KEY", None)
        subprocess.run([sys.executable, "-m", f"{__package__}.gpu_check", "--worker", uuid,
                        "--feature", args.feature, "--batch", str(args.batch)], env=env, check=True)

    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        list(pool.map(launch, selected))


if __name__ == "__main__":
    main()
