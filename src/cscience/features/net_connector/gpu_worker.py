"""Process-local CUDA initialization and ordered batch inference for SPOT."""
from importlib import import_module
import json
import os
import subprocess

from . import batch

_MODULES = {
    "clip": ("clip_connector.clip_connector", "embed_image_batch"),
    "clip-siglip": ("clip_connector.clip_siglip_connector", "embed_image_batch"),
    "clip-spatial": ("clip_spatial_connector.clip_spatial_connector", "image_regions_batch"),
    "nsfw": ("nsfw_connector.nsfw_connector", "classify_image_batch"),
    "yoloe": ("yoloe_connector.yoloe_connector", "classify_image_batch"),
}
_active = {}
_device = None


def pinned(overrides=None):
    options = dict(overrides or {})
    if _device is not None:
        options.update(preferred_device="cuda:0", force_device=True)
    return options


def _verify(torch, expected):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("A GPU worker requires exactly one visible CUDA device")
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        actual = str(uuid).lower().removeprefix("gpu-")
        matches = actual == expected.lower().removeprefix("gpu-")
    else:
        lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                         "--format=csv,noheader,nounits"], text=True, timeout=15)
        ids = {row.split(",")[1].strip() for row in lines.splitlines()
               if "," in row and row.split(",")[0].strip() == str(os.getpid())}
        matches = ids == {expected}
    if not matches:
        raise RuntimeError(f"Cannot verify CUDA placement for worker {os.getpid()} on {expected}")
    return props.name


def initialize(profile_json):
    global _device
    import torch
    import io
    from PIL import Image

    cfg = json.loads(profile_json)
    expected = cfg["uuid"]
    if _device is not None or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError("Invalid worker environment or repeated initialization")
    _device = expected
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda:0")
    card = _verify(torch, expected)
    with io.BytesIO() as stream:
        with Image.new("RGB", (384, 384)) as example:
            example.save(stream, format="JPEG")
        jpeg = stream.getvalue()
    details = {}
    for name, size in cfg["features"].items():
        path, operation = _MODULES[name]
        module = import_module(f"{__package__}.{path}")
        if name == "yoloe":
            options = cfg["yoloe"]
            if options["embedding_mode"] != "use-embedding":
                raise ValueError("GPU workers require a prepared YOLOE prompt archive")
            module.initialize_once(overrides=options)
        elif name == "clip-siglip":
            module.initialize_once(overrides={"model_name": "ViT-gopt-16-SigLIP2-384", "pretrained": "webli"})
        else:
            module.initialize_once()
        info = json.loads(module.get_feature_info())
        if info["device"] != "cuda:0":
            raise RuntimeError(f"{name} resolved to {info['device']}, expected cuda:0")
        if name == "clip-spatial":
            h, w = info["configuration"]["grid_shape"]
            if size * (h * w + 1) > 128:
                raise ValueError("Reduce clip-spatial batch size to at most 128 total views")
        _active[name] = (getattr(module, operation), size)
        _predict(name, [jpeg] * size)
        torch.cuda.synchronize()
        _verify(torch, expected)
        details[name] = dict(model=info.get("model_name"), batch=size, device=info["device"])
    return json.dumps(dict(uuid=expected, name=card, providers=details, torch=torch.__version__,
                           cuda=torch.version.cuda, peak_bytes=torch.cuda.max_memory_allocated()))


def _predict(name, inputs):
    operation, limit = _active[name]
    if not 0 < len(inputs) <= limit:
        raise ValueError("Inference batch exceeds configured size")
    result = operation(inputs)
    if name == "yoloe":
        result = [json.dumps(item) for item in json.loads(result)]
    if len(result) != len(inputs) or any(row is None for row in result):
        raise ValueError(f"Incomplete {name} response")
    return result


def prepare(name, inputs, measure=False):
    import torch
    inputs = [bytes(data) for data in inputs]
    if measure:
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    result = _predict(name, inputs)
    elapsed = -1.0
    if measure:
        stop.record()
        stop.synchronize()
        elapsed = start.elapsed_time(stop)
    batch.stage(name, inputs, result)
    return float(elapsed)


def finish(check):
    batch.finish(check)
