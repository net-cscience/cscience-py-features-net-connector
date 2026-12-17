"""Batch adapter for SCIRE's per-coordinate result converters.

One process owns one producer. Prepared results cannot outlive their input batch.
"""
from collections import deque
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from io import BytesIO
from threading import get_ident

from PIL import Image

_pending = None


@contextmanager
def decode(encoded):
    with ExitStack() as stack:
        frames = []
        for payload in encoded:
            with Image.open(BytesIO(payload)) as source:
                frames.append(stack.enter_context(source.convert("RGB")))
        yield frames


def ordered(items, count):
    if len(items) != count or set(items) != set(range(count)):
        raise ValueError("Missing, duplicated or unexpected inference keys")
    return [items[i] for i in range(count)]


def stage(provider, inputs, predictions):
    global _pending
    if _pending is not None or not inputs or len(inputs) != len(predictions):
        raise RuntimeError("Invalid or overlapping inference batch")
    rows = deque((sha256(data).digest(), result) for data, result in zip(inputs, predictions, strict=True))
    _pending = (get_ident(), provider, rows)


def take(provider, encoded):
    if _pending is None:
        return None
    thread, owner, rows = _pending
    if get_ident() != thread or owner != provider or not rows or rows[0][0] != sha256(bytes(encoded)).digest():
        raise RuntimeError("The requested image does not match the prepared batch")
    return rows.popleft()[1]


def finish(check=True):
    global _pending
    active, _pending = _pending, None
    if check and (active is None or active[2]):
        raise RuntimeError("Incomplete consumption of inference batch")
