"""Describe the active venv and CUDA allocation to the SPOT supervisor without loading models."""
import ctypes
import json
import os
from pathlib import Path
import sys
import sysconfig
from uuid import UUID


def devices():
    cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")

    def checked(function, *args):
        status = function(*args)
        if status:
            raise RuntimeError(f"{function.__name__} failed with CUDA status {status}")

    checked(cuda.cuInit, 0)
    count = ctypes.c_int()
    checked(cuda.cuDeviceGetCount, ctypes.byref(count))
    read_uuid = getattr(cuda, "cuDeviceGetUuid_v2", cuda.cuDeviceGetUuid)
    result = []
    for ordinal in range(count.value):
        handle, raw = ctypes.c_int(), ctypes.create_string_buffer(16)
        checked(cuda.cuDeviceGet, ctypes.byref(handle), ordinal)
        checked(read_uuid, raw, handle)
        result.append(f"GPU-{UUID(bytes=raw.raw)}")
    return result


def describe():
    if sys.version_info[:2] != (3, 13) or sys.prefix == sys.base_prefix:
        raise RuntimeError("Expected a Python 3.13 virtual environment")
    if os.name == "nt":
        library = Path(sys.base_prefix, "python313.dll")
    else:
        library = Path(sysconfig.get_config_var("LIBDIR"), sysconfig.get_config_var("LDLIBRARY"))
    if not library.is_file() or library.suffix == ".a":
        raise RuntimeError(f"Python.NET requires a shared Python library, got {library}")
    return dict(Library=str(library.resolve()), Home=sys.base_prefix,
                Site=sysconfig.get_path("purelib"), Devices=devices())


if __name__ == "__main__":
    print(json.dumps(describe()))
