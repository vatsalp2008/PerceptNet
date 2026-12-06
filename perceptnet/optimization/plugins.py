"""PerceptNet's TensorRT plugins (plan P3): loading the plugin library and creating plugin layers.

    from perceptnet.optimization.plugins import load_plugins, plugin_layer
    load_plugins()                                       # once per process, before building or loading engines
    layer = plugin_layer(network, "Scale", [x], scale=2.0)

The library is ``build/trt_plugins/libperceptnet_trt_plugins.so`` (``make plugins``,
``csrc/trt_plugins/build.sh``) or the file ``$PERCEPTNET_TRT_PLUGINS`` names. TensorRT loads it
through its plugin registry, which calls the library's ``getCreators()``. Engines that contain
plugin layers need the library loaded before they are deserialized.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = REPO / "build" / "trt_plugins" / "libperceptnet_trt_plugins.so"
NAMESPACE = "perceptnet"
_loaded = {}


def library_path(path=None) -> Path:
    return Path(path or os.environ.get("PERCEPTNET_TRT_PLUGINS") or DEFAULT_LIBRARY)


def library_fingerprint(path=None) -> Optional[str]:
    """SHA-256 prefix of the plugin library, for engine caches: engines built with other plugin code
    must be rebuilt."""
    p = library_path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None


def load_plugins(path=None):
    """Register the library's plugins with TensorRT (once per process); returns its handle."""
    import tensorrt as trt

    p = library_path(path).resolve()
    if str(p) in _loaded:
        return _loaded[str(p)]
    if not p.is_file():
        raise FileNotFoundError(f"TensorRT plugin library {p} not found: run `make plugins` (csrc/trt_plugins/build.sh)")
    handle = trt.get_plugin_registry().load_library(str(p))
    if handle is None:
        raise RuntimeError(f"TensorRT could not load the plugin library {p}")
    _loaded[str(p)] = handle
    return handle


def _field(trt, name, value):
    arr = np.asarray(value)
    if arr.dtype.kind == "f":
        return trt.PluginField(name, arr.astype(np.float32).reshape(-1), trt.PluginFieldType.FLOAT32)
    if arr.dtype.kind in "iub":
        return trt.PluginField(name, arr.astype(np.int32).reshape(-1), trt.PluginFieldType.INT32)
    raise TypeError(f"plugin field {name}: unsupported value {value!r}")


def plugin_layer(network, name: str, inputs, version: str = "1", **fields):
    """Add plugin ``perceptnet::<name>`` to ``network`` on ``inputs`` (a list of ITensor)."""
    import tensorrt as trt

    creator = trt.get_plugin_registry().get_creator(name, version, NAMESPACE)
    if creator is None:
        raise RuntimeError(f"plugin {NAMESPACE}::{name} v{version} is not registered: call load_plugins() first")
    fc = trt.PluginFieldCollection([_field(trt, k, v) for k, v in fields.items()])
    plugin = creator.create_plugin(name, fc, trt.TensorRTPhase.BUILD)
    if plugin is None:
        raise RuntimeError(f"creating plugin {NAMESPACE}::{name} failed")
    return network.add_plugin_v3(list(inputs), [], plugin)
