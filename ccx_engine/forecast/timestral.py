"""Offline inference via Mistral's official Timestral implementation."""

from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .models import ModelOutput

SIZES = {
    "5M": ("bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f", 20_843_960,
           "7ace108c4987e7f2a99a75a445240019d1d31c2117139d1bd05ffdfd25aca738"),
    "28M": ("49b26409ac87b5935539a5d8ffe7f397b720db47", 111_296_464,
            "dfc83c6220937ce5fc6687b35a4df94cd25e28a2cfe6fb92a23dad6301b2015d"),
    "123M": ("5a147287addda85f6acd8da3fb8858fe9af7e8f7", 490_445_904,
             "599fafa73cadbbc800b5a346ca900fa741ee3e5fd22e3b4a4430e151e74f4bc2"),
    "209M": ("9874d252ab0aae16f7f7c999f98f98d6ad7d8365", 837_271_648,
             "1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa"),
}
DEFAULT_SIZE = "5M"
SOURCE_REVISION = "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"


def checkpoint_path(root, size):
    revision, _, _ = SIZES[size]
    return root / f"Timestral-{size}" / revision


@lru_cache(maxsize=1)
def _load_checkpoint(path):
    from timestral import TimestralForecaster

    return TimestralForecaster.from_pretrained(path, device="cpu", local_files_only=True)


def forecast(series, horizon, params):
    size = params.get("size", DEFAULT_SIZE)
    model_root = params.get("model_root")
    if not model_root or not params.get("license_confirmed"):
        raise ValueError("Confirm that your Timestral use is permitted by the model weights license.")
    path = checkpoint_path(Path(model_root), size)
    if not path.is_dir():
        raise ValueError(f"Download Timestral-{size} before running a forecast.")
    forecaster = _load_checkpoint(str(path))
    context = series.to_numpy(dtype=np.float32)[-32768:]
    result = forecaster.forecast(context, prediction_length=horizon)
    return ModelOutput(np.asarray(result.median).reshape(horizon),
                       np.asarray(result.quantile(0.10)).reshape(horizon),
                       np.asarray(result.quantile(0.90)).reshape(horizon),
                       {"size": size, "checkpoint_revision": SIZES[size][0], "runtime": version("timestral"),
                        "source_revision": SOURCE_REVISION, "torch": version("torch"), "device": "cpu"})
