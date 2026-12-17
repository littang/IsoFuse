"""Load portable scalar and small-array parameters; no pickle/model execution."""
import json
from importlib.resources import files
from pathlib import Path


def load_parameters(path=None):
    if path is None:
        text=files("isofuse").joinpath("assets/frozen_parameters.json").read_text(encoding="utf8")
    else:text=Path(path).read_text(encoding="utf8")
    result=json.loads(text)
    if result.get("format_version")!=1:raise ValueError("unsupported parameter format")
    return result
