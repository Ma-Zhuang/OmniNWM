"""Load the shared VAE or a sharded student without materializing a second model."""

import json
from pathlib import Path

from safetensors.torch import load_file


def load_checkpoint(model, from_pretrained, **kwargs):
    path = Path(from_pretrained)
    if path.is_file():
        model.load_state_dict(load_file(path), strict=True)
        return model

    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    missing = set(model.state_dict())
    for name in sorted(set(index.values())):
        shard = load_file(path / name)
        if any(index.get(key) != name for key in shard):
            raise ValueError(f"Invalid checkpoint index for {name}")
        result = model.load_state_dict(shard, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected tensors in {name}: {result.unexpected_keys}")
        missing.difference_update(shard)
        del shard
    if missing:
        raise ValueError(f"Missing tensors: {sorted(missing)}")
    return model
