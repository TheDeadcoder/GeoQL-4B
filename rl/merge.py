"""Add a LoRA adapter to the weights of the model it was trained on and write the result as a model folder.

  python rl/merge.py qwen3-4b out/qwen3-4b/sft/adapter work/qwen3-4b/start --hashes out/qwen3-4b/start.json

The first argument is a published model or a folder. The sum is done on the CPU in double precision on the weight files
themselves, so that every machine writes the same bytes. HASHES gets the SHA-256 of each weight file; if it exists, the
new files must have the hashes in it.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

PLAIN = {"bias": "none", "fan_in_fan_out": False, "use_dora": False, "use_rslora": False, "modules_to_save": None,
         "rank_pattern": {}, "alpha_pattern": {}}


def layers(adapter):
    """The adapter's two matrices for each weight they change, by the weight's name, and the factor of their product."""
    from safetensors.torch import load_file
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    odd = {key: config[key] for key, plain in PLAIN.items() if config.get(key, plain) != plain}
    if odd:
        raise SystemExit(f"{adapter} is not a plain LoRA adapter: {odd}")
    found = {}
    for name, tensor in load_file(Path(adapter) / "adapter_model.safetensors").items():
        layer, _, side = name.removeprefix("base_model.model.").removesuffix(".weight").rpartition(".")
        found.setdefault(f"{layer}.weight", {})[side] = tensor
    return found, config["lora_alpha"] / config["r"]


def merge(weights, adapter, out):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights, out = Path(weights), Path(out)
    changes, factor = layers(adapter)
    out.mkdir(parents=True, exist_ok=True)
    for path in weights.iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copyfile(path, out / path.name)
    hashes = {}
    for path in sorted(weights.glob("*.safetensors")):
        tensors = {}
        with safe_open(path, "pt") as f:
            for name in f.keys():
                tensors[name] = f.get_tensor(name)
                if name in changes:
                    side, old = changes.pop(name), tensors[name]
                    change = side["lora_B"].double() @ side["lora_A"].double() * factor
                    tensors[name] = (old.double() + change).to(old.dtype)
        save_file(tensors, out / path.name, metadata={"format": "pt"})
        with open(out / path.name, "rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    if changes or not hashes:
        raise SystemExit(f"{adapter}: {len(changes)} of its layers are not in {weights}, such as {sorted(changes)[:2]}")
    return hashes


def options(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--hashes")
    return ap.parse_args(argv)


def main(argv=None):
    import models

    opts = options(argv)
    hashes = merge(models.fetch(opts.weights) if opts.weights in models.BASES else opts.weights, opts.adapter, opts.out)
    print(json.dumps(hashes, indent=1))
    if opts.hashes and Path(opts.hashes).exists():
        if json.loads(Path(opts.hashes).read_text()) != hashes:
            raise SystemExit(f"{opts.out} differs from the model in {opts.hashes}")
    elif opts.hashes:
        Path(opts.hashes).write_text(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main()
