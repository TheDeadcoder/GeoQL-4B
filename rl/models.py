"""The three base models of the RL study, pinned, and the one way their text is written and read.

Fine-tuning, RL and evaluation all use prompt_ids, example and answer_text, so a training answer starts exactly where
a generated one does. Thinking is off everywhere.

  python rl/models.py qwen3-4b lfm3-1.7b      # download the published weights of these models
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKENIZERS = ROOT / "checkpoints" / "tokenizers"
sys.path.append(str(ROOT / "scripts"))  # the pilot's reward, grader and prompt modules

TEMPLATE = {"enable_thinking": False}
ANSWER_TOKENS = 256
FENCE = "```overpassql\n"
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
PACKAGES = ("torch", "transformers", "trl", "peft", "vllm", "accelerate", "datasets", "tokenizers")


@dataclass(frozen=True)
class Base:
    repo: str
    revision: str
    template: str  # SHA-256 of the chat template
    lora: tuple[str, ...]  # the layers that get an adapter


BASES = {
    "qwen3-4b": Base(
        "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554",
        "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326",
        (*ATTENTION, "gate_proj", "up_proj", "down_proj")),
    "lfm3-1.7b": Base(
        "LiquidAI/LFM3-1.7B", "f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        "9587f19b9e5a7bff8fb919556267f33fa886c7dce6818a68fe074175b616a094",
        (*ATTENTION, "in_proj", "out_proj", "w1", "w2", "w3")),
    "granite-4.2-3b": Base(
        "ibm-granite/granite-4.2-3b", "4e9c275e232f10211ec88644d106a1f6a1b60e06",
        "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258",
        (*ATTENTION, "gate_proj", "up_proj", "down_proj")),
}


def load(auto, name):
    """A model's tokenizer or configuration, from a local copy if there is one, else from its pinned revision."""
    base, local = BASES[name], TOKENIZERS / name
    return auto.from_pretrained(local) if local.is_dir() else auto.from_pretrained(base.repo, revision=base.revision)


def load_tokenizer(name):
    from transformers import AutoTokenizer
    tokenizer = load(AutoTokenizer, name)
    if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != BASES[name].template:
        raise SystemExit(f"{name}: the chat template is not the pinned one")
    tokenizer.response_template = None  # with one, TRL hands the reward parsed fields instead of the answer
    return tokenizer


def prompt_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                         **TEMPLATE)["input_ids"]


def example(tokenizer, messages):
    """A training example: the prompt as in generation, then the answer and its end token, which alone are learned."""
    prompt = prompt_ids(tokenizer, messages[:-1])
    answer = tokenizer(messages[-1]["content"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def answer_text(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def gold_answer(task):
    return f"{FENCE}{task.interpretations[0].program}\n```"


def load_tasks(refs, keep=None):
    """geoql-env tasks from files, folders or `benchmark[:split]`, only those listed in the file `keep` if given."""
    from env_prompts import load
    wanted = set(Path(keep).read_text().split()) if keep else None
    chosen = [t for t in load([str(ref) for ref in refs]) if wanted is None or t.id in wanted]
    if not chosen or (wanted and len(chosen) != len(wanted)):
        raise SystemExit(f"{len(chosen)} tasks found, {len(wanted or [])} wanted")
    return chosen


def fetch(name):
    """The folder of a model's published files, downloaded once, without code files: the libraries know all three."""
    from huggingface_hub import snapshot_download
    folder = snapshot_download(BASES[name].repo, revision=BASES[name].revision,
                               allow_patterns=["*.safetensors", "*.json", "*.jinja", "merges.txt"])
    return settle_positions(folder, ROOT / "work" / name / "published")


def settle_positions(published, folder):
    """The published files, or `folder` with links to them and a clearer configuration.

    LFM3's full-attention layers turn only a part of each head by the word position. Its configuration says so with a
    `partial_rotary_factor` next to the type `default`. vLLM reads that as the type `proportional`, like the code
    published with the model; transformers ignores the factor and would train another model than vLLM runs."""
    config = json.loads((Path(published) / "config.json").read_text())
    unclear = [rope for rope in (config.get("rope_parameters") or {}).values() if isinstance(rope, dict)
               and rope.get("rope_type") == "default" and rope.get("partial_rotary_factor", 1) != 1]
    if not unclear:
        return str(published)
    for rope in unclear:
        rope["rope_type"] = "proportional"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for path in Path(published).iterdir():
        if path.name != "config.json" and not (folder / path.name).exists():
            (folder / path.name).symlink_to(path.resolve())
    (folder / "config.json").write_text(json.dumps(config, indent=1))
    return str(folder)


def adapter_config(name, rank):
    from peft import LoraConfig
    return LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none", target_modules=list(BASES[name].lora),
                      task_type="CAUSAL_LM")


def serving(adapter):
    """vLLM's request for an adapter next to the weights and the settings it needs; nothing without an adapter."""
    if not adapter:
        return None, {}
    from vllm.lora.request import LoRARequest
    rank = json.loads((Path(adapter) / "adapter_config.json").read_text())["r"]
    return LoRARequest("adapter", 1, str(adapter)), {"enable_lora": True, "max_lora_rank": rank}


def precision(cpu, bits=16):
    full = cpu or bits == 32
    return {"use_cpu": cpu, "bf16": not full, "model_init_kwargs": {"dtype": "float32" if full else "bfloat16"}}


def record(folder, opts, **more):
    """Write what a run was made with to run.json: its options, the package versions, the GPU and more."""
    import torch
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    (Path(folder) / "run.json").write_text(json.dumps(
        {"options": vars(opts), "versions": versions, "gpu": gpu, **more}, indent=1, default=str))


if __name__ == "__main__":
    for chosen in sys.argv[1:]:
        print(chosen, fetch(chosen))
