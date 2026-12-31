"""Fine-tune a model on chat examples with a LoRA adapter, one checkpoint per epoch.

  python rl/sft.py --base qwen3-4b --data data_out/sft_train.jsonl --out out/qwen3-4b/sft
  python rl/sft.py --base qwen3-4b --weights work/qwen3-4b/start --tasks geoql-env/data/rl-tasks/train --keep keep.txt \
      --rank 32 --epochs 2 --out out/qwen3-4b/G

DATA is JSON lines {"messages"}, each ending with the answer. The second form is run G of the RL study: the correct
programs of the RL tasks instead of rewards. The settings are those of the first GeoQL-4B fine-tuning (sft_modal.py)
with PyTorch's AdamW in place of the 8-bit one. A run that stopped continues from its last checkpoint.
"""

import argparse
import json
import random
from pathlib import Path

import models


def options(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=models.BASES, required=True)
    ap.add_argument("--weights", help="folder of the model to start from (default: the published base model)")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--data")
    source.add_argument("--tasks", nargs="+")
    ap.add_argument("--keep", help="ids of the tasks to use, one per line (default: all)")
    ap.add_argument("--limit", type=int, help="train on at most this many examples, drawn at random")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", type=int, choices=(16, 32), default=16)
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args(argv)


def conversations(opts):
    if opts.data:
        return [json.loads(line)["messages"] for line in open(opts.data) if line.strip()]
    from geoql_env import prompt
    return [prompt.messages(t, "single_shot", 0) + [{"role": "assistant", "content": models.gold_answer(t)}]
            for t in models.load_tasks(opts.tasks, opts.keep)]


def build(opts):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    tokenizer = models.load_tokenizer(opts.base)
    chats = conversations(opts)
    if opts.limit and opts.limit < len(chats):
        chats = random.Random(opts.seed).sample(chats, opts.limit)
    data = Dataset.from_list([models.example(tokenizer, chat) for chat in chats])
    config = SFTConfig(
        output_dir=opts.out, seed=opts.seed, num_train_epochs=opts.epochs, per_device_train_batch_size=opts.batch,
        learning_rate=opts.lr, lr_scheduler_type="cosine", warmup_steps=0.03, optim="adamw_torch_fused",
        weight_decay=0.01, max_grad_norm=1.0, max_length=None, packing=False, save_strategy="epoch",
        logging_steps=10, report_to="none", **models.precision(opts.cpu, opts.bits))
    return SFTTrainer(model=str(opts.weights or models.fetch(opts.base)), processing_class=tokenizer, args=config,
                      train_dataset=data, peft_config=models.adapter_config(opts.base, opts.rank))


def main(argv=None):
    from transformers.trainer_utils import get_last_checkpoint

    opts = options(argv)
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    trainer = build(opts)
    models.record(out, opts, examples=len(trainer.train_dataset), config=trainer.args.to_dict())
    trainer.train(resume_from_checkpoint=get_last_checkpoint(out))
    with open(out / "history.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in trainer.state.log_history)
    return trainer


if __name__ == "__main__":
    main()
