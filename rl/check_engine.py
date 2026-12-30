"""Check a model in the trainer and in vLLM with a few RL steps, before any long run.

  python rl/check_engine.py --arm S --base lfm3-1.7b --weights work/lfm3-1.7b/check --steps 10 --lr 2e-4 \
      --tasks geoql-env/data/train-tasks --out out/lfm3-1.7b/check/rl

The options are those of grpo.py. At each step vLLM writes answers with the current weights and the trainer scores the
same tokens. The check fails if the two log-probabilities differ by more than 0.01 per token on average at any step,
or if training changed them by less than three times that, since a lost weight update would then go unnoticed. The
learning rate of the first step is 0, so the answers from the third step on are the first after an update.
"""

import json
import statistics
from pathlib import Path

import grpo
import models

LIMIT = 0.01


def update_size(trainer, answers):
    """Mean change per token that training made to the log-probabilities of these answers."""
    import torch

    prompts = {row["task_id"]: row["prompt"] for row in trainer.train_dataset}
    total = count = 0
    for task, answer in answers:
        ids = torch.tensor([models.prompt_ids(trainer.processing_class, prompts[task]) + list(answer)],
                           device=trainer.accelerator.device)
        score = lambda: trainer._get_per_token_logps_and_entropies(
            trainer.model, ids, torch.ones_like(ids), len(answer))[0]
        with torch.no_grad():
            trained = score()
            with trainer.model.disable_adapter():
                total += (trained - score()).abs().sum().item()
        count += len(answer)
    return total / count


def main(argv=None, grader=None, prepare=None):
    import torch

    opts = grpo.options(argv)
    trainer = grpo.build(opts, grader)
    if prepare:
        prepare(trainer)
    trainer.train()
    log = grpo.audit(opts.out)
    history = [json.loads(line) for line in open(Path(opts.out) / "history.jsonl")]
    gaps = [row[grpo.GAP] for row in history if grpo.GAP in row]
    times = [row["time"] for row in history if "loss" in row]
    report = {
        "gap_before_updates": max(gaps[:2], default=None), "gap_after_updates": max(gaps[2:], default=None),
        "update_size": update_size(trainer, trainer.reward_funcs[0].last),
        "seconds_per_step": statistics.median(b - a for a, b in zip(times[1:], times[2:])),
        "gpu_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1) if torch.cuda.is_available() else None, **log}
    report["ok"] = len(gaps) == opts.steps and log["gap"] <= LIMIT and report["update_size"] >= 3 * LIMIT
    (Path(opts.out) / "check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    raise SystemExit(0 if main()["ok"] else 1)
