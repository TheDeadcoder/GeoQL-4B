"""Check a model in the trainer and in vLLM with a few RL steps, before any long run.

  python rl/check_engine.py --arm S --base lfm3-1.7b --weights work/lfm3-1.7b/check --steps 10 --lr 2e-4 \
      --tasks geoql-env/data/rl-tasks/train --out out/lfm3-1.7b/check/rl

The options are those of grpo.py. At each step vLLM writes answers with the current weights and the trainer scores the
same tokens. The check is whether the updates reach vLLM. It fails if training changed the log-probabilities by less
than 0.03 per token, since a lost update would then go unnoticed, or if the two engines are further apart after the
updates than before them, by more than 0.005 per token on average. The learning rate of the first step is 0, so the
answers from the third step on are the first after an update. check_exact.py tells whether the models are the same.
"""

import json
import statistics
from pathlib import Path

import grpo
import models

UPDATE, GROWTH = 0.03, 0.005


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
    for name in ("rollouts.jsonl", "history.jsonl"):
        (Path(opts.out) / name).unlink(missing_ok=True)
    trainer = grpo.build(opts, grader)
    if prepare:
        prepare(trainer)
    trainer.train()
    log = grpo.audit(opts.out)
    history = [json.loads(line) for line in open(Path(opts.out) / "history.jsonl")]
    gaps = [row[grpo.GAP] for row in history if grpo.GAP in row]
    times = [row["time"] for row in history if "loss" in row]
    report = {
        "gap_before_updates": statistics.fmean(gaps[:2]), "gap_after_updates": statistics.fmean(gaps[2:]),
        "update_size": update_size(trainer, trainer.reward_funcs[0].last),
        "seconds_per_step": statistics.median(b - a for a, b in zip(times[1:], times[2:])),
        "gpu_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1) if torch.cuda.is_available() else None, **log}
    report["ok"] = (len(gaps) == opts.steps and report["update_size"] >= UPDATE
                    and report["gap_after_updates"] <= report["gap_before_updates"] + GROWTH)
    (Path(opts.out) / "check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    raise SystemExit(0 if main()["ok"] else 1)
