"""One RL run (GRPO) from a fine-tuned model on geoql-env tasks, with one of four rewards.

  E  1 if the answer is right on the real world and on every witness world, else 0
  R  1 if it is right on the real world, else 0
  S  the similarity reward of the first GeoQL-4B (format, KVS, structure, chrF, exact match, with its weights)
  N  E's rewards shuffled among the answers of a step, so that they carry no information

  python rl/grpo.py --arm E --base qwen3-4b --weights work/qwen3-4b/start --tasks geoql-env/data/rl-tasks/train \
      --keep out/qwen3-4b/keep.txt --steps 600 --seed 1 --out out/qwen3-4b/E-1
  python rl/grpo.py --audit out/qwen3-4b/E-1

The task order depends only on the seed and the tasks and is written to order.txt first. Every answer is logged in
rollouts.jsonl with every reward and the one paid, and the run fails at its end if the log does not match the order
or the rewards. A run that was interrupted continues from its last checkpoint.

A run ends for good, with the reason in stopped.txt, if over any 25 steps in a row vLLM and the trainer are further
apart than LIMITS allows, or if more than 0.5% of its answers get no result on the real map (a timeout or a runtime
error). All runs of that model are then repeated with --bits 32, where the two agree up to a much smaller rounding.
"""

import argparse
import itertools
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import models

PROMPTS, SAMPLES = 8, 8
PARTS = ("format", "kvs", "struct", "chrf", "em")
GAP = "sampling/sampling_logp_difference/mean"  # how far vLLM and the trainer are apart on the answers of a step
WINDOW, NO_RESULT = 25, 0.005
LIMITS = {  # of the mean over WINDOW steps
    "loss": (-math.inf, math.inf),  # not NaN
    GAP: (0, 0.02),
    "sampling/frac_modified_importance_sampling_ratio": (0, 0.01),  # answers left out by TRL's correction for the gap
    "sampling/importance_sampling_ratio/mean": (0.9, 1.1)}  # the weight that the correction gives to an answer


def options(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", help="only check the log of this finished run")
    ap.add_argument("--arm", choices="ERSN")
    ap.add_argument("--base", choices=models.BASES)
    ap.add_argument("--weights", help="folder of the model to start from (default: the published base model)")
    ap.add_argument("--tasks", nargs="+", help="geoql-env task files or folders")
    ap.add_argument("--keep", help="ids of the tasks to train on, one per line (default: all)")
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--save", type=int, default=75, help="steps between checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--answer-tokens", type=int, default=models.ANSWER_TOKENS)
    ap.add_argument("--gpu-memory", type=float, default=0.45, help="share of the GPU's memory for vLLM")
    ap.add_argument("--bits", type=int, choices=(16, 32), default=16, help="number format of the trainer and of vLLM")
    ap.add_argument("--cpu", action="store_true", help="for the tests: no GPU and no vLLM")
    opts = ap.parse_args(argv)
    if not opts.audit and not (opts.arm and opts.base and opts.tasks and opts.out):
        ap.error("--arm, --base, --tasks and --out are required")
    return opts


def task_order(ids, seed, count):
    """`count` task ids: pass after pass over all tasks, each in a new order drawn from the seed."""
    ids, rng, order = sorted(ids), random.Random(seed), []
    while len(order) < count:
        order += rng.sample(ids, len(ids))
    return order[:count]


def similarity(text, reference):
    from env_grpo import OLD_FUNCS
    return {part: func([text], ref_query=[reference])[0] for part, func in zip(PARTS, OLD_FUNCS, strict=True)}


def pay(arm, rows, seed, step):
    """What the answers of one step earn, from their logged fields alone."""
    if arm == "S":
        from env_grpo import OLD_WEIGHTS
        return [sum(w * row[part] for w, part in zip(OLD_WEIGHTS, PARTS, strict=True)) for row in rows]
    if arm == "R":
        return [float(row["real"]) for row in rows]
    passed = [float(row["category"] == "pass") for row in rows]
    return random.Random(f"{seed} {step}").sample(passed, len(passed)) if arm == "N" else passed


def read(out, name):
    with open(Path(out) / name) as f:
        return [json.loads(line) for line in f]


def stop(out, reason):
    (Path(out) / "stopped.txt").write_text(f"{reason}\n")
    raise SystemExit(f"{out} stopped: {reason}")


def check_engines(out):
    """Stop a run whose log breaks a limit over any WINDOW steps in a row."""
    steps = [row for row in read(out, "history.jsonl") if "loss" in row]
    for name, (low, high) in LIMITS.items():
        values = [row[name] for row in steps]
        for i in range(len(values) - WINDOW + 1):
            mean = round(statistics.fmean(values[i:i + WINDOW]), 6)
            if not low <= mean <= high:
                stop(out, f"{name} is {mean} on average in steps {steps[i]['step']} to {steps[i + WINDOW - 1]['step']}")


def no_result(row):
    return row["category"] in ("timeout", "runtime_error") and not row["real"]


def check_results(out, missing, answers):
    if missing > NO_RESULT * answers:
        stop(out, f"{missing} of {answers} answers have no result on the real map")


class Reward:
    """Grades the answers of a step once, logs them with every reward and pays the reward of the arm."""

    def __init__(self, arm, seed, tokenizer, tasks, grader, log, answers):
        self.arm, self.seed, self.tokenizer, self.grader, self.log = arm, seed, tokenizer, grader, Path(log)
        self.answers, self.missing = answers, 0
        self.references = {t.id: t.interpretations[0].program for t in tasks}
        self.ends = {tokenizer.eos_token_id, tokenizer.pad_token_id}

    def __call__(self, completion_ids, task_id, trainer_state, log_metric=None, **kwargs):
        step, started = trainer_state.global_step + 1, time.time()
        texts = [models.answer_text(self.tokenizer, ids) for ids in completion_ids]
        rows = [{"step": step, "task": task, "sample": i % SAMPLES, "text": text, "tokens": len(ids),
                 "truncated": ids[-1] not in self.ends, "category": verdict["category"], "real": verdict["real"],
                 **similarity(text, self.references[task])}
                for i, (task, text, ids, verdict) in enumerate(
                    zip(task_id, texts, completion_ids, self.grader.verdicts(task_id, texts), strict=True))]
        paid = pay(self.arm, rows, self.seed, step)
        self.last = list(zip(task_id, completion_ids, strict=True))
        if log_metric:
            log_metric("reward_seconds", time.time() - started)
        with open(self.log, "a") as f:
            f.writelines(json.dumps({**row, "paid": p}, ensure_ascii=False) + "\n"
                         for row, p in zip(rows, paid, strict=True))
        self.missing += sum(map(no_result, rows))
        check_results(self.log.parent, self.missing, self.answers)
        return paid


def start_engine(llm, opts, **settings):
    """vLLM as TRL starts it, but able to apply an adapter and with the run's seed: TRL gives every run the seed 0."""
    settings |= {"enable_lora": True, "max_lora_rank": opts.rank, "seed": opts.seed}
    if opts.bits == 32:
        settings["dtype"] = "float32"
    return llm(**settings)


def serve_adapter(trainer):
    """Let vLLM apply the adapter next to the starting weights. TRL merges it into them after every step instead, and in
    bf16 that drops most of a change as small as RL's. Each version gets a folder of its own, because vLLM reuses cached
    prompts for the same adapter path."""
    from vllm.lora.request import LoRARequest

    engine, versions, folder = trainer.vllm_generation, itertools.count(1), tempfile.TemporaryDirectory()
    generate = engine.llm.generate

    def sync_weights():
        version = next(versions)
        path = Path(folder.name) / str(version)
        trainer.model.save_pretrained(path)
        engine.llm.generate = partial(generate, lora_request=LoRARequest(f"adapter-{version}", version, str(path)))
        shutil.rmtree(Path(folder.name) / str(version - 1), ignore_errors=True)

    engine.sync_weights = sync_weights


def build(opts, grader=None):
    from datasets import Dataset
    from env_grade import Grader
    from geoql_env import prompt
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from trl.generation import vllm_generation

    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    weights = str(opts.weights or models.fetch(opts.base))
    tokenizer, tasks = models.load_tokenizer(opts.base), models.load_tasks(opts.tasks, opts.keep)
    prompts = {t.id: prompt.messages(t, "single_shot", 0) for t in tasks}
    order = task_order(prompts, opts.seed, opts.steps * PROMPTS)
    (out / "order.txt").write_text("".join(task + "\n" for task in order))
    tokens = {task: models.prompt_ids(tokenizer, messages) for task, messages in prompts.items()}
    reward = Reward(opts.arm, opts.seed, tokenizer, tasks, grader or Grader(tasks), out / "rollouts.jsonl",
                    opts.steps * PROMPTS * SAMPLES)

    class History(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            with open(out / "history.jsonl", "a") as f:
                f.write(json.dumps({"step": state.global_step, "time": time.time(), **logs}) + "\n")
            if not opts.cpu:
                check_engines(out)

    config = GRPOConfig(
        output_dir=str(out), seed=opts.seed, max_steps=opts.steps, learning_rate=opts.lr,
        lr_scheduler_type="constant_with_warmup", warmup_steps=0.03, optim="adamw_torch_fused", weight_decay=0.01,
        max_grad_norm=0.5, per_device_train_batch_size=PROMPTS * SAMPLES // 4, gradient_accumulation_steps=4,
        num_generations=SAMPLES, shuffle_dataset=False, max_completion_length=opts.answer_tokens,
        mask_truncated_completions=True, temperature=1.0, beta=0.0, loss_type="dapo", scale_rewards="group",
        chat_template_kwargs=models.TEMPLATE, **models.precision(opts.cpu, opts.bits),
        use_vllm=not opts.cpu, vllm_gpu_memory_utilization=opts.gpu_memory,
        vllm_max_model_length=max(map(len, tokens.values())) + opts.answer_tokens, save_steps=opts.save,
        logging_steps=1, report_to="none")
    if not opts.cpu:
        vllm_generation.LLM = partial(start_engine, vllm_generation.LLM, opts)
    trainer = GRPOTrainer(
        model=weights, processing_class=tokenizer, args=config, reward_funcs=reward, callbacks=[History()],
        peft_config=models.adapter_config(opts.base, opts.rank),
        train_dataset=Dataset.from_list([{"prompt": prompts[task], "task_id": task} for task in order]))
    if trainer._tokenize_prompts(list(prompts.values()))[0] != list(tokens.values()):
        raise SystemExit("the trainer writes the prompts differently from models.prompt_ids")
    if not opts.cpu:
        serve_adapter(trainer)
    models.record(out, opts, tasks=len(tasks), config=config.to_dict())
    return trainer


def resume_point(out):
    """The last checkpoint, with the logs cut back to it so that repeated steps are not logged twice."""
    from transformers.trainer_utils import get_last_checkpoint
    last = get_last_checkpoint(out)
    done = int(last.rpartition("-")[2]) if last else 0
    for path in (Path(out) / "rollouts.jsonl", Path(out) / "history.jsonl"):
        if path.exists():
            with open(path) as f:
                lines = list(itertools.takewhile(
                    lambda line: line.endswith("\n") and json.loads(line)["step"] <= done, f))
            path.write_text("".join(lines))
    return last


def audit(out):
    """Fail unless the log has the tasks of order.txt in that order, pays what its own fields say and is within the
    limits. The report has the shares of all answers and, of all steps, the largest mean gap per token between vLLM and
    the trainer."""
    out = Path(out)
    opts = json.loads((out / "run.json").read_text())["options"]
    rows, order = read(out, "rollouts.jsonl"), (out / "order.txt").read_text().split()
    if [(r["step"], r["task"], r["sample"]) for r in rows] != [
            (i // PROMPTS + 1, task, s) for i, task in enumerate(order) for s in range(SAMPLES)]:
        raise SystemExit(f"{out}: the logged tasks are not those of order.txt")
    size = PROMPTS * SAMPLES
    for start in range(0, len(rows), size):
        step = rows[start:start + size]
        if pay(opts["arm"], step, opts["seed"], step[0]["step"]) != [r["paid"] for r in step]:
            raise SystemExit(f"{out}: step {step[0]['step']} was not paid what its log says")
    if not opts["cpu"]:
        check_engines(out)
    check_results(out, sum(map(no_result, rows)), len(rows))
    share = lambda test: round(sum(map(test, rows)) / len(rows), 4)
    return {"run": str(out), "arm": opts["arm"], "answers": len(rows), "pass": share(lambda r: r["category"] == "pass"),
            "real": share(lambda r: r["real"]), "truncated": share(lambda r: r["truncated"]),
            "no_result": share(no_result),
            "gap": max((row[GAP] for row in read(out, "history.jsonl") if GAP in row), default=None)}


def main(argv=None, grader=None):
    opts = options(argv)
    if not opts.audit:
        if (note := Path(opts.out) / "stopped.txt").exists():
            stop(opts.out, note.read_text().strip())
        trainer = build(opts, grader)
        trainer.train(resume_from_checkpoint=resume_point(opts.out))
    print(json.dumps(audit(opts.audit or opts.out)))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # see answers.py
