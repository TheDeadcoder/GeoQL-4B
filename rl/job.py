"""Run the stages of a GPU job one after the other and skip those that are done.

  python rl/job.py check:qwen3-4b sft:qwen3-4b start:qwen3-4b
  python rl/job.py keep:lfm3-1.7b E:lfm3-1.7b:0:5e-6:150 G:lfm3-1.7b:0:1e-4:3 --score-at 75 150

  check:MODEL              the whole chain in small: a short fine-tuning, the trainer against vLLM in 32 bits and in
                           ten RL steps, and the result's answers to the dev tasks
  sft:MODEL                fine-tuning; every epoch is scored on OverpassNL dev and the best is the starting model
  start:MODEL              the starting model's answers to the dev tasks, then the trainer against vLLM as in `check`
  keep:MODEL               its 8 samples for each training task, which give the tasks with a training signal
  ARM:MODEL:SEED:LR:STEPS  an RL run on those tasks with reward E, R, S or N, and its answers to the dev tasks
  G:MODEL:SEED:LR:EPOCHS   the same with supervised training on the tasks' correct programs

out/ holds everything to download, listed with its SHA-256 in out/manifest.sha256 after every command; checkpoint
folders are not listed, the adapters in use are copied out of them. work/ holds weights that can be made again. Each
finished command leaves a mark, so the same line continues a job that stopped, also on another machine that has a copy
of out/. The first command that fails stops the job.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import models

SAMPLES = 8


class Job:
    def __init__(self, opts, root=models.ROOT, python=sys.executable):
        self.opts, self.root, self.python = opts, Path(root), python
        self.out, self.work, self.hashes = self.root / "out", self.root / "work", {}

    def run(self, name, script, *args, local=False):
        """One command, unless its mark says that it is done; `local` for results that stay on this machine."""
        mark, log = (self.work if local else self.out) / "marks" / name, self.out / "logs" / f"{name}.log"
        if mark.exists():
            return
        for path in (mark, log):
            path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{time.strftime('%H:%M:%S')} {name}", flush=True)
        started = time.time()
        with open(log, "a") as f:
            done = subprocess.run([self.python, script, *map(str, args)], cwd=self.root, stdout=f,
                                  stderr=subprocess.STDOUT, env={"GEOQL_ENGINE": "local", **os.environ})
        if done.returncode:
            print("".join(log.read_text(errors="replace").splitlines(keepends=True)[-15:]))
            raise SystemExit(f"FAILED {name}")
        mark.write_text(f"{time.time() - started:.0f} seconds\n")
        self.manifest()

    def training(self, name, script, *args, out):
        self.run(name, script, *args, "--out", out)
        for path in out.glob("checkpoint-*/optimizer.pt"):
            path.unlink()  # two thirds of a checkpoint, and only a run that stopped needs it

    def manifest(self):
        lines = []
        for path in sorted(self.out.rglob("*")):
            parts = path.relative_to(self.out).parts
            if path.is_file() and path.name != "manifest.sha256" and not any(
                    p.startswith("checkpoint-") for p in parts[:-1]):
                key = (path, path.stat().st_size, path.stat().st_mtime_ns)
                if key not in self.hashes:
                    with open(path, "rb") as f:
                        self.hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
                lines.append(f"{self.hashes[key]}  {'/'.join(parts)}\n")
        (self.out / "manifest.sha256").write_text("".join(lines))

    def tasks(self, refs):
        return [ref if ref.startswith("benchmark") else f"geoql-env/data/train-tasks/{ref}" for ref in refs]

    def prompts(self, name, refs):
        path = self.out / f"{name}-prompts.jsonl"
        self.run(f"prompts.{name}", "scripts/env_prompts.py", path, *self.tasks(refs))
        return path

    def start_weights(self, model):
        folder = self.work / model / "start"
        self.run(f"{model}.merge", "rl/merge.py", model, self.out / model / "sft" / "adapter", folder,
                 "--hashes", self.out / model / "start.json", local=True)
        return folder

    def checkpoints(self, folder):
        found = [p for p in folder.glob("checkpoint-*") if p.is_dir()]
        return sorted(found, key=lambda p: int(p.name.rpartition("-")[2]))

    def copy_adapter(self, checkpoint, folder):
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (folder / name).exists():
                shutil.copyfile(checkpoint / name, folder / name)

    def evaluate(self, name, model, out, weights, adapter=None):
        dev = self.tasks(self.opts.dev)
        self.run(f"{name}.answers", "rl/answers.py", "--base", model, "--weights", weights,
                 *(["--adapter", adapter] if adapter else []), "--prompts", self.prompts("dev", self.opts.dev),
                 "--greedy", "--samples", SAMPLES, "--out", out)
        self.run(f"{name}.score", "rl/score.py", f"{out}-greedy.jsonl", f"{out}-t1.jsonl", "--tasks", *dev)

    def engines(self, name, model, weights, out):
        self.run(f"{name}.exact", "rl/check_exact.py", "--base", model, "--weights", weights,
                 "--prompts", self.prompts("dev", self.opts.dev), "--out", f"{out}-exact.json")
        self.training(f"{name}.rl", "rl/check_engine.py", "--arm", "S", "--base", model, "--weights", weights,
                      "--tasks", *self.tasks(self.opts.train), "--steps", 10, "--save", 10, "--lr", "2e-4", out=out)

    def check(self, model):
        out, weights = self.out / model / "check", self.work / model / "check"
        self.training(f"{model}.check.sft", "rl/sft.py", "--base", model, "--data", "data_out/sft_train.jsonl",
                      "--limit", 1920, "--epochs", 1, out=out / "sft")
        self.run(f"{model}.check.merge", "rl/merge.py", model, *self.checkpoints(out / "sft")[-1:], weights, local=True)
        self.engines(f"{model}.check", model, weights, out / "rl")
        self.evaluate(f"{model}.check.dev", model, out / "dev", weights, *self.checkpoints(out / "rl")[-1:])

    def sft(self, model):
        out = self.out / model / "sft"
        self.training(f"{model}.sft", "rl/sft.py", "--base", model, "--data", "data_out/sft_train.jsonl", out=out)
        if not (out / "adapter").exists():
            files = []
            for checkpoint in self.checkpoints(out):
                files.append(f"{checkpoint}-greedy.jsonl")
                self.run(f"{model}.sft.{checkpoint.name}", "rl/answers.py", "--base", model, "--adapter", checkpoint,
                         "--merge", "--prompts", "data_out/onl_dev_prompts.jsonl", "--greedy", "--answer-tokens", 512,
                         "--out", checkpoint)
            self.run(f"{model}.sft.best", "rl/score.py", *files, "--overpassnl", "--best", out / "best.txt")
            best = (out / "best.txt").read_text().strip().removesuffix("-greedy")
            self.copy_adapter(out / best, out / "adapter")
        self.start_weights(model)

    def start(self, model):
        weights = self.start_weights(model)
        self.evaluate(f"{model}.start", model, self.out / model / "start", weights)
        self.engines(f"{model}.start", model, weights, self.out / model / "start-rl")

    def keep(self, model):
        out = self.out / model / "train"
        self.run(f"{model}.keep.answers", "rl/answers.py", "--base", model, "--weights", self.start_weights(model),
                 "--prompts", self.prompts("train", self.opts.train), "--samples", SAMPLES, "--out", out)
        self.run(f"{model}.keep.score", "rl/score.py", f"{out}-t1.jsonl", "--tasks", *self.tasks(self.opts.train),
                 "--keep", self.out / model / "keep.txt")

    def train(self, arm, model, seed, lr, length):
        name = f"{arm}-{seed}-{lr}-{length}"
        out, weights = self.out / model / name, self.start_weights(model)
        shared = ["--base", model, "--weights", weights, "--tasks", *self.tasks(self.opts.train),
                  "--keep", self.out / model / "keep.txt", "--seed", seed, "--lr", lr]
        if arm == "G":
            self.training(f"{model}.{name}", "rl/sft.py", *shared, "--epochs", length, "--rank", 32, out=out)
            scored = {length: self.checkpoints(out)[-1:]}
        else:
            self.training(f"{model}.{name}", "rl/grpo.py", "--arm", arm, *shared, "--steps", length, out=out)
            scored = {step: [out / f"checkpoint-{step}"] for step in self.opts.score_at or [length]}
        for at, checkpoint in scored.items():
            if not (out / f"adapter-{at}").exists():
                self.copy_adapter(checkpoint[0], out / f"adapter-{at}")
            self.evaluate(f"{model}.{name}.{at}", model, out / f"dev-{at}", weights, out / f"adapter-{at}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--train", nargs="+", help="regions of the training tasks",
                    default=["li-liechtenstein", "mt-malta", "im-isle-of-man", "fo-faroe-islands"])
    ap.add_argument("--dev", nargs="+", help="dev tasks: regions, or `benchmark:<split>`",
                    default=["gg-guernsey-jersey", "benchmark:test"])
    ap.add_argument("--score-at", nargs="+", help="steps of an RL run whose checkpoints are scored (default: the last)")
    opts = ap.parse_args(argv)
    job, plan = Job(opts), []
    for stage in opts.stages:
        kind, model, *rest = stage.split(":")
        if model not in models.BASES or (len(rest) != 3 if kind in "ERSNG" else rest or kind not in (
                "check", "sft", "start", "keep")):
            ap.error(f"not a stage: {stage}")
        plan.append((job.train, (kind, model, *rest)) if rest else (getattr(job, kind), (model,)))
    for stage, args in plan:
        stage(*args)
    print("JOB DONE")


if __name__ == "__main__":
    main()
