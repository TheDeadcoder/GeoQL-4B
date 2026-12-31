"""Run the stages of a GPU job one after the other and skip those that are done.

  python rl/job.py check:qwen3-4b sft:qwen3-4b
  python rl/job.py start:lfm3-1.7b keep:lfm3-1.7b arms:lfm3-1.7b E:lfm3-1.7b:0:5e-6:600 G:lfm3-1.7b:0:2e-5:2

  check:MODEL              the whole chain in small: a short fine-tuning, the comparisons of `start`, and the result's
                           answers to the dev tasks
  sft:MODEL                fine-tuning; every epoch is scored on OverpassNL dev and the best is the starting model
  start:MODEL              the trainer against vLLM: the starting model in 32 bits, ten RL steps, and in 32 bits again
                           with the adapter of these steps; then the starting model's answers to the dev tasks
  keep:MODEL               its 8 samples for each training task, which give the tasks to train on; ends the job if E's
                           reward varies on fewer than 10% of the tasks or differs from R's on fewer than 10%
  arms:MODEL               ten steps each of E, R and N, and G on 64 tasks, to see that they run
  ARM:MODEL:SEED:LR:STEPS  an RL run on the kept tasks with reward E, R, S or N, and its answers to the dev tasks at
                           the steps of --score-at and at its end
  G:MODEL:SEED:LR:EPOCHS   the same with supervised training on the tasks' correct programs

out/ holds everything to download, listed with its SHA-256 in out/manifest.sha256 after every command; checkpoint
folders are not listed, the adapters in use are copied out of them. work/ holds weights that can be made again. Each
finished command leaves a mark, so the same line continues a job that stopped, also on another machine that has a copy
of out/. The mark holds the command, and one of the same name but with other arguments is an error: start with an out/
that has only sft/adapter, sft/best.txt and start.json of each model. The first command that fails stops the job.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import models

SAMPLES, LOWEST = 8, 10


class Job:
    def __init__(self, opts, root=models.ROOT, python=sys.executable):
        self.opts, self.root, self.python = opts, Path(root), python
        self.out, self.work, self.hashes = self.root / "out", self.root / "work", {}

    @property
    def mode(self):
        return "" if self.opts.bits == 16 else "-32bit"

    def run(self, name, script, *args, local=False):
        """One command, unless its mark says that it is done; `local` for results that stay on this machine."""
        mark, log = (self.work if local else self.out) / "marks" / name, self.out / "logs" / f"{name}.log"
        command = [script, *(str(arg).removeprefix(f"{self.root}/") for arg in args)]
        if mark.exists():
            if mark.read_text().partition("\n")[0] != " ".join(command):
                raise SystemExit(f"{name} was done with other arguments, see {mark}")
            return
        for path in (mark, log):
            path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{time.strftime('%H:%M:%S')} {name}", flush=True)
        started = time.time()
        with open(log, "a") as f:
            done = subprocess.run([self.python, *command], cwd=self.root, stdout=f, stderr=subprocess.STDOUT,
                                  env={"GEOQL_ENGINE": "local", **os.environ})
        if not done.returncode:
            mark.write_text(f"{' '.join(command)}\n{time.time() - started:.0f} seconds\n")
        self.manifest()  # after a failure too, for the logs that explain it
        if done.returncode:
            print("".join(log.read_text(errors="replace").splitlines(keepends=True)[-15:]))
            raise SystemExit(f"FAILED {name}")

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
        return [ref if ref.startswith("benchmark") else f"geoql-env/data/rl-tasks/{ref}" for ref in refs]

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
        exact = ["rl/check_exact.py", "--base", model, "--weights", weights,
                 "--prompts", self.prompts("dev", self.opts.dev)]
        self.run(f"{name}.exact", *exact, "--out", f"{out}-exact.json")
        out = Path(f"{out}{self.mode}")
        self.training(f"{name}.rl{self.mode}", "rl/check_engine.py", "--arm", "S", "--base", model,
                      "--weights", weights, "--tasks", *self.tasks(self.opts.train), "--steps", 10, "--save", 10,
                      "--lr", "2e-4", "--bits", self.opts.bits, out=out)
        self.run(f"{name}.adapter{self.mode}", *exact, "--adapter", out / "checkpoint-10",
                 "--out", f"{out}-adapter.json")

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
        self.engines(f"{model}.start", model, weights, self.out / model / "start-rl")
        self.evaluate(f"{model}.start", model, self.out / model / "start", weights)

    def keep(self, model):
        out = self.out / model / "train"
        self.run(f"{model}.keep.answers", "rl/answers.py", "--base", model, "--weights", self.start_weights(model),
                 "--prompts", self.prompts("train", self.opts.train), "--samples", SAMPLES, "--out", out)
        self.run(f"{model}.keep.score", "rl/score.py", f"{out}-t1.jsonl", "--tasks", *self.tasks(self.opts.train),
                 "--keep", self.out / model / "keep.txt")
        shares = json.loads(Path(f"{out}-t1-summary.json").read_text())
        found = f"{model}: E's reward varies on {shares['signal_e']}% of the training tasks, R's on " \
                f"{shares['signal_r']}%, and the two differ on {shares['e_and_r_differ']}%"
        if min(shares["signal_e"], shares["e_and_r_differ"]) < LOWEST:
            raise SystemExit(f"STOPPED {found}: too few for its runs")
        print(found)

    def kept(self, model, seed, lr):
        return ["--base", model, "--weights", self.start_weights(model), "--tasks", *self.tasks(self.opts.train),
                "--keep", self.out / model / "keep.txt", "--seed", seed, "--lr", lr, "--bits", self.opts.bits]

    def arms(self, model):
        out, kept = self.out / model / f"arms{self.mode}", self.kept(model, 0, "5e-6")
        for arm in "ERN":
            self.training(f"{model}.arms{self.mode}.{arm}", "rl/grpo.py", "--arm", arm, *kept, "--steps", 10,
                          "--save", 10, out=out / arm)
        self.training(f"{model}.arms{self.mode}.G", "rl/sft.py", *kept, "--limit", 64, "--epochs", 2, "--rank", 32,
                      out=out / "G")

    def train(self, arm, model, seed, lr, length):
        name = f"{arm}-{seed}-{lr}-{length}{self.mode}"
        out, kept = self.out / model / name, self.kept(model, seed, lr)
        if arm == "G":
            self.training(f"{model}.{name}", "rl/sft.py", *kept, "--epochs", length, "--rank", 32, out=out)
            scored = {length: [None, *self.checkpoints(out)][-1]}
        else:
            self.training(f"{model}.{name}", "rl/grpo.py", "--arm", arm, *kept, "--steps", length, out=out)
            steps = {step for step in self.opts.score_at if step < int(length)} | {int(length)}
            scored = {step: out / f"checkpoint-{step}" for step in sorted(steps)}
        for at, checkpoint in scored.items():
            self.copy_adapter(checkpoint, out / f"adapter-{at}")
        self.manifest()
        for at in scored:
            self.evaluate(f"{model}.{name}.{at}", model, out / f"dev-{at}", self.start_weights(model),
                          out / f"adapter-{at}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--train", nargs="+", default=["train"], help="folders in geoql-env/data/rl-tasks")
    ap.add_argument("--dev", nargs="+", help="such folders or `benchmark:<split>`, each scored on its own",
                    default=["dev/gg-guernsey-jersey", "dev/tl-timor-leste", "benchmark:test"])
    ap.add_argument("--score-at", nargs="+", type=int, default=[150, 300, 450, 600])
    ap.add_argument("--bits", type=int, choices=(16, 32), default=16,
                    help="32 repeats the runs of a model whose engines were too far apart in 16 bits")
    opts = ap.parse_args(argv)
    job, plan = Job(opts), []
    for stage in opts.stages:
        kind, model, *rest = stage.split(":")
        if model not in models.BASES or (len(rest) != 3 if kind in "ERSNG" else rest or kind not in (
                "check", "sft", "start", "keep", "arms")):
            ap.error(f"not a stage: {stage}")
        plan.append((job.train, (kind, model, *rest)) if rest else (getattr(job, kind), (model,)))
    for stage, args in plan:
        stage(*args)
    print("JOB DONE")


if __name__ == "__main__":
    main()
